#![doc = include_str!("../README.md")]
#![cfg_attr(not(test), warn(unused_extern_crates))]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[macro_use]
extern crate tracing;

use alloy_primitives::map::FxBuildHasher;
use evm2_jit_backend::{
    Backend, BackendConfig, BackendTypes, Linkage, OptimizationLevel, Result, TypeMethods, eyre,
};
use forge::{FramePointers, InlinePolicy, OptLevel};
use forge_ir::Module;
use forge_object::ObjectOptions;
use std::{
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

mod builder;
mod jit_loader;
mod loop_unroll;
mod stack_promote;
mod types;
mod wide_int;

pub use builder::EvmForgeBuilder;
pub use jit_loader::{JitMemoryUsage, LoadedJitModule, jit_memory_usage, link_jit_object};
pub use types::{ForgeBlock, ForgeFunc, ForgeInst, ForgeStackSlot, ForgeType, ForgeValue};

pub(crate) type FxHashMap<K, V> = alloy_primitives::map::HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<T> = alloy_primitives::map::HashSet<T, FxBuildHasher>;

/// The Forge-based EVM bytecode compiler backend.
#[derive(Debug)]
#[must_use]
pub struct EvmForgeBackend {
    pub(crate) module: Module,
    pub(crate) func_returns: FxHashMap<forge_ir::FuncId, Option<ForgeType>>,
    pub(crate) func_param_ir_ranges: FxHashMap<forge_ir::FuncId, Vec<(usize, usize)>>,
    pub(crate) writable_params: FxHashMap<forge_ir::FuncId, u32>,
    pub(crate) symbol_addrs: FxHashMap<String, usize>,
    triple: String,
    aot: bool,
    backend_config: BackendConfig,
    all_frame_pointers: bool,
    function_counter: u32,
    function_names: FxHashMap<u32, String>,
    staged_functions: FxHashMap<u32, forge_ir::FuncId>,
    last_compiled_sizes: Vec<(String, usize)>,
    committed_module: Option<Arc<LoadedJitModule>>,
    last_loaded: Option<Arc<LoadedJitModule>>,
    loaded_modules: Vec<(Vec<u32>, Arc<LoadedJitModule>)>,
}

// SAFETY: `EvmForgeBackend` owns all IR state and `Arc<LoadedJitModule>` handles without
// thread-local or unsynchronized shared globals.
unsafe impl Send for EvmForgeBackend {}

impl EvmForgeBackend {
    /// Creates a new Forge compiler backend for the host target.
    #[instrument(name = "new_forge_backend", level = "debug", skip_all)]
    pub fn new(aot: bool) -> Result<Self> {
        if !aot && !cfg!(any(target_os = "linux", target_os = "macos")) {
            eyre::bail!(
                "Forge in-memory JIT linking requires a Linux (ELF) or macOS (Mach-O) host; use AOT mode on this platform"
            );
        }
        let triple = host_triple()?.to_owned();
        // Verify that Forge supports the host ISA upfront.
        let _ = forge::lookup_isa(&triple).map_err(|e| eyre::eyre!("{e}"))?;
        let mut module = Module::new();
        module.decls.unreachable_traps = true;
        module.decls.no_trap_after_noreturn = true;
        Ok(Self {
            module,
            func_returns: FxHashMap::default(),
            func_param_ir_ranges: FxHashMap::default(),
            writable_params: FxHashMap::default(),
            symbol_addrs: FxHashMap::default(),
            triple,
            aot,
            backend_config: BackendConfig::default(),
            all_frame_pointers: false,
            function_counter: 0,
            function_names: FxHashMap::default(),
            staged_functions: FxHashMap::default(),
            last_compiled_sizes: Vec::new(),
            committed_module: None,
            last_loaded: None,
            loaded_modules: Vec::new(),
        })
    }

    /// Pops and returns the [`LoadedJitModule`] produced by the last [`Backend::jit_function`]
    /// call.
    ///
    /// Transfers ownership of the mapped memory to the caller so the module outlives
    /// [`Backend::clear_ir`] and is freed when the returned [`Arc`] drops.
    pub fn take_last_loaded_module(&mut self) -> Option<Arc<LoadedJitModule>> {
        let module = self.last_loaded.take()?;
        self.loaded_modules.retain(|(_, m)| !Arc::ptr_eq(m, &module));
        if self.committed_module.as_ref().is_some_and(|m| Arc::ptr_eq(m, &module)) {
            self.committed_module = None;
        }
        Some(module)
    }

    pub(crate) const fn set_all_frame_pointers(&mut self) {
        self.all_frame_pointers = true;
    }

    fn compile_to_object(&mut self) -> Result<Vec<u8>> {
        let frame_pointers =
            if self.all_frame_pointers { FramePointers::Always } else { FramePointers::MayOmit };
        let isa = forge::lookup_isa_with(&self.triple, Default::default(), frame_pointers)
            .map_err(|e| eyre::eyre!("{e}"))?;
        self.module.decls.x86_64 = self.triple.starts_with("x86_64-");

        let (funcs, _stats) = forge::compile_functions(isa.as_ref(), &self.module, 1)
            .map_err(|e| eyre::eyre!("{e}"))?;

        let mut sizes: Vec<(String, usize)> = funcs
            .iter()
            .filter_map(|(fid, cf)| {
                let name = &self.module.decls.func(*fid).name;
                self.function_names
                    .values()
                    .any(|n| n == name)
                    .then(|| (name.clone(), cf.code.len()))
            })
            .collect();
        sizes.sort_by_key(|(_, size)| std::cmp::Reverse(*size));
        self.last_compiled_sizes = sizes;

        let object_opts = ObjectOptions {
            unwind_info: true,
            fold_identical: self.backend_config.opt_level != OptimizationLevel::None,
            static_reloc: false,
            no_unique_section_names: false,
            function_sections: self.aot,
        };
        forge_object::write_object(isa.triple(), &self.module.decls, &funcs, &object_opts)
            .map_err(|e| eyre::eyre!("{e}"))
    }
}

impl BackendTypes for EvmForgeBackend {
    type Type = ForgeType;
    type Value = ForgeValue;
    type StackSlot = ForgeStackSlot;
    type BasicBlock = ForgeBlock;
    type Function = ForgeFunc;
    type Inst = ForgeInst;
}

impl TypeMethods for EvmForgeBackend {
    fn type_ptr(&self) -> Self::Type {
        ForgeType::Ptr
    }

    fn type_ptr_sized_int(&self) -> Self::Type {
        ForgeType::I64
    }

    fn type_int(&self, bits: u32) -> Self::Type {
        match bits {
            1 => ForgeType::I1,
            8 => ForgeType::I8,
            16 => ForgeType::I16,
            32 => ForgeType::I32,
            64 => ForgeType::I64,
            128 => ForgeType::I128,
            160 => ForgeType::I160,
            256 => ForgeType::I256,
            other => panic!("unsupported integer width for Forge backend: {other}"),
        }
    }

    fn type_array(&self, ty: Self::Type, size: u32) -> Self::Type {
        ForgeType::Array {
            elem_bits: u16::try_from(ty.bit_width()).expect("element too wide"),
            len: size,
        }
    }

    fn type_bit_width(&self, ty: Self::Type) -> u32 {
        ty.bit_width()
    }
}

impl Backend for EvmForgeBackend {
    type Builder<'a>
        = EvmForgeBuilder<'a>
    where
        Self: 'a;
    type FuncId = u32;

    fn ir_extension(&self) -> &'static str {
        "fir"
    }

    fn set_module_name(&mut self, _name: &str) {}

    fn config(&self) -> &BackendConfig {
        &self.backend_config
    }

    fn apply_config(&mut self, config: BackendConfig) {
        self.backend_config = config;
    }

    fn dump_ir(&mut self, path: &Path) -> Result<()> {
        let ir = forge_ir::print::module_to_string(&self.module);
        fs::write(path, ir)?;
        Ok(())
    }

    fn dump_disasm(&mut self, path: &Path) -> Result<()> {
        let obj = self.compile_to_object()?;
        if let Some(text) = disassemble_object(&obj)? {
            fs::write(path, text)?;
        } else {
            let mut fallback = String::new();
            let _ = writeln!(fallback, "; object bytes: {}", obj.len());
            for (name, size) in &self.last_compiled_sizes {
                let _ = writeln!(fallback, "; function {name}: {size} bytes");
            }
            fs::write(path, fallback)?;
        }
        Ok(())
    }

    fn is_aot(&self) -> bool {
        self.aot
    }

    fn function_name_is_unique(&self, name: &str) -> bool {
        self.module.decls.func_by_name(name).is_none()
    }

    fn build_function(
        &mut self,
        name: &str,
        ret: Option<Self::Type>,
        params: &[Self::Type],
        _param_names: &[&str],
        linkage: Linkage,
    ) -> Result<(Self::Builder<'_>, Self::FuncId)> {
        let sig = builder::forge_signature(ret, params, evm2_jit_backend::CallConv::Default, None);
        let ir_id = self.module.declare_func(name, sig, builder::convert_linkage(linkage));
        self.func_returns.insert(ir_id, ret);
        self.func_param_ir_ranges.insert(ir_id, builder::compute_param_ir_ranges(params));
        self.committed_module = None;

        let id = self.function_counter;
        self.function_counter += 1;
        self.function_names.insert(id, name.to_owned());
        self.staged_functions.insert(id, ir_id);

        let builder = EvmForgeBuilder::new(self, ir_id, name, ret, params);
        Ok((builder, id))
    }

    fn verify_module(&mut self) -> Result<()> {
        forge_ir::verify::verify_module(&self.module).map_err(|e| eyre::eyre!("{e}"))
    }

    fn optimize_module(&mut self) -> Result<()> {
        let opt_level = convert_opt_level(self.backend_config.opt_level);
        forge_opt::optimize_module_hooked_for_target(
            &mut self.module,
            opt_level,
            None,
            &self.triple,
            InlinePolicy::Default,
        );
        if matches!(opt_level, OptLevel::O2 | OptLevel::O3) {
            stack_promote::promote_writable_loop_slots(&mut self.module, &self.writable_params);
            if self.triple.starts_with("x86_64-") {
                for func in self.module.bodies.iter_mut().flatten() {
                    loop_unroll::unroll(func);
                }
            }
            #[cfg(debug_assertions)]
            forge_ir::verify::verify_module(&self.module)
                .expect("loop optimization produced invalid Forge IR");
        }
        Ok(())
    }

    fn write_object<W: Write>(&mut self, mut w: W) -> Result<()> {
        let obj = self.compile_to_object()?;
        w.write_all(&obj)?;
        Ok(())
    }

    fn jit_function(&mut self, id: Self::FuncId) -> Result<usize> {
        eyre::ensure!(!self.aot, "cannot JIT functions in AOT mode");
        let name = self
            .function_names
            .get(&id)
            .ok_or_else(|| eyre::eyre!("unknown Forge function id: {id}"))?
            .clone();

        if let Some(module) = &self.committed_module
            && let Some(addr) = module.symbol_address(&name)
        {
            return Ok(addr);
        }

        let obj = self.compile_to_object()?;
        let ext_syms: Vec<(&str, usize)> =
            self.symbol_addrs.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        let (addr, loaded) = link_jit_object(&name, &obj, &ext_syms)?;

        let ids: Vec<u32> = self.staged_functions.keys().copied().collect();
        self.committed_module = Some(Arc::clone(&loaded));
        self.last_loaded = Some(Arc::clone(&loaded));
        self.loaded_modules.push((ids, loaded));
        Ok(addr)
    }

    fn function_name(&self, id: Self::FuncId) -> Option<&str> {
        self.function_names.get(&id).map(String::as_str)
    }

    fn function_sizes(&self) -> Vec<(String, usize)> {
        self.last_compiled_sizes.clone()
    }

    fn clear_ir(&mut self) -> Result<()> {
        self.module = Module::new();
        self.module.decls.unreachable_traps = true;
        self.module.decls.no_trap_after_noreturn = true;
        self.func_returns.clear();
        self.func_param_ir_ranges.clear();
        self.writable_params.clear();
        self.symbol_addrs.clear();
        self.all_frame_pointers = false;
        self.function_names.clear();
        self.staged_functions.clear();
        self.last_compiled_sizes.clear();
        self.committed_module = None;
        self.last_loaded = None;
        Ok(())
    }

    unsafe fn free_function(&mut self, id: Self::FuncId) -> Result<()> {
        self.staged_functions.remove(&id);
        self.function_names.remove(&id);
        let mut removed = Vec::new();
        self.loaded_modules.retain(|(ids, module)| {
            if ids.contains(&id) {
                for co_id in ids {
                    self.function_names.remove(co_id);
                    self.staged_functions.remove(co_id);
                }
                removed.push(Arc::clone(module));
                false
            } else {
                true
            }
        });
        if let Some(committed) = &self.committed_module
            && removed.iter().any(|m| Arc::ptr_eq(committed, m))
        {
            self.committed_module = None;
        }
        if let Some(last) = &self.last_loaded
            && removed.iter().any(|m| Arc::ptr_eq(last, m))
        {
            self.last_loaded = None;
        }
        Ok(())
    }

    unsafe fn free_all_functions(&mut self) -> Result<()> {
        self.clear_ir()?;
        self.loaded_modules.clear();
        Ok(())
    }
}

const fn convert_opt_level(level: OptimizationLevel) -> OptLevel {
    match level {
        OptimizationLevel::None => OptLevel::O0,
        OptimizationLevel::Less => OptLevel::O1,
        OptimizationLevel::Default => OptLevel::O2,
        OptimizationLevel::Aggressive => OptLevel::O3,
    }
}

fn host_triple() -> Result<&'static str> {
    if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        Ok("x86_64-unknown-linux-gnu")
    } else if cfg!(all(target_arch = "aarch64", target_os = "linux")) {
        Ok("aarch64-unknown-linux-gnu")
    } else if cfg!(all(target_arch = "x86_64", target_os = "macos")) {
        Ok("x86_64-apple-darwin")
    } else if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        Ok("aarch64-apple-darwin")
    } else {
        eyre::bail!("unsupported host architecture/OS for Forge backend")
    }
}

fn disassemble_object(obj: &[u8]) -> Result<Option<String>> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir();
    let obj_path = loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!("evm2-forge-{}-{seq}.o", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(mut file) => {
                file.write_all(obj)?;
                break candidate;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    };
    let _cleanup = std::mem::DropGuard::new(obj_path.clone(), |p| {
        let _ = fs::remove_file(p);
    });

    for (tool, args) in [
        ("llvm-objdump", &["-d", "--no-show-raw-insn"][..]),
        ("objdump", &["-d", "-M", "intel"][..]),
    ] {
        if let Ok(output) = Command::new(tool).args(args).arg(&obj_path).output()
            && output.status.success()
        {
            return Ok(Some(String::from_utf8_lossy(&output.stdout).into_owned()));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use evm2_jit_backend::Builder;
    use std::sync::Mutex;

    static JIT_MEM_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn phi_and_switch_and_memory_tracking() {
        let _guard = JIT_MEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = jit_memory_usage().total_bytes();
        let mut backend = EvmForgeBackend::new(false).unwrap();
        let i64_ty = backend.type_int(64);
        let id = {
            let (mut bcx, id) = backend
                .build_function("phi_switch", Some(i64_ty), &[i64_ty], &["x"], Linkage::Public)
                .unwrap();
            let x = bcx.fn_param(0);
            let b1 = bcx.create_block("b1");
            let b2 = bcx.create_block("b2");
            let bdef = bcx.create_block("bdef");
            let merge = bcx.create_block("merge");
            bcx.switch(x, bdef, &[(1, b1), (2, b2)], true);

            bcx.switch_to_block(b1);
            let v1 = bcx.iconst(i64_ty, 100);
            bcx.br(merge);

            bcx.switch_to_block(b2);
            let v2 = bcx.iconst(i64_ty, 200);
            bcx.br(merge);

            bcx.switch_to_block(bdef);
            let vdef = bcx.iconst(i64_ty, 300);
            bcx.br(merge);

            bcx.switch_to_block(merge);
            let phi = bcx.phi(i64_ty, &[(v1, b1), (v2, b2), (vdef, bdef)]);
            bcx.ret(&[phi]);
            id
        };
        backend.verify_module().unwrap();
        backend.optimize_module().unwrap();
        let addr = backend.jit_function(id).unwrap();
        let func: unsafe extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(addr) };
        assert_eq!(unsafe { func(1) }, 100);
        assert_eq!(unsafe { func(2) }, 200);
        assert_eq!(unsafe { func(99) }, 300);

        assert!(jit_memory_usage().total_bytes() > before);
        unsafe { backend.free_function(id).unwrap() };
        assert_eq!(jit_memory_usage().total_bytes(), before);
        unsafe { backend.free_all_functions().unwrap() };
        assert_eq!(jit_memory_usage().total_bytes(), before);
    }

    #[test]
    fn zero_limbs_share_a_definition_only_within_a_block() {
        let mut backend = EvmForgeBackend::new(false).unwrap();
        let ty = backend.type_int(256);
        {
            let (mut bcx, _) =
                backend.build_function("zero_limbs", Some(ty), &[], &[], Linkage::Public).unwrap();
            let next = bcx.create_block("next");
            let one = bcx.iconst(ty, 1);
            let [low, zero, mid, high] = bcx.i256_limbs(one);
            assert_ne!(low, zero);
            assert_eq!([mid, high], [zero; 2]);
            bcx.br(next);
            bcx.switch_to_block(next);
            let result = bcx.iconst(ty, 0);
            let limbs = bcx.i256_limbs(result);
            assert_ne!(limbs[0], zero);
            assert_eq!(limbs, [limbs[0]; 4]);
            bcx.ret(&[result]);
        }
        backend.verify_module().unwrap();
    }
}
