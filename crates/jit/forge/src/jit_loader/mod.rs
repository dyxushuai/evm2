//! Zero-LLVM in-memory relocatable ELF/Mach-O loader for Forge JIT and AOT execution.

use crate::{FxHashMap, FxHashSet};
use evm2_jit_backend::{Result, eyre};
use object::{
    BinaryFormat, Object, ObjectSection, ObjectSymbol, RelocationTarget, SectionIndex, SectionKind,
    SymbolKind,
};
use std::{
    ffi::CString,
    fmt,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "x86_64")]
use x86_64 as arch;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "aarch64")]
use aarch64 as arch;

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod arch {
    use super::RelocContext;
    use evm2_jit_backend::{Result, eyre};
    use object::{Architecture, RelocationFlags};

    pub(super) const ARCH: Architecture = Architecture::Unknown;

    pub(super) const STUB_LEN: usize = 0;

    #[inline]
    pub(super) const fn needs_trampoline(_flags: RelocationFlags) -> bool {
        false
    }

    #[inline]
    pub(super) const fn needs_got_slot(_flags: RelocationFlags) -> bool {
        false
    }

    pub(super) fn reloc_write_width(flags: RelocationFlags) -> Result<usize> {
        eyre::bail!("unsupported relocation flags {flags:?}")
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_relocation(
        flags: RelocationFlags,
        _patch_ptr: *mut u8,
        _patch_addr: usize,
        _sec_offset: usize,
        _target_addr: usize,
        _addend: i64,
        _has_implicit_addend: bool,
        _ctx: &mut RelocContext<'_>,
    ) -> Result<()> {
        eyre::bail!("unsupported relocation flags {flags:?}")
    }

    pub(super) const unsafe fn flush_icache(ptr: *mut u8, len: usize) {
        let _ = (ptr, len);
    }
}

/// Live JIT memory usage counters for the Forge backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitMemoryUsage {
    /// Bytes allocated for executable code pages.
    pub code_bytes: usize,
    /// Bytes allocated for read-only and writable data pages.
    pub data_bytes: usize,
}

impl JitMemoryUsage {
    /// Total allocated JIT memory in bytes (`code_bytes + data_bytes`).
    #[inline]
    pub const fn total_bytes(&self) -> usize {
        self.code_bytes + self.data_bytes
    }
}

impl fmt::Display for JitMemoryUsage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "total: {} B, code: {} B, data: {} B",
            self.total_bytes(),
            self.code_bytes,
            self.data_bytes
        )
    }
}

static CODE_BYTES: AtomicUsize = AtomicUsize::new(0);
static DATA_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Returns the current live JIT memory usage across all active [`LoadedJitModule`]s.
pub fn jit_memory_usage() -> JitMemoryUsage {
    JitMemoryUsage {
        code_bytes: CODE_BYTES.load(Ordering::Relaxed),
        data_bytes: DATA_BYTES.load(Ordering::Relaxed),
    }
}

/// An in-memory linked JIT module owning executable and data pages mapped via `mmap`.
///
/// The mapping is released (`munmap`) when the last [`Arc<LoadedJitModule>`] drops.
pub struct LoadedJitModule {
    base: NonNull<u8>,
    total_size: usize,
    rw_mapping: Option<(NonNull<u8>, usize)>,
    code_bytes: usize,
    data_bytes: usize,
    symbols: FxHashMap<String, usize>,
}

// SAFETY: The mapped memory is immutable in its RX/RO regions after linking and owned by `Arc`.
unsafe impl Send for LoadedJitModule {}
unsafe impl Sync for LoadedJitModule {}

impl fmt::Debug for LoadedJitModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedJitModule")
            .field("base", &self.base)
            .field("total_size", &self.total_size)
            .field("code_bytes", &self.code_bytes)
            .field("data_bytes", &self.data_bytes)
            .field("symbols", &self.symbols.len())
            .finish()
    }
}

impl Drop for LoadedJitModule {
    fn drop(&mut self) {
        CODE_BYTES.fetch_sub(self.code_bytes, Ordering::Relaxed);
        DATA_BYTES.fetch_sub(self.data_bytes, Ordering::Relaxed);
        // SAFETY: `self.base` and `self.total_size` came from a valid `mmap` allocation.
        let rc = unsafe { libc::munmap(self.base.as_ptr().cast(), self.total_size) };
        if rc != 0 {
            warn!("munmap failed during LoadedJitModule drop: {}", std::io::Error::last_os_error());
        }
        if let Some((rw_base, rw_size)) = self.rw_mapping {
            let rc = unsafe { libc::munmap(rw_base.as_ptr().cast(), rw_size) };
            if rc != 0 {
                warn!(
                    "munmap(RW) failed during LoadedJitModule drop: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
    }
}

impl LoadedJitModule {
    /// Looks up a defined symbol address inside this linked module.
    #[inline]
    pub fn symbol_address(&self, name: &str) -> Option<usize> {
        self.symbols.get(name).copied()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Region {
    Rx,
    Ro,
    Rw,
}

struct PlacedSection {
    region: Region,
    offset: usize,
    size: usize,
    vmaddr: u64,
}

pub(super) struct RelocContext<'a> {
    pub(super) rx_ptr: *mut u8,
    pub(super) rx_total: usize,
    pub(super) stub_cursor: &'a mut usize,
    pub(super) stubs: &'a mut FxHashMap<usize, usize>,
    pub(super) ro_ptr: *mut u8,
    pub(super) ro_total: usize,
    pub(super) got_cursor: &'a mut usize,
    pub(super) got_slots: &'a mut FxHashMap<usize, usize>,
}

impl RelocContext<'_> {
    pub(super) fn alloc_got_slot(&mut self, target_addr: usize) -> Result<usize> {
        if let Some(&addr) = self.got_slots.get(&target_addr) {
            return Ok(addr);
        }
        let off = *self.got_cursor;
        let end = off.checked_add(8).ok_or_else(|| eyre::eyre!("GOT cursor overflow"))?;
        eyre::ensure!(end <= self.ro_total, "GOT slot budget exhausted");
        *self.got_cursor = end;
        let slot_ptr = unsafe { self.ro_ptr.add(off) };
        unsafe { slot_ptr.cast::<u64>().write_unaligned(target_addr as u64) };
        let addr = slot_ptr as usize;
        self.got_slots.insert(target_addr, addr);
        Ok(addr)
    }
}

/// RAII guard for Apple Silicon `MAP_JIT` W^X toggling (`pthread_jit_write_protect_np`).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
struct AppleJitWriteGuard;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl AppleJitWriteGuard {
    fn enter_write() -> Self {
        unsafe extern "C" {
            fn pthread_jit_write_protect_np(enabled: libc::c_int);
        }
        // SAFETY: Disables per-thread write protection on `MAP_JIT` pages while writing code.
        unsafe { pthread_jit_write_protect_np(0) };
        Self
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for AppleJitWriteGuard {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn pthread_jit_write_protect_np(enabled: libc::c_int);
        }
        // SAFETY: Always re-enables per-thread execute-only protection on `MAP_JIT` pages.
        unsafe { pthread_jit_write_protect_np(1) };
    }
}

/// Links a relocatable object in memory and returns the entry symbol address and module handle.
pub fn link_jit_object(
    symbol_name: &str,
    object_bytes: &[u8],
    external_symbols: &[(&str, usize)],
) -> Result<(usize, Arc<LoadedJitModule>)> {
    let module = link_jit_module(object_bytes, external_symbols)?;
    let addr = module
        .symbol_address(symbol_name)
        .ok_or_else(|| eyre::eyre!("symbol `{symbol_name}` not found in linked Forge object"))?;
    Ok((addr, module))
}

/// Links a relocatable ELF or Mach-O object in memory and returns the [`LoadedJitModule`].
pub(crate) fn link_jit_module(
    object_bytes: &[u8],
    external_symbols: &[(&str, usize)],
) -> Result<Arc<LoadedJitModule>> {
    let obj = object::File::parse(object_bytes)?;
    let is_macho = match obj.format() {
        BinaryFormat::Elf => false,
        BinaryFormat::MachO => true,
        other => eyre::bail!(
            "unsupported object format in Forge JIT loader: {other:?} (expected ELF or Mach-O)"
        ),
    };
    let obj_arch = obj.architecture();
    eyre::ensure!(
        obj_arch == arch::ARCH,
        "unsupported object architecture in Forge JIT loader: {obj_arch:?}"
    );

    let mut ext_map =
        FxHashMap::with_capacity_and_hasher(external_symbols.len(), Default::default());
    for &(name, addr) in external_symbols {
        ext_map.insert(name, addr);
    }

    // 1. Classify sections and compute per-region sizes.
    let page_size = host_page_size();
    let mut section_placements: FxHashMap<SectionIndex, PlacedSection> = FxHashMap::default();
    let mut rx_len: usize = 0;
    let mut ro_len: usize = 0;
    let mut rw_len: usize = 0;
    let mut stub_targets: FxHashSet<(RelocationTarget, i64)> = FxHashSet::default();
    let mut got_targets: FxHashSet<RelocationTarget> = FxHashSet::default();

    for section in obj.sections() {
        let region = match section.kind() {
            SectionKind::Text => Region::Rx,
            SectionKind::ReadOnlyData
            | SectionKind::ReadOnlyDataWithRel
            | SectionKind::ReadOnlyString => Region::Ro,
            SectionKind::Data | SectionKind::UninitializedData => Region::Rw,
            // Debug/EH/metadata sections do not need runtime memory for JIT execution.
            _ => continue,
        };

        let align =
            usize::try_from(section.align()).map_err(|_| eyre::eyre!("section align overflow"))?;
        let align = align.max(1).max(if region == Region::Rx { 16 } else { 8 });
        eyre::ensure!(
            align <= page_size,
            "section alignment {align} exceeds host page size {page_size}"
        );
        let size =
            usize::try_from(section.size()).map_err(|_| eyre::eyre!("section size overflow"))?;
        let cursor = match region {
            Region::Rx => &mut rx_len,
            Region::Ro => &mut ro_len,
            Region::Rw => &mut rw_len,
        };
        let aligned = checked_align_up(*cursor, align)?;
        *cursor = aligned
            .checked_add(size)
            .ok_or_else(|| eyre::eyre!("section region layout overflow"))?;

        section_placements.insert(
            section.index(),
            PlacedSection { region, offset: aligned, size, vmaddr: section.address() },
        );

        for (_, reloc) in section.relocations() {
            let flags = reloc.flags();
            if arch::needs_trampoline(flags) {
                stub_targets.insert((reloc.target(), reloc.addend()));
            }
            if arch::needs_got_slot(flags) {
                got_targets.insert(reloc.target());
            }
        }
    }

    let stub_budget = stub_targets
        .len()
        .checked_mul(arch::STUB_LEN)
        .ok_or_else(|| eyre::eyre!("stub budget overflow"))?;
    let got_budget =
        got_targets.len().checked_mul(8).ok_or_else(|| eyre::eyre!("GOT budget overflow"))?;

    let stub_base_in_rx = checked_align_up(rx_len, 16)?;
    let rx_raw = stub_base_in_rx
        .checked_add(stub_budget)
        .ok_or_else(|| eyre::eyre!("RX layout overflow"))?
        .max(1);
    let rx_total = checked_align_up(rx_raw, page_size)?;
    let got_base_in_ro = checked_align_up(ro_len, 8)?;
    let ro_raw =
        got_base_in_ro.checked_add(got_budget).ok_or_else(|| eyre::eyre!("RO layout overflow"))?;
    let ro_total = if ro_raw > 0 { checked_align_up(ro_raw, page_size)? } else { 0 };
    let rw_total = if rw_len > 0 { checked_align_up(rw_len, page_size)? } else { 0 };

    // 2. Map memory pages. On Apple Silicon macOS, RX+RO live in a `MAP_JIT` mapping toggled via
    //    `pthread_jit_write_protect_np`, while any writable RW pages use a standard anonymous map.
    //    On Linux and Intel macOS, all regions share one contiguous RW mapping later `mprotect`ed.
    let use_apple_map_jit = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let (base, primary_size, rw_mapping, rx_ptr, ro_ptr, rw_ptr) = if use_apple_map_jit {
        let rx_ro_size = rx_total
            .checked_add(ro_total)
            .ok_or_else(|| eyre::eyre!("RX+RO JIT mapping size overflow"))?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let map_flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_JIT;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let map_flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                rx_ro_size,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                map_flags,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(eyre::eyre!(
                "mmap(MAP_JIT, {rx_ro_size}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let base = NonNull::new(ptr.cast::<u8>()).expect("mmap returned null");
        let (rw_mapping, rw_ptr) = if rw_total > 0 {
            let rw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    rw_total,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if rw == libc::MAP_FAILED {
                unsafe { libc::munmap(base.as_ptr().cast(), rx_ro_size) };
                return Err(eyre::eyre!(
                    "mmap(RW, {rw_total}) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let rw_nn = NonNull::new(rw.cast::<u8>()).expect("mmap(RW) returned null");
            (Some((rw_nn, rw_total)), rw_nn.as_ptr())
        } else {
            (None, std::ptr::null_mut())
        };
        let rx_ptr = base.as_ptr();
        let ro_ptr = unsafe { rx_ptr.add(rx_total) };
        (base, rx_ro_size, rw_mapping, rx_ptr, ro_ptr, rw_ptr)
    } else {
        let total_size = rx_total
            .checked_add(ro_total)
            .and_then(|s| s.checked_add(rw_total))
            .ok_or_else(|| eyre::eyre!("total JIT mapping size overflow"))?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(eyre::eyre!(
                "mmap({total_size}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        let base = NonNull::new(ptr.cast::<u8>()).expect("mmap returned null");
        let rx_ptr = base.as_ptr();
        let ro_ptr = unsafe { rx_ptr.add(rx_total) };
        let rw_ptr = unsafe { ro_ptr.add(ro_total) };
        (base, total_size, None, rx_ptr, ro_ptr, rw_ptr)
    };

    let code_bytes = rx_total;
    let data_bytes = ro_total + rw_total;
    CODE_BYTES.fetch_add(code_bytes, Ordering::Relaxed);
    DATA_BYTES.fetch_add(data_bytes, Ordering::Relaxed);
    let mut module = LoadedJitModule {
        base,
        total_size: primary_size,
        rw_mapping,
        code_bytes,
        data_bytes,
        symbols: FxHashMap::default(),
    };

    let region_base = |region: Region| -> *mut u8 {
        match region {
            Region::Rx => rx_ptr,
            Region::Ro => ro_ptr,
            Region::Rw => rw_ptr,
        }
    };

    {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let _write_guard = AppleJitWriteGuard::enter_write();

        // Copy initialized section contents; uninitialized (BSS) remains zeroed from mmap.
        for section in obj.sections() {
            let Some(placed) = section_placements.get(&section.index()) else { continue };
            if section.kind() == SectionKind::UninitializedData {
                continue;
            }
            let data = section.data()?;
            eyre::ensure!(
                data.len() <= placed.size,
                "section data length {} exceeds section size {}",
                data.len(),
                placed.size
            );
            if !data.is_empty() {
                let dst = unsafe { region_base(placed.region).add(placed.offset) };
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()) };
            }
        }

        // Collect defined symbols inside the object.
        let mut defined_syms = FxHashMap::default();
        for sym in obj.symbols() {
            if !sym.is_definition() {
                continue;
            }
            let Some(sec_idx) = sym.section_index() else { continue };
            let Some(placed) = section_placements.get(&sec_idx) else { continue };
            let Ok(raw_name) = sym.name() else { continue };
            if raw_name.is_empty() || sym.kind() == SymbolKind::Section {
                continue;
            }
            let rel_addr = sym
                .address()
                .checked_sub(placed.vmaddr)
                .ok_or_else(|| eyre::eyre!("symbol `{raw_name}` address precedes section base"))?;
            let sym_off = usize::try_from(rel_addr)
                .map_err(|_| eyre::eyre!("symbol `{raw_name}` offset overflow"))?;
            eyre::ensure!(
                sym_off <= placed.size,
                "symbol `{raw_name}` offset {sym_off} exceeds section size {}",
                placed.size
            );
            let addr = unsafe { region_base(placed.region).add(placed.offset + sym_off) } as usize;
            defined_syms.insert(sym.index(), addr);
            module.symbols.insert(raw_name.to_owned(), addr);
            if is_macho && let Some(stripped) = raw_name.strip_prefix('_') {
                module.symbols.entry(stripped.to_owned()).or_insert(addr);
            }
        }

        // 3. Apply relocations.
        let mut stub_cursor = stub_base_in_rx;
        let mut got_cursor = got_base_in_ro;
        let mut stubs: FxHashMap<usize, usize> = FxHashMap::default();
        let mut got_slots: FxHashMap<usize, usize> = FxHashMap::default();
        let mut ctx = RelocContext {
            rx_ptr,
            rx_total,
            stub_cursor: &mut stub_cursor,
            stubs: &mut stubs,
            ro_ptr,
            ro_total,
            got_cursor: &mut got_cursor,
            got_slots: &mut got_slots,
        };

        for section in obj.sections() {
            let Some(placed) = section_placements.get(&section.index()) else { continue };
            let sec_base = unsafe { region_base(placed.region).add(placed.offset) };

            for (offset, reloc) in section.relocations() {
                eyre::ensure!(
                    reloc.subtractor().is_none(),
                    "unsupported subtractor relocation in Forge JIT loader"
                );
                let flags = reloc.flags();
                let width = arch::reloc_write_width(flags)?;
                let rel_off = usize::try_from(offset)
                    .map_err(|_| eyre::eyre!("relocation offset overflow"))?;
                let end = rel_off
                    .checked_add(width)
                    .ok_or_else(|| eyre::eyre!("relocation write range overflow"))?;
                eyre::ensure!(
                    end <= placed.size,
                    "relocation write range {rel_off}..{end} exceeds section size {}",
                    placed.size
                );

                let patch_ptr = unsafe { sec_base.add(rel_off) };
                let patch_addr = patch_ptr as usize;
                let addend = reloc.addend();
                let has_implicit_addend = reloc.has_implicit_addend();

                let target_addr = match reloc.target() {
                    RelocationTarget::Symbol(sym_idx) => {
                        if let Some(&addr) = defined_syms.get(&sym_idx) {
                            addr
                        } else {
                            let sym = obj.symbol_by_index(sym_idx)?;
                            if let Some(sec_idx) = sym.section_index()
                                && let Some(target_sec) = section_placements.get(&sec_idx)
                            {
                                let rel_addr =
                                    sym.address().checked_sub(target_sec.vmaddr).ok_or_else(
                                        || eyre::eyre!("target symbol precedes section base"),
                                    )?;
                                let sym_off = usize::try_from(rel_addr)
                                    .map_err(|_| eyre::eyre!("target symbol offset overflow"))?;
                                eyre::ensure!(
                                    sym_off <= target_sec.size,
                                    "target symbol offset {sym_off} exceeds section size {}",
                                    target_sec.size
                                );
                                (unsafe {
                                    region_base(target_sec.region).add(target_sec.offset + sym_off)
                                }) as usize
                            } else {
                                let name = sym.name()?;
                                resolve_external_symbol(name, &ext_map, is_macho)?
                            }
                        }
                    }
                    RelocationTarget::Section(sec_idx) => {
                        let target_sec = section_placements
                            .get(&sec_idx)
                            .ok_or_else(|| eyre::eyre!("relocation targets unloaded section"))?;
                        (unsafe { region_base(target_sec.region).add(target_sec.offset) }) as usize
                    }
                    RelocationTarget::Absolute => 0,
                    other => eyre::bail!("unsupported relocation target: {other:?}"),
                };

                arch::apply_relocation(
                    flags,
                    patch_ptr,
                    patch_addr,
                    rel_off,
                    target_addr,
                    addend,
                    has_implicit_addend,
                    &mut ctx,
                )?;
            }
        }
    }

    // 4. Protect RX and RO regions (non-MAP_JIT) and flush instruction cache where needed.
    unsafe {
        if !use_apple_map_jit {
            if libc::mprotect(rx_ptr.cast(), rx_total, libc::PROT_READ | libc::PROT_EXEC) != 0 {
                return Err(eyre::eyre!(
                    "mprotect(RX) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            if ro_total > 0 && libc::mprotect(ro_ptr.cast(), ro_total, libc::PROT_READ) != 0 {
                return Err(eyre::eyre!(
                    "mprotect(RO) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
        }
        arch::flush_icache(rx_ptr, rx_total);
    }

    Ok(Arc::new(module))
}

#[inline]
fn checked_align_up(val: usize, align: usize) -> Result<usize> {
    eyre::ensure!(align.is_power_of_two(), "invalid non-power-of-two section alignment: {align}");
    let mask = align - 1;
    val.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| eyre::eyre!("alignment overflow for {val} with align {align}"))
}

fn host_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and always valid on POSIX.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size).ok().filter(|&s| s > 0).unwrap_or(4096)
}

fn resolve_external_symbol(
    name: &str,
    ext_map: &FxHashMap<&str, usize>,
    is_macho: bool,
) -> Result<usize> {
    if let Some(&addr) = ext_map.get(name) {
        return Ok(addr);
    }
    if is_macho
        && let Some(stripped) = name.strip_prefix('_')
        && let Some(&addr) = ext_map.get(stripped)
    {
        return Ok(addr);
    }
    let lookup_name = if is_macho { name.strip_prefix('_').unwrap_or(name) } else { name };
    let cname = CString::new(lookup_name)?;
    // SAFETY: `cname` is NUL-terminated and `RTLD_DEFAULT` searches loaded shared objects.
    let addr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, cname.as_ptr()) } as usize;
    if addr != 0 {
        return Ok(addr);
    }
    eyre::bail!("unresolved symbol in Forge JIT object: `{name}`")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EvmForgeBackend;
    use evm2_jit_backend::{Backend, Builder, Linkage, TypeMethods};
    use forge::FramePointers;
    use forge_object::ObjectOptions;

    #[cfg(target_arch = "x86_64")]
    use object::RelocationFlags;

    extern "C" fn macho_ext_add(a: i64, b: i64) -> i64 {
        a.wrapping_add(b).wrapping_mul(3)
    }

    #[test]
    fn rejects_invalid_and_oob_relocation_objects() {
        assert!(link_jit_object("main", b"not-an-elf", &[]).is_err());

        #[cfg(target_os = "linux")]
        {
            // Emit a real ELF object that contains a relocation (loading a constant string).
            let mut backend = EvmForgeBackend::new(true).unwrap();
            let ptr_ty = backend.type_ptr();
            {
                let (mut bcx, _) = backend
                    .build_function("main", Some(ptr_ty), &[], &[], Linkage::Public)
                    .unwrap();
                let s = bcx.str_const("reloc_test");
                bcx.ret(&[s]);
            }
            backend.verify_module().unwrap();
            let mut obj = Vec::new();
            backend.write_object(&mut obj).unwrap();

            // Corrupt the first SHT_RELA entry's `r_offset` so it exceeds `.text` size.
            let e_shoff = u64::from_le_bytes(obj[40..48].try_into().unwrap()) as usize;
            let e_shentsize = u16::from_le_bytes(obj[58..60].try_into().unwrap()) as usize;
            let e_shnum = u16::from_le_bytes(obj[60..62].try_into().unwrap()) as usize;
            let mut patched = false;
            for i in 0..e_shnum {
                let sh = e_shoff + i * e_shentsize;
                let sh_type = u32::from_le_bytes(obj[sh + 4..sh + 8].try_into().unwrap());
                if sh_type == 4 {
                    let sh_offset =
                        u64::from_le_bytes(obj[sh + 24..sh + 32].try_into().unwrap()) as usize;
                    obj[sh_offset..sh_offset + 8].copy_from_slice(&0x10_0000u64.to_le_bytes());
                    patched = true;
                    break;
                }
            }
            assert!(patched, "expected SHT_RELA section in compiled Forge object");

            let err = link_jit_object("main", &obj, &[]).unwrap_err();
            assert!(
                err.to_string().contains("exceeds section size"),
                "unexpected error for OOB relocation: {err}"
            );
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn links_and_executes_real_macho_object_with_rodata_and_external_call() {
        // Compile a real Mach-O object for the host CPU architecture (`x86_64-apple-darwin` or
        // `aarch64-apple-darwin`) containing both an external call (`BRANCH` / `BRANCH26`) and
        // constant data (`SIGNED` / `PAGE21`+`PAGEOFF12`), link it in-memory, and execute it live!
        let darwin_triple = if cfg!(target_arch = "x86_64") {
            "x86_64-apple-darwin"
        } else {
            "aarch64-apple-darwin"
        };
        let mut backend = EvmForgeBackend::new(true).unwrap();
        let i64_ty = backend.type_int(64);
        {
            let (mut bcx, _) = backend
                .build_function(
                    "macho_entry",
                    Some(i64_ty),
                    &[i64_ty, i64_ty],
                    &["a", "b"],
                    Linkage::Public,
                )
                .unwrap();
            let ext = bcx.add_function(
                "macho_ext_add",
                &[i64_ty, i64_ty],
                Some(i64_ty),
                None,
                Linkage::Import,
                evm2_jit_backend::CallConv::Default,
            );
            let a = bcx.fn_param(0);
            let b = bcx.fn_param(1);
            let sum = bcx.call(ext, &[a, b]).unwrap();
            // Load a 64-bit constant from a read-only array to exercise Mach-O data relocations.
            let arr = bcx.const_array(i64_ty, &[11, 22, 33]);
            let idx2 = bcx.iconst(i64_ty, 2);
            let elem_ptr = bcx.gep(i64_ty, arr, &[idx2], "e2");
            let c33 = bcx.load(i64_ty, elem_ptr, "c33");
            let total = bcx.iadd(sum, c33);
            bcx.ret(&[total]);
        }
        backend.verify_module().unwrap();
        backend.optimize_module().unwrap();

        let isa = forge::lookup_isa_with(darwin_triple, Default::default(), FramePointers::MayOmit)
            .unwrap();
        backend.module.decls.x86_64 = cfg!(target_arch = "x86_64");
        let (funcs, _) = forge::compile_functions(isa.as_ref(), &backend.module, 1).unwrap();
        let opts = ObjectOptions {
            unwind_info: false,
            fold_identical: true,
            static_reloc: false,
            no_unique_section_names: false,
            function_sections: false,
        };
        let macho_bytes =
            forge_object::write_object(isa.triple(), &backend.module.decls, &funcs, &opts).unwrap();

        let (addr, _loaded) = link_jit_object(
            "macho_entry",
            &macho_bytes,
            &[("macho_ext_add", macho_ext_add as *const () as usize)],
        )
        .unwrap();
        let func: unsafe extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(addr) };
        assert_eq!(unsafe { func(4, 6) }, (4 + 6) * 3 + 33);
        assert_eq!(unsafe { func(-5, 12) }, (-5 + 12) * 3 + 33);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn rejects_out_of_range_non_call_pc32_and_oversized_section_align() {
        // 1. Direct unit check of x86_64 PC32 safety: out-of-range PC32 on a non-call/jmp opcode
        //    (e.g. `lea` / `mov` with addend != -4 or opcode != 0xE8/0xE9) must error instead of
        //    silently pointing data accesses at a `jmp [rip+0]` trampoline.
        let mut rx_buf = [0u8; 64];
        rx_buf[3] = 0x8D;
        let mut ro_buf = [0u8; 16];
        let mut stub_cursor = 32usize;
        let mut got_cursor = 0usize;
        let mut stubs = FxHashMap::default();
        let mut got_slots = FxHashMap::default();
        let mut ctx = RelocContext {
            rx_ptr: rx_buf.as_mut_ptr(),
            rx_total: rx_buf.len(),
            stub_cursor: &mut stub_cursor,
            stubs: &mut stubs,
            ro_ptr: ro_buf.as_mut_ptr(),
            ro_total: ro_buf.len(),
            got_cursor: &mut got_cursor,
            got_slots: &mut got_slots,
        };
        let patch_ptr = unsafe { rx_buf.as_mut_ptr().add(4) };
        let patch_addr = patch_ptr as usize;
        let far_target = patch_addr.wrapping_add(0x2_0000_0000usize);
        let err = arch::apply_relocation(
            RelocationFlags::Elf { r_type: object::elf::R_X86_64_PC32 },
            patch_ptr,
            patch_addr,
            4,
            far_target,
            -4,
            false,
            &mut ctx,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("out of 32-bit range"),
            "expected PC32 range rejection, got: {err}"
        );

        // 2. Oversized section alignment (> host page size) must be rejected cleanly.
        #[cfg(target_os = "linux")]
        {
            let mut backend = EvmForgeBackend::new(true).unwrap();
            {
                let (mut bcx, _) =
                    backend.build_function("main", None, &[], &[], Linkage::Public).unwrap();
                bcx.ret(&[]);
            }
            let mut obj = Vec::new();
            backend.write_object(&mut obj).unwrap();
            let e_shoff = u64::from_le_bytes(obj[40..48].try_into().unwrap()) as usize;
            let e_shentsize = u16::from_le_bytes(obj[58..60].try_into().unwrap()) as usize;
            let e_shnum = u16::from_le_bytes(obj[60..62].try_into().unwrap()) as usize;
            let big_align = (host_page_size() as u64) * 2;
            let mut patched = false;
            for i in 0..e_shnum {
                let sh = e_shoff + i * e_shentsize;
                let sh_type = u32::from_le_bytes(obj[sh + 4..sh + 8].try_into().unwrap());
                let sh_flags = u64::from_le_bytes(obj[sh + 8..sh + 16].try_into().unwrap());
                if sh_type == 1 && (sh_flags & 4) != 0 {
                    obj[sh + 48..sh + 56].copy_from_slice(&big_align.to_le_bytes());
                    patched = true;
                    break;
                }
            }
            assert!(patched, "expected .text section header");
            let err = link_jit_object("main", &obj, &[]).unwrap_err();
            assert!(
                err.to_string().contains("exceeds host page size"),
                "unexpected error for oversized alignment: {err}"
            );
        }
    }
}
