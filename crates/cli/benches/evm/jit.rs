use crate::fixture::Suites;
use alloy_primitives::{B256, map::B256Map};
use criterion::{BatchSize, BenchmarkGroup, black_box, measurement::WallTime};
use evm2::{
    BaseEvmTypes, Evm, InterpreterRunner, Precompiles, SpecId,
    env::BlockEnv,
    ethereum::{RecoveredTxEnvelope, ethereum_tx_registry},
    evm::InMemoryDB,
    interpreter::{InstrStop, Interpreter},
};
use evm2_cli::evm_bench::{BenchCase, JitBench};
use evm2_jit_context::{EvmCompilerFn, can_run_compiled};
use evm2_jit_runtime::{EvmCompiler, OptimizationLevel};
use std::{borrow::Cow, collections::HashMap, sync::Arc};

#[cfg(feature = "forge")]
use evm2_jit_forge::EvmForgeBackend;

#[cfg(feature = "jit")]
use evm2_jit_llvm::EvmLlvmBackend;

type BenchEvm = Evm<'static, BaseEvmTypes>;

#[derive(Debug)]
enum BenchCompiler {
    #[cfg(feature = "jit")]
    Llvm(EvmCompiler<EvmLlvmBackend>),
    #[cfg(feature = "forge")]
    Forge(EvmCompiler<EvmForgeBackend>),
}

impl BenchCompiler {
    fn new(opt_level: OptimizationLevel) -> Self {
        let selection = std::env::var("EVM2_JIT_BACKEND").ok();
        match selection.as_deref().map(str::to_ascii_lowercase).as_deref() {
            Some("forge") => Self::new_forge(opt_level),
            Some("llvm") => Self::new_llvm(opt_level),
            Some("auto") | None => {
                #[cfg(feature = "jit")]
                {
                    Self::new_llvm(opt_level)
                }
                #[cfg(all(not(feature = "jit"), feature = "forge"))]
                {
                    Self::new_forge(opt_level)
                }
            }
            Some(other) => panic!("unknown EVM2_JIT_BACKEND: {other}"),
        }
    }

    fn new_llvm(opt_level: OptimizationLevel) -> Self {
        #[cfg(feature = "jit")]
        {
            let mut compiler =
                EvmCompiler::new_llvm(false).expect("LLVM JIT compiler must initialize");
            compiler.set_opt_level(opt_level);
            Self::Llvm(compiler)
        }
        #[cfg(not(feature = "jit"))]
        {
            let _ = opt_level;
            panic!("LLVM backend requested, but the `jit` feature is not enabled");
        }
    }

    fn new_forge(opt_level: OptimizationLevel) -> Self {
        #[cfg(feature = "forge")]
        {
            let mut compiler =
                EvmCompiler::new_forge(false).expect("Forge JIT compiler must initialize");
            compiler.set_opt_level(opt_level);
            Self::Forge(compiler)
        }
        #[cfg(not(feature = "forge"))]
        {
            let _ = opt_level;
            panic!("Forge backend requested, but the `forge` feature is not enabled");
        }
    }

    fn translate(&mut self, name: &str, code: &[u8], spec: SpecId) -> u32 {
        match self {
            #[cfg(feature = "jit")]
            Self::Llvm(c) => {
                c.translate(name, code, spec).expect("benchmark translation must succeed")
            }
            #[cfg(feature = "forge")]
            Self::Forge(c) => {
                c.translate(name, code, spec).expect("benchmark translation must succeed")
            }
        }
    }

    unsafe fn jit(&mut self, name: &str, code: &[u8], spec: SpecId) -> EvmCompilerFn {
        match self {
            #[cfg(feature = "jit")]
            Self::Llvm(c) => unsafe { c.jit(name, code, spec) },
            #[cfg(feature = "forge")]
            Self::Forge(c) => unsafe { c.jit(name, code, spec) },
        }
        .expect("benchmark JIT compilation must succeed")
    }

    unsafe fn jit_function(&mut self, id: u32) -> EvmCompilerFn {
        match self {
            #[cfg(feature = "jit")]
            Self::Llvm(c) => unsafe { c.jit_function(id) },
            #[cfg(feature = "forge")]
            Self::Forge(c) => unsafe { c.jit_function(id) },
        }
        .expect("benchmark JIT compilation must succeed")
    }

    fn clear_ir(&mut self) {
        match self {
            #[cfg(feature = "jit")]
            Self::Llvm(c) => c.clear_ir(),
            #[cfg(feature = "forge")]
            Self::Forge(c) => c.clear_ir(),
        }
        .expect("benchmark JIT compiler IR must clear");
    }
}

#[derive(Debug)]
pub(crate) struct Compiler {
    compiler: BenchCompiler,
    /// Functions compiled so far, shared by fixtures that contain the same contract.
    functions: HashMap<(B256, SpecId), EvmCompilerFn>,
}

impl Compiler {
    pub(crate) fn new() -> Self {
        Self { compiler: BenchCompiler::new(OptimizationLevel::Default), functions: HashMap::new() }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedBench {
    name: Cow<'static, str>,
    jit: JitBench,
    spec: SpecId,
    block: BlockEnv,
    db: InMemoryDB,
    tx: RecoveredTxEnvelope,
    entry_bytecode: Option<alloy_primitives::Bytes>,
    functions: Arc<B256Map<EvmCompilerFn>>,
}

impl PreparedBench {
    pub(crate) fn load(
        bench: &BenchCase,
        suites: &Suites,
        compiler: &mut Compiler,
    ) -> Option<Self> {
        if bench.jit == JitBench::Skip {
            return None;
        }

        let spec = bench.transaction_spec().expect("transaction benchmark must have a spec");
        let suite = suites.get(bench.fixture_path);
        let case = suite.case(&bench.name, spec);
        let accounts = case.compiled_accounts();
        if accounts.is_empty() {
            return None;
        }

        let mut functions = B256Map::default();
        for account in accounts {
            let func = *compiler.functions.entry((account.code_hash, spec)).or_insert_with(|| {
                let name = format!("contract_{:x}_{spec:?}", account.code_hash);
                let func = unsafe { compiler.compiler.jit(&name, account.bytecode.as_ref(), spec) };
                compiler.compiler.clear_ir();
                func
            });
            functions.insert(account.code_hash, func);
        }

        Some(Self {
            name: bench.name.clone(),
            jit: bench.jit,
            spec,
            block: case.block(),
            db: case.state(),
            tx: case.tx(),
            entry_bytecode: case.entry_bytecode(),
            functions: Arc::new(functions),
        })
    }

    pub(crate) fn sanity_check(&self) {
        let interpreter = self.run_interpreter().unwrap_or_else(|err| {
            panic!("{} interpreter benchmark transaction must execute: {err:?}", self.name)
        });
        let jit = self.run_jit().unwrap_or_else(|err| {
            panic!("{} JIT benchmark transaction must execute: {err:?}", self.name)
        });
        assert!(
            interpreter.is_success(),
            "{} benchmark transaction must succeed: {:?}",
            self.name,
            interpreter.stop
        );
        assert_eq!(interpreter, jit, "{} interpreter and JIT results differ", self.name);
    }

    pub(crate) fn bench(&self, group: &mut BenchmarkGroup<'_, WallTime>) {
        if let Some(bytecode) = &self.entry_bytecode {
            group.bench_function(format!("{}/jit/translate", self.name), |b| {
                b.iter_batched_ref(
                    || BenchCompiler::new(OptimizationLevel::Default),
                    |compiler| {
                        compiler.translate(self.name.as_ref(), bytecode.as_ref(), self.spec);
                    },
                    BatchSize::PerIteration,
                )
            });

            if self.jit == JitBench::Full {
                group.bench_function(format!("{}/jit/compile", self.name), |b| {
                    b.iter_batched_ref(
                        || {
                            let mut compiler = BenchCompiler::new(OptimizationLevel::default());
                            let id = compiler.translate(
                                self.name.as_ref(),
                                bytecode.as_ref(),
                                self.spec,
                            );
                            (compiler, id)
                        },
                        |(compiler, id)| unsafe {
                            compiler.jit_function(*id);
                        },
                        BatchSize::PerIteration,
                    )
                });
            }
        }

        group.bench_function(format!("{}/jit/run", self.name), |b| {
            b.iter_batched(
                || Runner::new(self),
                |mut runner| {
                    black_box(runner.run().unwrap_or_else(|err| {
                        panic!("{} JIT benchmark transaction must execute: {err:?}", self.name)
                    }))
                },
                BatchSize::SmallInput,
            );
        });
    }

    fn run_interpreter(&self) -> evm2::registry::HandlerResult<evm2::TxResult> {
        let mut evm = new_evm(self.spec, self.block, self.db.clone());
        evm.transact(&self.tx).map(evm2::ExecutedTx::commit)
    }

    fn run_jit(&self) -> evm2::registry::HandlerResult<evm2::TxResult> {
        let mut runner = Runner::new(self);
        runner.run()
    }
}

struct Runner {
    evm: BenchEvm,
    tx: RecoveredTxEnvelope,
}

impl Runner {
    fn new(prepared: &PreparedBench) -> Self {
        let mut evm = new_evm(prepared.spec, prepared.block, prepared.db.clone());
        evm.set_interpreter_runner(FixedJitRunner { functions: Arc::clone(&prepared.functions) });
        Self { evm, tx: prepared.tx.clone() }
    }

    fn run(&mut self) -> evm2::registry::HandlerResult<evm2::TxResult> {
        self.evm.transact(&self.tx).map(evm2::ExecutedTx::commit)
    }
}

#[derive(Clone, Debug)]
struct FixedJitRunner {
    functions: Arc<B256Map<EvmCompilerFn>>,
}

impl InterpreterRunner<BaseEvmTypes> for FixedJitRunner {
    fn run<'frame, 'host>(
        &self,
        interpreter: &mut Interpreter<'frame, 'host, BaseEvmTypes>,
        host: &mut Evm<'host, BaseEvmTypes>,
    ) -> Option<InstrStop> {
        if !can_run_compiled(interpreter) {
            return None;
        }
        let func = *self.functions.get(&interpreter.original_bytecode_hash())?;
        interpreter.prepare_run(host);
        Some(unsafe { func.call_with_interpreter(interpreter) })
    }
}

fn new_evm(spec: SpecId, block: BlockEnv, db: InMemoryDB) -> BenchEvm {
    BenchEvm::new(spec, block, ethereum_tx_registry(spec), db, Precompiles::base(spec))
}
