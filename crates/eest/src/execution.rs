use evm2::{BaseEvmTypes, Evm};
#[cfg(any(feature = "jit", feature = "forge"))]
use evm2_jit_runtime::{
    evm2_evm::JitInterpreterRunner,
    runtime::{BackendSelection, JitBackend},
};
use std::{error::Error, fmt};

/// EEST execution backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Run through the evm2 interpreter.
    #[default]
    Interpreter,
    /// Run through the evm2 JIT runtime, falling back to the interpreter for unsupported code.
    #[cfg(any(feature = "jit", feature = "forge"))]
    Jit,
    /// Run through the evm2 AOT runtime, falling back to the interpreter for unsupported code.
    #[cfg(any(feature = "jit", feature = "forge"))]
    Aot,
}

#[cfg(any(feature = "jit", feature = "forge"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompiledMode {
    Jit,
    Aot,
}

#[cfg(any(feature = "jit", feature = "forge"))]
impl CompiledMode {
    #[inline]
    pub(crate) const fn execution_mode(self) -> ExecutionMode {
        match self {
            Self::Jit => ExecutionMode::Jit,
            Self::Aot => ExecutionMode::Aot,
        }
    }

    #[inline]
    pub(crate) const fn suffix(self) -> &'static str {
        match self {
            Self::Jit => "jit",
            Self::Aot => "aot",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ExecutionResourceError(String);

impl fmt::Display for ExecutionResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "jit runtime error: {}", self.0)
    }
}

impl Error for ExecutionResourceError {}

#[derive(Clone, Debug)]
pub(crate) struct ExecutionResources {
    #[cfg(any(feature = "jit", feature = "forge"))]
    backend: Option<JitBackend>,
}

impl ExecutionResources {
    #[cfg(any(feature = "jit", feature = "forge"))]
    pub(crate) fn new(
        mode: ExecutionMode,
        backend: BackendSelection,
    ) -> Result<Self, ExecutionResourceError> {
        let backend = match mode {
            ExecutionMode::Interpreter => None,
            ExecutionMode::Jit | ExecutionMode::Aot => {
                let aot = mode == ExecutionMode::Aot;
                Some(crate::jit::make_backend(aot, backend).map_err(ExecutionResourceError)?)
            }
        };
        Ok(Self { backend })
    }

    #[cfg(not(any(feature = "jit", feature = "forge")))]
    pub(crate) const fn new(mode: ExecutionMode) -> Result<Self, ExecutionResourceError> {
        let _ = mode;
        Ok(Self {})
    }

    #[cfg(any(feature = "jit", feature = "forge"))]
    #[inline]
    pub(crate) fn configure_evm(&self, _evm: &mut Evm<'_, BaseEvmTypes>) {
        if let Some(backend) = &self.backend {
            _evm.set_interpreter_runner(JitInterpreterRunner::new(backend.clone()));
        }
    }

    /// Fails if a compilation failed or a frame fell back to the interpreter, since the test
    /// would then pass without exercising compiled code.
    #[cfg(any(feature = "jit", feature = "forge"))]
    pub(crate) fn check_compilations(&self) -> Result<(), ExecutionResourceError> {
        let Some(backend) = &self.backend else { return Ok(()) };
        let stats = backend.stats();
        let (failed, fallbacks) = (stats.compilations_failed, stats.interpreter_fallbacks);
        if failed == 0 && fallbacks == 0 {
            return Ok(());
        }
        Err(ExecutionResourceError(format!(
            "{failed} compilation(s) failed and {fallbacks} frame(s) fell back to the interpreter \
             in this run; rerun with RUST_LOG=warn for the cause"
        )))
    }

    #[cfg(not(any(feature = "jit", feature = "forge")))]
    #[inline]
    pub(crate) const fn check_compilations(&self) -> Result<(), ExecutionResourceError> {
        let _ = self;
        Ok(())
    }

    #[cfg(any(feature = "jit", feature = "forge"))]
    pub(crate) fn print_runtime_stats(&self) {
        if let Some(backend) = &self.backend {
            let stats = backend.stats();
            println!(
                "Runtime backend: {} hits, {} misses, {} resident",
                stats.lookup_hits, stats.lookup_misses, stats.resident_entries,
            );
        }
    }

    #[cfg(not(any(feature = "jit", feature = "forge")))]
    #[inline]
    pub(crate) const fn configure_evm(&self, _evm: &mut Evm<'_, BaseEvmTypes>) {
        let _ = self;
    }
}
