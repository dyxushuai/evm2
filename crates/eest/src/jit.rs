use evm2_jit_runtime::{
    OptimizationLevel,
    runtime::{
        ArtifactStore, BackendSelection, JitBackend, RuntimeArtifactStore, RuntimeConfig,
        RuntimeTuning,
    },
};
use std::{env, sync::Arc};

const EEST_OPT_LEVEL_ENV: &str = "EVM2_EEST_OPT_LEVEL";

fn eest_opt_level() -> Result<OptimizationLevel, String> {
    let Some(raw) = env::var_os(EEST_OPT_LEVEL_ENV) else {
        return Ok(OptimizationLevel::None);
    };
    let val = raw.to_string_lossy();
    match val.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "0" | "o0" => Ok(OptimizationLevel::None),
        "less" | "1" | "o1" => Ok(OptimizationLevel::Less),
        "default" | "2" | "o2" => Ok(OptimizationLevel::Default),
        "aggressive" | "3" | "o3" => Ok(OptimizationLevel::Aggressive),
        other => Err(format!(
            "unsupported {EEST_OPT_LEVEL_ENV}={other}; expected none/0, less/1, default/2, or aggressive/3"
        )),
    }
}

pub(crate) fn make_backend(aot: bool, backend: BackendSelection) -> Result<JitBackend, String> {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let opt_level = eest_opt_level()?;
    let store = if aot {
        Some(Arc::new(RuntimeArtifactStore::new().map_err(|err| err.to_string())?)
            as Arc<dyn ArtifactStore>)
    } else {
        None
    };
    JitBackend::new(RuntimeConfig {
        enabled: true,
        blocking: true,
        aot,
        backend,
        store,
        tuning: RuntimeTuning {
            jit_hot_threshold: 0,
            jit_worker_count: cpus,
            jit_opt_level: opt_level,
            aot_opt_level: opt_level,
            // Every resident program holds memory mappings, and the full corpus compiles more
            // distinct programs than a default `vm.max_map_count` allows. A small budget evicts old
            // programs.
            resident_code_cache_bytes: 8 * 1024 * 1024,
            ..Default::default()
        },
        ..Default::default()
    })
    .map_err(|err| err.to_string())
}
