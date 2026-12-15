//! Long-running `OutOfProcess` Forge JIT memory-release and `/proc/self/maps` VMA leak test.

use std::ops::ControlFlow;

#[cfg(target_os = "linux")]
mod linux_test {
    use alloy_primitives::{Address, Bytes, U256, keccak256};
    use evm2::{
        BaseEvmTypes, Evm, Precompiles, SpecId,
        bytecode::Bytecode,
        env::BlockEnvExt,
        ethereum::ethereum_tx_registry,
        evm::EmptyDB,
        interpreter::{InstrStop, Interpreter, MessageExt},
    };
    use evm2_jit_forge::jit_memory_usage;
    use evm2_jit_runtime::{
        evm2_evm::run_interpreter,
        runtime::{
            BackendSelection, JitBackend, JitMode, LookupCode, LookupDecision, LookupRequest,
            ProgramKind, RuntimeCacheKey, RuntimeConfig, RuntimeTuning,
        },
    };
    use std::{
        fs, thread,
        time::{Duration, Instant},
    };

    const TOTAL_CONTRACTS: usize = 120;

    fn anon_rx_vmas() -> (usize, usize) {
        let maps = fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
        let mut count = 0usize;
        let mut total_bytes = 0usize;
        for line in maps.lines() {
            let mut parts = line.split_whitespace();
            let Some(range) = parts.next() else { continue };
            let Some(perms) = parts.next() else { continue };
            let _offset = parts.next();
            let _dev = parts.next();
            let _inode = parts.next();
            let pathname = parts.next();
            if perms == "r-xp"
                && pathname.is_none()
                && let Some((start, end)) = range.split_once('-')
                && let (Ok(s), Ok(e)) =
                    (usize::from_str_radix(start, 16), usize::from_str_radix(end, 16))
            {
                count += 1;
                total_bytes += e.saturating_sub(s);
            }
        }
        (count, total_bytes)
    }

    fn contract_returning_u16(val: u16) -> Bytes {
        let [hi, lo] = val.to_be_bytes();
        // PUSH2 val; PUSH1 0; MSTORE; PUSH1 32; PUSH1 0; RETURN
        Bytes::from(vec![0x61, hi, lo, 0x60, 0x00, 0x52, 0x60, 0x20, 0x60, 0x00, 0xf3])
    }

    fn execute_contract(backend: &JitBackend, addr: Address, bytecode: Bytecode) -> Bytes {
        let mut host = Evm::<BaseEvmTypes>::new(
            SpecId::CANCUN,
            BlockEnvExt::default(),
            ethereum_tx_registry(SpecId::CANCUN),
            EmptyDB::default(),
            Precompiles::base(SpecId::CANCUN),
        );
        let message = MessageExt {
            gas_limit: 1_000_000,
            destination: addr,
            code: bytecode,
            ..MessageExt::default()
        };
        let mut interpreter = Interpreter::<BaseEvmTypes>::new(&message);
        let stop = run_interpreter(backend, &mut interpreter, &mut host);
        assert_eq!(stop, Some(InstrStop::Return), "expected compiled JIT Return");
        Bytes::copy_from_slice(interpreter.output())
    }

    pub(super) fn run() {
        let (base_vmas, base_rx_bytes) = anon_rx_vmas();
        assert_eq!(jit_memory_usage().total_bytes(), 0, "expected clean initial jit memory");

        let backend = JitBackend::new(RuntimeConfig {
            enabled: true,
            blocking: true,
            jit_mode: JitMode::OutOfProcess,
            backend: BackendSelection::Forge,
            tuning: RuntimeTuning {
                jit_worker_count: 1,
                resident_code_cache_bytes: 32 * 1024,
                eviction_sweep_interval: Duration::from_millis(10),
                idle_evict_duration: Some(Duration::from_millis(50)),
                jit_helper_memory_limit_bytes: 2 * 1024 * 1024 * 1024,
                ..RuntimeTuning::default()
            },
            ..RuntimeConfig::default()
        })
        .expect("create OutOfProcess Forge JitBackend");

        let mut peak_resident = 0usize;
        let mut peak_code_bytes = 0usize;
        let mut peak_vma_delta = 0usize;
        let mut peak_rx_delta = 0usize;

        for i in 0..TOTAL_CONTRACTS {
            let val = (i + 1) as u16;
            let code = contract_returning_u16(val);
            let hash = keccak256(&code);
            let bytecode = Bytecode::new_legacy(code);
            let decision = backend.lookup(LookupRequest {
                key: RuntimeCacheKey { code_hash: hash, spec_id: SpecId::CANCUN },
                code: LookupCode::Bytecode(&bytecode),
            });
            let prog = match decision {
                LookupDecision::Compiled(p) => p,
                other => panic!("contract {i} failed to compile in OutOfProcess Forge: {other:?}"),
            };
            assert_eq!(prog.kind, ProgramKind::Jit);
            drop(prog);

            let addr = Address::with_last_byte((i % 200 + 1) as u8);
            let out = execute_contract(&backend, addr, bytecode);
            assert_eq!(
                out.as_ref(),
                U256::from(val).to_be_bytes::<32>(),
                "contract {i} output mismatch"
            );

            // Give the 10ms sweep loop a chance to reclaim memory under the 32 KiB cap.
            if i % 8 == 7 {
                thread::sleep(Duration::from_millis(20));
            }
            let s = backend.stats();
            peak_resident = peak_resident.max(s.resident_entries as usize);
            peak_code_bytes = peak_code_bytes.max(s.jit_code_bytes as usize);
            let (cur_vmas, cur_rx) = anon_rx_vmas();
            peak_vma_delta = peak_vma_delta.max(cur_vmas.saturating_sub(base_vmas));
            peak_rx_delta = peak_rx_delta.max(cur_rx.saturating_sub(base_rx_bytes));
        }

        // Wait for idle eviction to drain all remaining entries to 0 before shutdown.
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let s = backend.stats();
            if s.resident_entries == 0 && jit_memory_usage().total_bytes() == 0 {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        let mid_stats = backend.stats();
        assert_eq!(mid_stats.compilations_succeeded as usize, TOTAL_CONTRACTS);
        assert_eq!(mid_stats.compilations_failed, 0);
        assert_eq!(mid_stats.interpreter_fallbacks, 0);
        assert!(
            mid_stats.lookup_hits >= TOTAL_CONTRACTS as u64,
            "expected native execution hits, got {}",
            mid_stats.lookup_hits
        );
        assert_eq!(mid_stats.jit_helper_spawns, 1);
        assert_eq!(mid_stats.jit_helper_restarts, 0);
        assert_eq!(mid_stats.jit_helper_timeouts, 0);
        assert_eq!(mid_stats.jit_helper_disconnects, 0);
        assert!(
            mid_stats.evictions >= (TOTAL_CONTRACTS as u64) - 16,
            "expected continuous evictions, got {}",
            mid_stats.evictions
        );
        assert!(
            peak_vma_delta < TOTAL_CONTRACTS / 2,
            "expected bounded live r-xp VMAs during churn, peak_vma_delta={peak_vma_delta}"
        );

        drop(backend);

        let after_mem = jit_memory_usage();
        let (after_vmas, after_rx_bytes) = anon_rx_vmas();
        assert_eq!(after_mem.total_bytes(), 0, "leaked jit memory after drop: {after_mem:?}");
        assert_eq!(
            (after_vmas, after_rx_bytes),
            (base_vmas, base_rx_bytes),
            "leaked anonymous r-xp VMAs after shutdown: base=({base_vmas},{base_rx_bytes}) after=({after_vmas},{after_rx_bytes})"
        );

        println!(
            "OUT_OF_PROCESS_FORGE_MEMORY_OK contracts={TOTAL_CONTRACTS} lookup_hits={} evictions={} helper_spawns={} restarts={} peak_resident={} peak_code_bytes={} peak_vma_delta={} peak_rx_delta={} after_jit_bytes={} after_vma_delta={}",
            mid_stats.lookup_hits,
            mid_stats.evictions,
            mid_stats.jit_helper_spawns,
            mid_stats.jit_helper_restarts,
            peak_resident,
            peak_code_bytes,
            peak_vma_delta,
            peak_rx_delta,
            after_mem.total_bytes(),
            after_vmas.saturating_sub(base_vmas),
        );
    }
}

fn main() {
    if let ControlFlow::Break(()) =
        evm2_jit_runtime::runtime::maybe_run_jit_helper().expect("jit helper")
    {
        return;
    }

    #[cfg(target_os = "linux")]
    linux_test::run();
}
