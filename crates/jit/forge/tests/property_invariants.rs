//! Zero-dependency native JIT property and invariant regression tests for `evm2-jit-forge`.
//!
//! Each JIT kernel is compiled once (at `O0` and `O2`) and invoked directly across exhaustive
//! boundary vectors and deterministic SplitMix64 pseudorandom inputs so thousands of native
//! executions finish in well under a second.

#![cfg(any(target_os = "linux", target_os = "macos"))]

use alloy_primitives::U256;
use evm2_jit_backend::{
    Attribute, Backend, BackendConfig, Builder, FunctionAttributeLocation, IntCC, Linkage,
    OptimizationLevel, TypeMethods,
};
use evm2_jit_forge::{EvmForgeBackend, ForgeValue, LoadedJitModule};
use std::sync::Arc;

const SIGN_BIT: U256 = U256::from_limbs([0, 0, 0, 1 << 63]);

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    const fn next_u256(&mut self) -> U256 {
        U256::from_limbs([self.next_u64(), self.next_u64(), self.next_u64(), self.next_u64()])
    }
}

fn boundary_u256s() -> Vec<U256> {
    vec![
        U256::ZERO,
        U256::ONE,
        U256::from(2u64),
        U256::from(31u64),
        U256::from(32u64),
        U256::from(63u64),
        U256::from(64u64),
        U256::from(u64::MAX - 1),
        U256::from(u64::MAX),
        U256::from_limbs([0, 1, 0, 0]),
        U256::from_limbs([u64::MAX, u64::MAX, 0, 0]),
        U256::from_limbs([0, 0, 1, 0]),
        U256::from_limbs([u64::MAX, u64::MAX, u64::MAX, 0]),
        U256::from_limbs([0, 0, 0, 1]),
        U256::from_limbs([0x5555_5555_5555_5555; 4]),
        U256::from_limbs([0xAAAA_AAAA_AAAA_AAAA; 4]),
        SIGN_BIT - U256::ONE,
        SIGN_BIT,
        SIGN_BIT + U256::ONE,
        U256::MAX - U256::from(31u64),
        U256::MAX - U256::ONE,
        U256::MAX,
    ]
}

fn ref_icmp(cc: IntCC, x: U256, y: U256) -> bool {
    match cc {
        IntCC::Equal => x == y,
        IntCC::NotEqual => x != y,
        IntCC::UnsignedLessThan => x < y,
        IntCC::UnsignedLessThanOrEqual => x <= y,
        IntCC::UnsignedGreaterThan => x > y,
        IntCC::UnsignedGreaterThanOrEqual => x >= y,
        IntCC::SignedLessThan => (x ^ SIGN_BIT) < (y ^ SIGN_BIT),
        IntCC::SignedLessThanOrEqual => (x ^ SIGN_BIT) <= (y ^ SIGN_BIT),
        IntCC::SignedGreaterThan => (x ^ SIGN_BIT) > (y ^ SIGN_BIT),
        IntCC::SignedGreaterThanOrEqual => (x ^ SIGN_BIT) >= (y ^ SIGN_BIT),
    }
}

fn ref_sar(x: U256, shift: usize) -> U256 {
    if shift == 0 {
        return x;
    }
    let neg = x.bit(255);
    if shift >= 256 {
        return if neg { U256::MAX } else { U256::ZERO };
    }
    let logical = x.wrapping_shr(shift);
    if neg { logical | U256::MAX.wrapping_shl(256 - shift) } else { logical }
}

fn ref_sdiv(a: U256, b: U256) -> U256 {
    if b.is_zero() {
        return U256::ZERO;
    }
    let a_neg = a.bit(255);
    let b_neg = b.bit(255);
    let abs_a = if a_neg { a.wrapping_neg() } else { a };
    let abs_b = if b_neg { b.wrapping_neg() } else { b };
    let q = abs_a / abs_b;
    if a_neg ^ b_neg { q.wrapping_neg() } else { q }
}

fn ref_srem(a: U256, b: U256) -> U256 {
    if b.is_zero() {
        return U256::ZERO;
    }
    let a_neg = a.bit(255);
    let b_neg = b.bit(255);
    let abs_a = if a_neg { a.wrapping_neg() } else { a };
    let abs_b = if b_neg { b.wrapping_neg() } else { b };
    let r = abs_a % abs_b;
    if a_neg { r.wrapping_neg() } else { r }
}

type BinOpFn = unsafe extern "C" fn(*const [u64; 4], *const [u64; 4], *mut [u64; 4]);
type BinOvfFn = unsafe extern "C" fn(*const [u64; 4], *const [u64; 4], *mut [u64; 4]) -> u8;

fn compile_u256_binop(
    name: &str,
    opt: OptimizationLevel,
    build: impl FnOnce(&mut evm2_jit_forge::EvmForgeBuilder<'_>, ForgeValue, ForgeValue) -> ForgeValue,
) -> (BinOpFn, Arc<LoadedJitModule>) {
    let mut backend = EvmForgeBackend::new(false).unwrap();
    backend.apply_config(BackendConfig { opt_level: opt, ..Default::default() });
    let ptr = backend.type_ptr();
    let i256 = backend.type_int(256);
    let id = {
        let (mut bcx, id) = backend
            .build_function(name, None, &[ptr, ptr, ptr], &["a", "b", "out"], Linkage::Public)
            .unwrap();
        let a_ptr = bcx.fn_param(0);
        let b_ptr = bcx.fn_param(1);
        let out_ptr = bcx.fn_param(2);
        let va = bcx.load(i256, a_ptr, "a");
        let vb = bcx.load(i256, b_ptr, "b");
        let res = build(&mut bcx, va, vb);
        bcx.store(res, out_ptr);
        bcx.ret(&[]);
        id
    };
    backend.verify_module().unwrap();
    backend.optimize_module().unwrap();
    let addr = backend.jit_function(id).unwrap();
    let module = backend.take_last_loaded_module().unwrap();
    let func: BinOpFn = unsafe { std::mem::transmute(addr) };
    (func, module)
}

fn compile_u256_ovf(
    name: &str,
    opt: OptimizationLevel,
    build: impl FnOnce(
        &mut evm2_jit_forge::EvmForgeBuilder<'_>,
        ForgeValue,
        ForgeValue,
    ) -> (ForgeValue, ForgeValue),
) -> (BinOvfFn, Arc<LoadedJitModule>) {
    let mut backend = EvmForgeBackend::new(false).unwrap();
    backend.apply_config(BackendConfig { opt_level: opt, ..Default::default() });
    let ptr = backend.type_ptr();
    let i1 = backend.type_int(1);
    let i256 = backend.type_int(256);
    let id = {
        let (mut bcx, id) = backend
            .build_function(name, Some(i1), &[ptr, ptr, ptr], &["a", "b", "out"], Linkage::Public)
            .unwrap();
        let a_ptr = bcx.fn_param(0);
        let b_ptr = bcx.fn_param(1);
        let out_ptr = bcx.fn_param(2);
        let va = bcx.load(i256, a_ptr, "a");
        let vb = bcx.load(i256, b_ptr, "b");
        let (res, ovf) = build(&mut bcx, va, vb);
        bcx.store(res, out_ptr);
        bcx.ret(&[ovf]);
        id
    };
    backend.verify_module().unwrap();
    backend.optimize_module().unwrap();
    let addr = backend.jit_function(id).unwrap();
    let module = backend.take_last_loaded_module().unwrap();
    let func: BinOvfFn = unsafe { std::mem::transmute(addr) };
    (func, module)
}

#[inline]
fn call_binop(f: BinOpFn, a: U256, b: U256) -> U256 {
    let mut out = [0u64; 4];
    unsafe { f(a.as_limbs(), b.as_limbs(), &mut out) };
    U256::from_limbs(out)
}

#[inline]
fn call_ovf(f: BinOvfFn, a: U256, b: U256) -> (U256, u8) {
    let mut out = [0u64; 4];
    let ovf = unsafe { f(a.as_limbs(), b.as_limbs(), &mut out) };
    (U256::from_limbs(out), ovf)
}

#[test]
fn prop_i256_ops_exact_across_boundaries_and_random_o0_o2() {
    let boundaries = boundary_u256s();
    let mut rng = SplitMix64::new(0xE2F0_2560_1337_CAFE);
    let mut pairs = Vec::with_capacity(boundaries.len() * boundaries.len() + 1024);
    for &a in &boundaries {
        for &b in &boundaries {
            pairs.push((a, b));
        }
    }
    for _ in 0..1024 {
        pairs.push((rng.next_u256(), rng.next_u256()));
    }

    for opt in [OptimizationLevel::None, OptimizationLevel::Default] {
        let (f_add, _m0) = compile_u256_binop("p_add", opt, |b, x, y| b.iadd(x, y));
        let (f_sub, _m1) = compile_u256_binop("p_sub", opt, |b, x, y| b.isub(x, y));
        let (f_mul, _m2) = compile_u256_binop("p_mul", opt, |b, x, y| b.imul(x, y));
        let (f_and, _m3) = compile_u256_binop("p_and", opt, |b, x, y| b.bitand(x, y));
        let (f_or, _m4) = compile_u256_binop("p_or", opt, |b, x, y| b.bitor(x, y));
        let (f_xor, _m5) = compile_u256_binop("p_xor", opt, |b, x, y| b.bitxor(x, y));
        let (f_not, _m6) = compile_u256_binop("p_not", opt, |b, x, _| b.bitnot(x));
        let (f_shl, _m7) = compile_u256_binop("p_shl", opt, |b, x, y| b.ishl(x, y));
        let (f_ushr, _m8) = compile_u256_binop("p_ushr", opt, |b, x, y| b.ushr(x, y));
        let (f_sshr, _m9) = compile_u256_binop("p_sshr", opt, |b, x, y| b.sshr(x, y));
        let (f_umax, _m10) = compile_u256_binop("p_umax", opt, |b, x, y| b.umax(x, y));
        let (f_umin, _m11) = compile_u256_binop("p_umin", opt, |b, x, y| b.umin(x, y));
        let (f_usat, _m12) = compile_u256_binop("p_usat", opt, |b, x, y| b.uadd_sat(x, y));
        let (f_clz, _m13) = compile_u256_binop("p_clz", opt, |b, x, _| b.clz(x));
        let (f_pop, _m14) = compile_u256_binop("p_pop", opt, |b, x, _| b.popcnt(x));
        let (f_bsw, _m15) = compile_u256_binop("p_bsw", opt, |b, x, _| b.bswap(x));
        let (f_uadd_ovf, _m16) =
            compile_u256_ovf("p_uadd_ovf", opt, |b, x, y| b.uadd_overflow(x, y));
        let (f_usub_ovf, _m17) =
            compile_u256_ovf("p_usub_ovf", opt, |b, x, y| b.usub_overflow(x, y));

        for &(a, b) in &pairs {
            assert_eq!(call_binop(f_add, a, b), a.wrapping_add(b), "add {opt:?} {a} {b}");
            assert_eq!(call_binop(f_sub, a, b), a.wrapping_sub(b), "sub {opt:?} {a} {b}");
            assert_eq!(call_binop(f_mul, a, b), a.wrapping_mul(b), "mul {opt:?} {a} {b}");
            assert_eq!(call_binop(f_and, a, b), a & b, "and {opt:?}");
            assert_eq!(call_binop(f_or, a, b), a | b, "or {opt:?}");
            assert_eq!(call_binop(f_xor, a, b), a ^ b, "xor {opt:?}");
            assert_eq!(call_binop(f_not, a, b), !a, "not {opt:?}");
            assert_eq!(call_binop(f_umax, a, b), a.max(b), "umax {opt:?}");
            assert_eq!(call_binop(f_umin, a, b), a.min(b), "umin {opt:?}");
            assert_eq!(call_binop(f_usat, a, b), a.saturating_add(b), "uadd_sat {opt:?}");
            assert_eq!(call_binop(f_clz, a, b), U256::from(a.leading_zeros()), "clz {opt:?}");
            assert_eq!(call_binop(f_pop, a, b), U256::from(a.count_ones()), "popcnt {opt:?}");
            assert_eq!(
                call_binop(f_bsw, a, b),
                U256::from_be_bytes(a.to_le_bytes::<32>()),
                "bswap {opt:?}"
            );

            let (sum, sum_ovf) = call_ovf(f_uadd_ovf, a, b);
            let (want_sum, want_sum_ovf) = a.overflowing_add(b);
            assert_eq!((sum, sum_ovf), (want_sum, u8::from(want_sum_ovf)), "uadd_ovf {opt:?}");

            let (diff, diff_ovf) = call_ovf(f_usub_ovf, a, b);
            let (want_diff, want_diff_ovf) = a.overflowing_sub(b);
            assert_eq!((diff, diff_ovf), (want_diff, u8::from(want_diff_ovf)), "usub_ovf {opt:?}");

            // Dynamic shifts mod 256 (Forge IR wrapping shift domain).
            let sh = (b.as_limbs()[0] & 255) as usize;
            let sh_u = U256::from(sh);
            assert_eq!(call_binop(f_shl, a, sh_u), a.wrapping_shl(sh), "shl {opt:?} {a} << {sh}");
            assert_eq!(call_binop(f_ushr, a, sh_u), a.wrapping_shr(sh), "ushr {opt:?} {a} >> {sh}");
            assert_eq!(call_binop(f_sshr, a, sh_u), ref_sar(a, sh), "sshr {opt:?} {a} >>> {sh}");
        }

        // Full 256-bit division / remainder across all boundary pairs + 256 random pairs.
        let (f_udiv, _d0) = compile_u256_binop("p_udiv", opt, |b, x, y| b.udiv(x, y));
        let (f_urem, _d1) = compile_u256_binop("p_urem", opt, |b, x, y| b.urem(x, y));
        let (f_sdiv, _d2) = compile_u256_binop("p_sdiv", opt, |b, x, y| b.sdiv(x, y));
        let (f_srem, _d3) = compile_u256_binop("p_srem", opt, |b, x, y| b.srem(x, y));

        let mut div_pairs: Vec<(U256, U256)> = Vec::new();
        for &a in &boundaries {
            for &b in &boundaries {
                div_pairs.push((a, b));
            }
        }
        for _ in 0..256 {
            div_pairs.push((rng.next_u256(), rng.next_u256()));
        }
        for &(a, b) in &div_pairs {
            let want_udiv = if b.is_zero() { U256::ZERO } else { a / b };
            let want_urem = if b.is_zero() { U256::ZERO } else { a % b };
            assert_eq!(call_binop(f_udiv, a, b), want_udiv, "udiv {opt:?} {a} / {b}");
            assert_eq!(call_binop(f_urem, a, b), want_urem, "urem {opt:?} {a} % {b}");
            assert_eq!(call_binop(f_sdiv, a, b), ref_sdiv(a, b), "sdiv {opt:?} {a} / {b}");
            assert_eq!(call_binop(f_srem, a, b), ref_srem(a, b), "srem {opt:?} {a} % {b}");
        }
    }
}

#[test]
fn prop_i256_constant_shifts_across_limb_boundaries() {
    let mut xs = boundary_u256s();
    let mut rng = SplitMix64::new(0x51F7_64C0_FFEE);
    xs.extend((0..64).map(|_| rng.next_u256()));

    for opt in [OptimizationLevel::None, OptimizationLevel::Default] {
        for shift in [0usize, 1, 63, 64, 65, 127, 128, 129, 160, 191, 192, 193, 224, 255] {
            let (shl, _left) = compile_u256_binop("shl_const", opt, |b, x, _| {
                let k = b.iconst_256(U256::from(shift));
                b.ishl(x, k)
            });
            let (shr, _right) = compile_u256_binop("shr_const", opt, |b, x, _| {
                let k = b.iconst_256(U256::from(shift));
                b.ushr(x, k)
            });
            let (sar, _signed) = compile_u256_binop("sar_const", opt, |b, x, _| {
                let k = b.iconst_256(U256::from(shift));
                b.sshr(x, k)
            });
            for &x in &xs {
                assert_eq!(call_binop(shl, x, U256::ZERO), x << shift, "shl {opt:?} {x} {shift}");
                assert_eq!(call_binop(shr, x, U256::ZERO), x >> shift, "shr {opt:?} {x} {shift}");
                assert_eq!(
                    call_binop(sar, x, U256::ZERO),
                    ref_sar(x, shift),
                    "sar {opt:?} {x} {shift}"
                );
            }
        }
    }
}

#[test]
fn prop_i256_const_fast_paths_and_all_icmp_predicates() {
    let mut xs = boundary_u256s();
    let mut rng = SplitMix64::new(0xABCD_1234_5678_9EF0);
    for _ in 0..128 {
        xs.push(rng.next_u256());
    }

    let const_ks = [
        U256::ZERO,
        U256::ONE,
        U256::from(2u64),
        U256::from(7u64),
        U256::from(32u64),
        U256::from(u64::MAX),
        U256::ONE << 63,
        U256::ONE << 64,
        U256::ONE << 130,
        U256::ONE << 254,
        SIGN_BIT,
        (U256::ONE << 63usize).wrapping_neg(),
        (U256::ONE << 130usize).wrapping_neg(),
        (U256::ONE << 254usize).wrapping_neg(),
        U256::from(32u64).wrapping_neg(),
        U256::from(7u64).wrapping_neg(),
        U256::from(2u64).wrapping_neg(),
        U256::MAX,
    ];

    for &k in &const_ks {
        let (f_add_r, _m0) = compile_u256_binop("add_r", OptimizationLevel::Default, |b, x, _| {
            let c = b.iconst_256(k);
            b.iadd(x, c)
        });
        let (f_add_l, _m1) = compile_u256_binop("add_l", OptimizationLevel::Default, |b, x, _| {
            let c = b.iconst_256(k);
            b.iadd(c, x)
        });
        let (f_sub_r, _m2) = compile_u256_binop("sub_r", OptimizationLevel::Default, |b, x, _| {
            let c = b.iconst_256(k);
            b.isub(x, c)
        });
        let (f_mul_r, _m3) = compile_u256_binop("mul_r", OptimizationLevel::Default, |b, x, _| {
            let c = b.iconst_256(k);
            b.imul(x, c)
        });
        let (f_sdiv_r, _m4) =
            compile_u256_binop("sdiv_r", OptimizationLevel::Default, |b, x, _| {
                let c = b.iconst_256(k);
                b.sdiv(x, c)
            });
        let (f_srem_r, _m5) =
            compile_u256_binop("srem_r", OptimizationLevel::Default, |b, x, _| {
                let c = b.iconst_256(k);
                b.srem(x, c)
            });
        let (f_udiv_r, _m6) =
            compile_u256_binop("udiv_r", OptimizationLevel::Default, |b, x, _| {
                let c = b.iconst_256(k);
                b.udiv(x, c)
            });
        let (f_urem_r, _m7) =
            compile_u256_binop("urem_r", OptimizationLevel::Default, |b, x, _| {
                let c = b.iconst_256(k);
                b.urem(x, c)
            });

        for &x in &xs {
            assert_eq!(call_binop(f_add_r, x, U256::ZERO), x.wrapping_add(k), "add_r {x} {k}");
            assert_eq!(call_binop(f_add_l, x, U256::ZERO), k.wrapping_add(x), "add_l {k} {x}");
            assert_eq!(call_binop(f_sub_r, x, U256::ZERO), x.wrapping_sub(k), "sub_r {x} {k}");
            assert_eq!(call_binop(f_mul_r, x, U256::ZERO), x.wrapping_mul(k), "mul_r {x} {k}");
            assert_eq!(call_binop(f_sdiv_r, x, U256::ZERO), ref_sdiv(x, k), "sdiv_r {x} {k}");
            assert_eq!(call_binop(f_srem_r, x, U256::ZERO), ref_srem(x, k), "srem_r {x} {k}");
            let want_udiv = if k.is_zero() { U256::ZERO } else { x / k };
            let want_urem = if k.is_zero() { U256::ZERO } else { x % k };
            assert_eq!(call_binop(f_udiv_r, x, U256::ZERO), want_udiv, "udiv_r {x} {k}");
            assert_eq!(call_binop(f_urem_r, x, U256::ZERO), want_urem, "urem_r {x} {k}");
        }
    }

    let all_ccs = [
        IntCC::Equal,
        IntCC::NotEqual,
        IntCC::UnsignedLessThan,
        IntCC::UnsignedLessThanOrEqual,
        IntCC::UnsignedGreaterThan,
        IntCC::UnsignedGreaterThanOrEqual,
        IntCC::SignedLessThan,
        IntCC::SignedLessThanOrEqual,
        IntCC::SignedGreaterThan,
        IntCC::SignedGreaterThanOrEqual,
    ];
    let cmp_ks =
        [U256::ZERO, U256::ONE, U256::from(u64::MAX), U256::ONE << 64, SIGN_BIT, U256::MAX];
    for cc in all_ccs {
        let (f_dyn, _m) = compile_u256_binop("cmp_d", OptimizationLevel::Default, |b, x, y| {
            let c = b.icmp(cc, x, y);
            b.zext(b.type_int(256), c)
        });
        for &a in &xs[..40] {
            for &b in &xs[..40] {
                assert_eq!(
                    call_binop(f_dyn, a, b),
                    U256::from(u8::from(ref_icmp(cc, a, b))),
                    "cmp_dyn {cc:?} {a} {b}"
                );
            }
        }
        for &k in &cmp_ks {
            let (f_r, _mr) = compile_u256_binop("cmp_r", OptimizationLevel::Default, |b, x, _| {
                let kv = b.iconst_256(k);
                let c = b.icmp(cc, x, kv);
                b.zext(b.type_int(256), c)
            });
            let (f_l, _ml) = compile_u256_binop("cmp_l", OptimizationLevel::Default, |b, _, y| {
                let kv = b.iconst_256(k);
                let c = b.icmp(cc, kv, y);
                b.zext(b.type_int(256), c)
            });
            for &x in &xs {
                assert_eq!(
                    call_binop(f_r, x, U256::ZERO),
                    U256::from(u8::from(ref_icmp(cc, x, k))),
                    "cmp_r {cc:?} {x} {k}"
                );
                assert_eq!(
                    call_binop(f_l, U256::ZERO, x),
                    U256::from(u8::from(ref_icmp(cc, k, x))),
                    "cmp_l {cc:?} {k} {x}"
                );
            }
        }
    }
}

#[test]
fn prop_switch_wide_integers_never_truncate_high_bits() {
    // Regression for wide switch truncation: switching on I256/I160/I128 values with matching low
    // 64 bits and non-zero upper bits MUST hit `default`, even when `u64::MAX` is also a target
    // case and the merge block uses a `phi`.
    for bits in [128u32, 160u32, 256u32] {
        let mut backend = EvmForgeBackend::new(false).unwrap();
        let ptr = backend.type_ptr();
        let i64_ty = backend.type_int(64);
        let wide_ty = backend.type_int(bits);
        let id = {
            let (mut bcx, id) = backend
                .build_function("wide_switch", Some(i64_ty), &[ptr], &["idx_ptr"], Linkage::Public)
                .unwrap();
            let idx_ptr = bcx.fn_param(0);
            let idx = bcx.load(wide_ty, idx_ptr, "idx");
            let b0 = bcx.create_block("b0");
            let b42 = bcx.create_block("b42");
            let bmax = bcx.create_block("bmax");
            let bdef = bcx.create_block("bdef");
            let merge = bcx.create_block("merge");
            bcx.switch(idx, bdef, &[(0, b0), (42, b42), (u64::MAX, bmax)], true);

            bcx.switch_to_block(b0);
            let v0 = bcx.iconst(i64_ty, 10);
            bcx.br(merge);

            bcx.switch_to_block(b42);
            let v42 = bcx.iconst(i64_ty, 20);
            bcx.br(merge);

            bcx.switch_to_block(bmax);
            let vmax = bcx.iconst(i64_ty, 30);
            bcx.br(merge);

            bcx.switch_to_block(bdef);
            let vdef = bcx.iconst(i64_ty, 999);
            bcx.br(merge);

            bcx.switch_to_block(merge);
            let out = bcx.phi(i64_ty, &[(v0, b0), (v42, b42), (vmax, bmax), (vdef, bdef)]);
            bcx.ret(&[out]);
            id
        };
        backend.verify_module().unwrap();
        backend.optimize_module().unwrap();
        let addr = backend.jit_function(id).unwrap();
        let _module = backend.take_last_loaded_module().unwrap();
        let func: unsafe extern "C" fn(*const [u64; 4]) -> i64 =
            unsafe { std::mem::transmute(addr) };

        let run = |limbs: [u64; 4]| -> i64 { unsafe { func(&limbs) } };
        assert_eq!(run([0, 0, 0, 0]), 10, "bits={bits} case 0");
        assert_eq!(run([42, 0, 0, 0]), 20, "bits={bits} case 42");
        assert_eq!(run([u64::MAX, 0, 0, 0]), 30, "bits={bits} case u64::MAX");
        assert_eq!(run([7, 0, 0, 0]), 999, "bits={bits} default");
        // High-bit collisions MUST jump to default (999), never truncate to 0 / 42 / u64::MAX!
        assert_eq!(run([0, 1, 0, 0]), 999, "bits={bits} hi64=1 lo=0");
        assert_eq!(run([42, 1, 0, 0]), 999, "bits={bits} hi64=1 lo=42");
        assert_eq!(run([u64::MAX, 1, 0, 0]), 999, "bits={bits} hi64=1 lo=u64::MAX");
        if bits >= 160 {
            assert_eq!(run([42, 0, 1, 0]), 999, "bits={bits} limb2=1 lo=42");
            assert_eq!(run([42, 0, 0x8000_0000, 0]), 999, "bits={bits} bit159=1 lo=42");
        }
        if bits == 256 {
            assert_eq!(run([42, 0, 0, 1]), 999, "bits={bits} limb3=1 lo=42");
            assert_eq!(run([u64::MAX, u64::MAX, u64::MAX, u64::MAX]), 999, "bits=256 U256::MAX");
        }
    }
}

#[test]
fn prop_i1_ops_preserve_zero_one_invariant() {
    // Exhaustive over all (a, b) in {0, 1} x {0, 1} for I1 arithmetic, overflow, shifts, and cmp.
    let mut backend = EvmForgeBackend::new(false).unwrap();
    let i1 = backend.type_int(1);
    let i8_ty = backend.type_int(8);
    let ptr = backend.type_ptr();
    let id = {
        let (mut bcx, id) = backend
            .build_function("i1_suite", None, &[i1, i1, ptr], &["a", "b", "out"], Linkage::Public)
            .unwrap();
        let a = bcx.fn_param(0);
        let b = bcx.fn_param(1);
        let out = bcx.fn_param(2);

        let (add_sum, add_ovf) = bcx.uadd_overflow(a, b);
        let (sub_diff, sub_ovf) = bcx.usub_overflow(a, b);
        let shl = bcx.ishl(a, b);
        let ushr = bcx.ushr(a, b);
        let sshr = bcx.sshr(a, b);
        let sat = bcx.uadd_sat(a, b);
        let not_a = bcx.bitnot(a);
        let slt = bcx.icmp(IntCC::SignedLessThan, a, b);

        let results = [add_sum, add_ovf, sub_diff, sub_ovf, shl, ushr, sshr, sat, not_a, slt];
        for (i, val) in results.into_iter().enumerate() {
            let idx = bcx.iconst(backend_i64(&bcx), i as i64);
            let slot = bcx.gep(i8_ty, out, &[idx], "slot");
            bcx.store(val, slot);
        }
        bcx.ret(&[]);
        id
    };
    backend.verify_module().unwrap();
    backend.optimize_module().unwrap();
    let addr = backend.jit_function(id).unwrap();
    let _module = backend.take_last_loaded_module().unwrap();
    let func: unsafe extern "C" fn(u8, u8, *mut u8) = unsafe { std::mem::transmute(addr) };

    for a in 0u8..=1 {
        for b in 0u8..=1 {
            let mut out = [0xAAu8; 10];
            unsafe { func(a, b, out.as_mut_ptr()) };
            for (idx, &v) in out.iter().enumerate() {
                assert!(v <= 1, "I1 invariant violated at idx={idx} for ({a},{b}): got {v}");
            }
            // In 1-bit signed two's complement, 0 => 0 and 1 => -1.
            let a_s: i8 = if a == 1 { -1 } else { 0 };
            let b_s: i8 = if b == 1 { -1 } else { 0 };
            assert_eq!(out[0], a ^ b, "uadd_overflow sum ({a},{b})");
            assert_eq!(out[1], a & b, "uadd_overflow ovf ({a},{b})");
            assert_eq!(out[2], a ^ b, "usub_overflow diff ({a},{b})");
            assert_eq!(out[3], (a ^ 1) & b, "usub_overflow ovf ({a},{b})");
            assert_eq!(out[4], (a << b) & 1, "ishl ({a},{b})");
            assert_eq!(out[5], (a >> b) & 1, "ushr ({a},{b})");
            assert_eq!(out[6], a, "sshr ({a},{b})");
            assert_eq!(out[7], a | b, "uadd_sat ({a},{b})");
            assert_eq!(out[8], a ^ 1, "bitnot ({a})");
            assert_eq!(out[9], u8::from(a_s < b_s), "signed lt ({a},{b})");
        }
    }
}

fn backend_i64(bcx: &evm2_jit_forge::EvmForgeBuilder<'_>) -> evm2_jit_forge::ForgeType {
    bcx.type_int(64)
}

#[test]
fn prop_param_attrs_after_wide_params_promote_and_run_correctly() {
    // Regression for Bug #3: Param(2) after (I256, I160) lowers to IR param index 7 (4 + 3).
    // Attributes attached to Param(2) must land on IR param 7 (never on limb 2 of I256!),
    // allowing `stack_promote` to promote the loop on `Param(2)` safely and accurately.
    let mut backend = EvmForgeBackend::new(false).unwrap();
    let i256 = backend.type_int(256);
    let i160 = backend.type_int(160);
    let ptr = backend.type_ptr();
    let i64_ty = backend.type_int(64);
    let id = {
        let (mut bcx, id) = backend
            .build_function(
                "wide_param_attrs",
                Some(i64_ty),
                &[i256, i160, ptr],
                &["w", "addr", "buf"],
                Linkage::Public,
            )
            .unwrap();
        for attr in [
            Attribute::Writable,
            Attribute::NoAlias,
            Attribute::NoCapture,
            Attribute::Dereferenceable(64),
        ] {
            bcx.add_function_attribute(None, attr, FunctionAttributeLocation::Param(2));
        }

        let w = bcx.fn_param(0);
        let n_init = bcx.ireduce(i64_ty, w);
        let buf = bcx.fn_param(2);
        let c0 = bcx.iconst(i64_ty, 0);
        let c1 = bcx.iconst(i64_ty, 1);
        let slot1 = bcx.gep(i64_ty, buf, &[c1], "s1");

        // Preheader initializes buf[0] = n_init, buf[1] = 0.
        bcx.store(n_init, buf);
        bcx.store(c0, slot1);
        let head = bcx.create_block("head");
        let body = bcx.create_block("body");
        let exit = bcx.create_block("exit");
        bcx.br(head);

        bcx.switch_to_block(head);
        let cur_n = bcx.load(i64_ty, buf, "n");
        let done = bcx.icmp(IntCC::Equal, cur_n, c0);
        bcx.brif(done, exit, body);

        bcx.switch_to_block(body);
        let cur_acc = bcx.load(i64_ty, slot1, "acc");
        let next_acc = bcx.iadd(cur_acc, cur_n);
        let next_n = bcx.isub(cur_n, c1);
        bcx.store(next_acc, slot1);
        bcx.store(next_n, buf);
        bcx.br(head);

        bcx.switch_to_block(exit);
        let out = bcx.load(i64_ty, slot1, "out");
        bcx.ret(&[out]);
        id
    };
    backend.verify_module().unwrap();
    backend.optimize_module().unwrap();
    let addr = backend.jit_function(id).unwrap();
    let _module = backend.take_last_loaded_module().unwrap();

    // Lowered signature: (u64, u64, u64, u64, u64, u64, u32, *mut [u64; 8]) -> i64
    // Wrap via a small helper? Better: pass I256/I160/Ptr via standard System V ABI?
    // On x86_64 SysV, 7 integer args exceed 6 GPRs so arg 6 (u32) & arg 7 (*mut u64) are on stack,
    // which matches Rust `extern "C" fn(u64, u64, u64, u64, u64, u64, u32, *mut u64) -> i64`!
    let func: unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u32, *mut u64) -> i64 =
        unsafe { std::mem::transmute(addr) };

    for n in 0u64..=20 {
        let mut buf = [0xDEAD_BEEFu64; 8];
        let ret = unsafe { func(n, 0, 0, 0, 0, 0, 0, buf.as_mut_ptr()) };
        let expected = (n * (n + 1) / 2) as i64;
        assert_eq!(ret, expected, "sum(1..={n}) return mismatch");
        assert_eq!(buf[0], 0, "buf[0] writeback mismatch for n={n}");
        assert_eq!(buf[1], expected as u64, "buf[1] writeback mismatch for n={n}");
    }
}

#[test]
fn prop_i160_signed_and_unsigned_cmp_and_bswap() {
    let mut backend = EvmForgeBackend::new(false).unwrap();
    let ptr = backend.type_ptr();
    let i160 = backend.type_int(160);
    let i1 = backend.type_int(1);
    let id = {
        let (mut bcx, id) = backend
            .build_function(
                "i160_cmp_bswap",
                Some(i1),
                &[ptr, ptr, ptr],
                &["a", "b", "out_bswap"],
                Linkage::Public,
            )
            .unwrap();
        let a_ptr = bcx.fn_param(0);
        let b_ptr = bcx.fn_param(1);
        let out_ptr = bcx.fn_param(2);
        let a = bcx.load(i160, a_ptr, "a");
        let b = bcx.load(i160, b_ptr, "b");
        let slt = bcx.icmp(IntCC::SignedLessThan, a, b);
        let swapped = bcx.bswap(a);
        bcx.store(swapped, out_ptr);
        bcx.ret(&[slt]);
        id
    };
    backend.verify_module().unwrap();
    backend.optimize_module().unwrap();
    let addr = backend.jit_function(id).unwrap();
    let _module = backend.take_last_loaded_module().unwrap();
    let func: unsafe extern "C" fn(*const [u8; 20], *const [u8; 20], *mut [u8; 20]) -> u8 =
        unsafe { std::mem::transmute(addr) };

    let neg_one = [0xFFu8; 20];
    let zero = [0x00u8; 20];
    let mut int_min = [0x00u8; 20];
    int_min[19] = 0x80;
    let mut int_max = [0xFFu8; 20];
    int_max[19] = 0x7F;
    let sample: [u8; 20] = std::array::from_fn(|i| (i as u8) + 1);

    for (a, b, want_slt) in [
        (neg_one, zero, 1u8),
        (zero, neg_one, 0u8),
        (int_min, int_max, 1u8),
        (int_max, int_min, 0u8),
        (int_min, neg_one, 1u8),
        (sample, sample, 0u8),
    ] {
        let mut swapped = [0u8; 20];
        let got = unsafe { func(&a, &b, &mut swapped) };
        assert_eq!(got, want_slt, "i160 slt mismatch");
        let mut expected_swap = a;
        expected_swap.reverse();
        assert_eq!(swapped, expected_swap, "i160 bswap mismatch");
    }
}
