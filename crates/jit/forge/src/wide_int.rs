//! 160-bit and 256-bit integer lowering helpers for [`EvmForgeBuilder`].

use crate::{
    builder::EvmForgeBuilder,
    types::{ForgeFunc, ForgeType, ForgeValue, ValueRepr},
};
use alloy_primitives::U256;
use evm2_jit_backend::{Builder, IntCC, Linkage, TypeMethods};
use forge_ir::{BinaryOp, OverflowOp, Type as IrType, UnaryOp, Value as IrValue};

impl EvmForgeBuilder<'_> {
    pub(crate) fn alloc_i256_const(&mut self, value: U256) -> ForgeValue {
        let limbs = value.as_limbs();
        let w0 = self.ir_iconst(IrType::I64, limbs[0] as i64);
        let w1 = self.ir_iconst(IrType::I64, limbs[1] as i64);
        let w2 = self.ir_iconst(IrType::I64, limbs[2] as i64);
        let w3 = self.ir_iconst(IrType::I64, limbs[3] as i64);
        self.push_value(ValueRepr::I256 { limbs: [w0, w1, w2, w3], known_const: Some(value) })
    }

    pub(crate) fn alloc_i160_from_i64(&mut self, value: i64) -> ForgeValue {
        let sign_fill = if value < 0 { -1 } else { 0 };
        let w0 = self.ir_iconst(IrType::I64, value);
        let w1 = self.ir_iconst(IrType::I64, sign_fill);
        let w2 = self.ir_iconst(IrType::I32, sign_fill);
        self.push_value(ValueRepr::I160 { limbs: [w0, w1, w2] })
    }

    pub(crate) fn i256_limbs(&self, v: ForgeValue) -> [IrValue; 4] {
        self.repr(v).as_i256()
    }

    fn i256_nonzero_limbs(&self, limbs: [IrValue; 4]) -> usize {
        let mut n = 4;
        while n > 0 && self.is_ir_zero_i64(limbs[n - 1]) {
            n -= 1;
        }
        n
    }

    pub(crate) fn i160_limbs(&self, v: ForgeValue) -> [IrValue; 3] {
        self.repr(v).as_i160()
    }

    pub(crate) fn u128_ult(&mut self, a: (IrValue, IrValue), b: (IrValue, IrValue)) -> IrValue {
        let lo_lt = self.ir_icmp(forge_ir::IntCC::Ult, a.0, b.0);
        let hi_eq = self.ir_icmp(forge_ir::IntCC::Eq, a.1, b.1);
        let hi_lt = self.ir_icmp(forge_ir::IntCC::Ult, a.1, b.1);
        self.ir_select(hi_eq, lo_lt, hi_lt)
    }

    pub(crate) fn add128_pair(
        &mut self,
        a: (IrValue, IrValue),
        b: (IrValue, IrValue),
    ) -> (IrValue, IrValue) {
        let (r0, c0) = self.ir_overflow(OverflowOp::Uadd, a.0, b.0);
        let c0_64 = self.ir_uext(IrType::I64, c0);
        let t1 = self.ir_binary(BinaryOp::Iadd, a.1, b.1);
        let r1 = self.ir_binary(BinaryOp::Iadd, t1, c0_64);
        (r0, r1)
    }

    pub(crate) fn add128_u64(&mut self, a: (IrValue, IrValue), k: IrValue) -> (IrValue, IrValue) {
        let (r0, c0) = self.ir_overflow(OverflowOp::Uadd, a.0, k);
        let c0_64 = self.ir_uext(IrType::I64, c0);
        let r1 = self.ir_binary(BinaryOp::Iadd, a.1, c0_64);
        (r0, r1)
    }

    pub(crate) fn sub128_pair(
        &mut self,
        a: (IrValue, IrValue),
        b: (IrValue, IrValue),
    ) -> (IrValue, IrValue) {
        let (r0, b0) = self.ir_overflow(OverflowOp::Usub, a.0, b.0);
        let b0_64 = self.ir_uext(IrType::I64, b0);
        let t1 = self.ir_binary(BinaryOp::Isub, a.1, b.1);
        let r1 = self.ir_binary(BinaryOp::Isub, t1, b0_64);
        (r0, r1)
    }

    pub(crate) fn sub128_u64(&mut self, a: (IrValue, IrValue), k: IrValue) -> (IrValue, IrValue) {
        let (r0, b0) = self.ir_overflow(OverflowOp::Usub, a.0, k);
        let b0_64 = self.ir_uext(IrType::I64, b0);
        let r1 = self.ir_binary(BinaryOp::Isub, a.1, b0_64);
        (r0, r1)
    }

    fn split_commutative_const(
        &self,
        lhs: ForgeValue,
        rhs: ForgeValue,
    ) -> (ForgeValue, Option<U256>) {
        match (self.known_u256(lhs), self.known_u256(rhs)) {
            (_, Some(c)) => (lhs, Some(c)),
            (Some(c), _) => (rhs, Some(c)),
            (None, None) => (lhs, None),
        }
    }

    pub(crate) fn i256_add(&mut self, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        if let (Some(x), Some(y)) = (self.known_u256(lhs), self.known_u256(rhs)) {
            return self.alloc_i256_const(x.wrapping_add(y));
        }

        let (dyn_val, const_val) = self.split_commutative_const(lhs, rhs);

        if let Some(c) = const_val {
            if c.is_zero() {
                return dyn_val;
            }
            let neg_c = c.wrapping_neg();
            if small_u64(neg_c).is_some() {
                let neg_val = self.alloc_i256_const(neg_c);
                return self.i256_sub(dyn_val, neg_val);
            }
            if let Some(k) = small_u64(c) {
                let a = self.i256_limbs(dyn_val);
                let a_n = self.i256_nonzero_limbs(a);
                let zero = self.ir_iconst(IrType::I64, 0);
                let k_ir = self.ir_iconst(IrType::I64, k as i64);
                if a_n <= 1 {
                    let (r0, c0) = self.ir_overflow(OverflowOp::Uadd, a[0], k_ir);
                    let r1 = self.ir_uext(IrType::I64, c0);
                    return self.push_value(ValueRepr::I256 {
                        limbs: [r0, r1, zero, zero],
                        known_const: None,
                    });
                }
                let (r0, r1) = self.add128_u64((a[0], a[1]), k_ir);
                let c1 = if k == 1 {
                    let lo_or = self.ir_binary(BinaryOp::Bor, r0, r1);
                    self.ir_icmp(forge_ir::IntCC::Eq, lo_or, zero)
                } else {
                    let r1_zero = self.ir_icmp(forge_ir::IntCC::Eq, r1, zero);
                    let r0_lt = self.ir_icmp(forge_ir::IntCC::Ult, r0, k_ir);
                    self.ir_binary(BinaryOp::Band, r1_zero, r0_lt)
                };
                let c1_64 = self.ir_uext(IrType::I64, c1);
                let (r2, r3) =
                    if a_n <= 2 { (c1_64, zero) } else { self.add128_u64((a[2], a[3]), c1_64) };
                return self
                    .push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const: None });
            }
        }

        let a = self.i256_limbs(lhs);
        let b = self.i256_limbs(rhs);
        let a_n = self.i256_nonzero_limbs(a);
        let b_n = self.i256_nonzero_limbs(b);
        if a_n <= 1 && b_n <= 1 {
            let zero = self.ir_iconst(IrType::I64, 0);
            let (r0, c0) = self.ir_overflow(OverflowOp::Uadd, a[0], b[0]);
            let r1 = self.ir_uext(IrType::I64, c0);
            return self
                .push_value(ValueRepr::I256 { limbs: [r0, r1, zero, zero], known_const: None });
        }
        let (r0, r1) = self.add128_pair((a[0], a[1]), (b[0], b[1]));
        let c1 = self.u128_ult((r0, r1), (a[0], a[1]));
        let c1_64 = self.ir_uext(IrType::I64, c1);
        let (r2, r3) = if a_n <= 2 && b_n <= 2 {
            let zero = self.ir_iconst(IrType::I64, 0);
            (c1_64, zero)
        } else {
            let (t2, t3) = self.add128_pair((a[2], a[3]), (b[2], b[3]));
            self.add128_u64((t2, t3), c1_64)
        };
        self.push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const: None })
    }

    pub(crate) fn i256_sub(&mut self, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        if let (Some(x), Some(y)) = (self.known_u256(lhs), self.known_u256(rhs)) {
            return self.alloc_i256_const(x.wrapping_sub(y));
        }
        if lhs == rhs {
            return self.alloc_i256_const(U256::ZERO);
        }

        if let Some(c) = self.known_u256(rhs) {
            if c.is_zero() {
                return lhs;
            }
            let neg_c = c.wrapping_neg();
            if small_u64(neg_c).is_some() {
                let neg_val = self.alloc_i256_const(neg_c);
                return self.i256_add(lhs, neg_val);
            }
            if let Some(k) = small_u64(c) {
                let a = self.i256_limbs(lhs);
                let a_n = self.i256_nonzero_limbs(a);
                let zero = self.ir_iconst(IrType::I64, 0);
                let k_ir = self.ir_iconst(IrType::I64, k as i64);
                if a_n <= 1 {
                    let (r0, b0) = self.ir_overflow(OverflowOp::Usub, a[0], k_ir);
                    let b0_64 = self.ir_uext(IrType::I64, b0);
                    let hi = self.ir_binary(BinaryOp::Isub, zero, b0_64);
                    return self.push_value(ValueRepr::I256 {
                        limbs: [r0, hi, hi, hi],
                        known_const: None,
                    });
                }
                let (r0, r1) = self.sub128_u64((a[0], a[1]), k_ir);
                let b1 = if k == 1 {
                    let lo_or = self.ir_binary(BinaryOp::Bor, a[0], a[1]);
                    self.ir_icmp(forge_ir::IntCC::Eq, lo_or, zero)
                } else {
                    let a1_zero = self.ir_icmp(forge_ir::IntCC::Eq, a[1], zero);
                    let a0_lt = self.ir_icmp(forge_ir::IntCC::Ult, a[0], k_ir);
                    self.ir_binary(BinaryOp::Band, a1_zero, a0_lt)
                };
                let b1_64 = self.ir_uext(IrType::I64, b1);
                let (r2, r3) = if a_n <= 2 {
                    let hi = self.ir_binary(BinaryOp::Isub, zero, b1_64);
                    (hi, hi)
                } else {
                    self.sub128_u64((a[2], a[3]), b1_64)
                };
                return self
                    .push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const: None });
            }
        }

        let a = self.i256_limbs(lhs);
        let b = self.i256_limbs(rhs);
        let a_n = self.i256_nonzero_limbs(a);
        let b_n = self.i256_nonzero_limbs(b);
        if a_n <= 1 && b_n <= 1 {
            let zero = self.ir_iconst(IrType::I64, 0);
            let (r0, b0) = self.ir_overflow(OverflowOp::Usub, a[0], b[0]);
            let b0_64 = self.ir_uext(IrType::I64, b0);
            let hi = self.ir_binary(BinaryOp::Isub, zero, b0_64);
            return self.push_value(ValueRepr::I256 { limbs: [r0, hi, hi, hi], known_const: None });
        }
        let (r0, r1) = self.sub128_pair((a[0], a[1]), (b[0], b[1]));
        let b1 = self.u128_ult((a[0], a[1]), (b[0], b[1]));
        let b1_64 = self.ir_uext(IrType::I64, b1);
        let (r2, r3) = if a_n <= 2 && b_n <= 2 {
            let zero = self.ir_iconst(IrType::I64, 0);
            let hi = self.ir_binary(BinaryOp::Isub, zero, b1_64);
            (hi, hi)
        } else {
            let (t2, t3) = self.sub128_pair((a[2], a[3]), (b[2], b[3]));
            self.sub128_u64((t2, t3), b1_64)
        };
        self.push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const: None })
    }

    pub(crate) fn i256_mul(&mut self, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        if let (Some(x), Some(y)) = (self.known_u256(lhs), self.known_u256(rhs)) {
            return self.alloc_i256_const(x.wrapping_mul(y));
        }

        let (dyn_val, const_val) = self.split_commutative_const(lhs, rhs);

        if let Some(c) = const_val {
            if c.is_zero() {
                return self.alloc_i256_const(U256::ZERO);
            }
            if c == U256::ONE {
                return dyn_val;
            }
            if c.is_power_of_two() {
                let shift = c.trailing_zeros() as u32;
                let a = self.i256_limbs(dyn_val);
                let limbs = self.i256_shl_const(a, shift);
                return self.push_value(ValueRepr::I256 { limbs, known_const: None });
            }
            if let Some(k) = small_u64(c) {
                let a = self.i256_limbs(dyn_val);
                let a_n = self.i256_nonzero_limbs(a);
                let k_ir = self.ir_iconst(IrType::I64, k as i64);
                let r0 = self.ir_binary(BinaryOp::Imul, a[0], k_ir);
                let c1 = self.ir_binary(BinaryOp::Umulhi, a[0], k_ir);
                if a_n <= 1 {
                    let zero = self.ir_iconst(IrType::I64, 0);
                    return self.push_value(ValueRepr::I256 {
                        limbs: [r0, c1, zero, zero],
                        known_const: None,
                    });
                }

                let p1_lo = self.ir_binary(BinaryOp::Imul, a[1], k_ir);
                let p1_hi = self.ir_binary(BinaryOp::Umulhi, a[1], k_ir);
                let (r1, c2) = self.add128_u64((p1_lo, p1_hi), c1);
                if a_n <= 2 {
                    let zero = self.ir_iconst(IrType::I64, 0);
                    return self.push_value(ValueRepr::I256 {
                        limbs: [r0, r1, c2, zero],
                        known_const: None,
                    });
                }

                let p2_lo = self.ir_binary(BinaryOp::Imul, a[2], k_ir);
                let p2_hi = self.ir_binary(BinaryOp::Umulhi, a[2], k_ir);
                let (r2, c3) = self.add128_u64((p2_lo, p2_hi), c2);

                let p3 = self.ir_binary(BinaryOp::Imul, a[3], k_ir);
                let r3 = self.ir_binary(BinaryOp::Iadd, p3, c3);
                return self
                    .push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const: None });
            }
        }

        let a = self.i256_limbs(lhs);
        let b = self.i256_limbs(rhs);
        let a_n = self.i256_nonzero_limbs(a);
        let b_n = self.i256_nonzero_limbs(b);
        if a_n <= 1 && b_n <= 1 {
            let zero = self.ir_iconst(IrType::I64, 0);
            let r0 = self.ir_binary(BinaryOp::Imul, a[0], b[0]);
            let r1 = self.ir_binary(BinaryOp::Umulhi, a[0], b[0]);
            return self
                .push_value(ValueRepr::I256 { limbs: [r0, r1, zero, zero], known_const: None });
        }

        // Column 0: a[0] * b[0]
        let r0 = self.ir_binary(BinaryOp::Imul, a[0], b[0]);
        let c1 = self.ir_binary(BinaryOp::Umulhi, a[0], b[0]);

        // Column 1: c1 + a[0]*b[1] + a[1]*b[0]
        let p01_lo = self.ir_binary(BinaryOp::Imul, a[0], b[1]);
        let p01_hi = self.ir_binary(BinaryOp::Umulhi, a[0], b[1]);
        let (s1_lo, s1_hi) = self.add128_u64((p01_lo, p01_hi), c1);

        let p10_lo = self.ir_binary(BinaryOp::Imul, a[1], b[0]);
        let p10_hi = self.ir_binary(BinaryOp::Umulhi, a[1], b[0]);
        let (r1, c2) = self.add128_pair((s1_lo, s1_hi), (p10_lo, p10_hi));
        let c3_flag = self.u128_ult((r1, c2), (s1_lo, s1_hi));
        let mut r2 = c2;
        let mut r3 = self.ir_uext(IrType::I64, c3_flag);

        // Column 2: accumulate 128-bit partial products into (r2, r3) mod 2^128.
        for (x, y) in [(a[0], b[2]), (a[1], b[1]), (a[2], b[0])] {
            let lo = self.ir_binary(BinaryOp::Imul, x, y);
            let hi = self.ir_binary(BinaryOp::Umulhi, x, y);
            (r2, r3) = self.add128_pair((r2, r3), (lo, hi));
        }

        // Column 3: low 64 bits of cross products into r3.
        for (x, y) in [(a[0], b[3]), (a[1], b[2]), (a[2], b[1]), (a[3], b[0])] {
            let p = self.ir_binary(BinaryOp::Imul, x, y);
            r3 = self.ir_binary(BinaryOp::Iadd, r3, p);
        }

        self.push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const: None })
    }

    pub(crate) fn i256_bitwise(
        &mut self,
        op: BinaryOp,
        lhs: ForgeValue,
        rhs: ForgeValue,
    ) -> ForgeValue {
        if let (Some(x), Some(y)) = (self.known_u256(lhs), self.known_u256(rhs)) {
            let folded = match op {
                BinaryOp::Band => Some(x & y),
                BinaryOp::Bor => Some(x | y),
                BinaryOp::Bxor => Some(x ^ y),
                _ => None,
            };
            if let Some(res) = folded {
                return self.alloc_i256_const(res);
            }
        }

        let (dyn_val, const_val) = self.split_commutative_const(lhs, rhs);
        if let Some(c) = const_val {
            match op {
                BinaryOp::Band if c.is_zero() => return self.alloc_i256_const(U256::ZERO),
                BinaryOp::Band if c == U256::MAX => return dyn_val,
                BinaryOp::Bor if c.is_zero() => return dyn_val,
                BinaryOp::Bor if c == U256::MAX => return self.alloc_i256_const(U256::MAX),
                BinaryOp::Bxor if c.is_zero() => return dyn_val,
                BinaryOp::Bxor if c == U256::MAX => return self.i256_not(dyn_val),
                _ => {}
            }
        }

        let a = self.i256_limbs(lhs);
        let b = self.i256_limbs(rhs);
        let limbs = std::array::from_fn(|i| {
            let ca = self.ir_const_i64(a[i]);
            let cb = self.ir_const_i64(b[i]);
            if let (Some(x), Some(y)) = (ca, cb) {
                let folded = match op {
                    BinaryOp::Band => x & y,
                    BinaryOp::Bor => x | y,
                    BinaryOp::Bxor => x ^ y,
                    _ => return self.ir_binary(op, a[i], b[i]),
                };
                return self.ir_iconst(IrType::I64, folded);
            }
            match op {
                BinaryOp::Band => match (ca, cb) {
                    (Some(0), _) | (_, Some(0)) => self.ir_iconst(IrType::I64, 0),
                    (Some(-1), _) => b[i],
                    (_, Some(-1)) => a[i],
                    _ => self.ir_binary(op, a[i], b[i]),
                },
                BinaryOp::Bor => match (ca, cb) {
                    (Some(0), _) => b[i],
                    (_, Some(0)) => a[i],
                    (Some(-1), _) | (_, Some(-1)) => self.ir_iconst(IrType::I64, -1),
                    _ => self.ir_binary(op, a[i], b[i]),
                },
                BinaryOp::Bxor => match (ca, cb) {
                    (Some(0), _) => b[i],
                    (_, Some(0)) => a[i],
                    _ if a[i] == b[i] => self.ir_iconst(IrType::I64, 0),
                    _ => self.ir_binary(op, a[i], b[i]),
                },
                _ => self.ir_binary(op, a[i], b[i]),
            }
        });
        self.push_value(ValueRepr::I256 { limbs, known_const: None })
    }

    pub(crate) fn i256_not(&mut self, value: ForgeValue) -> ForgeValue {
        if let Some(x) = self.known_u256(value) {
            return self.alloc_i256_const(!x);
        }
        let a = self.i256_limbs(value);
        let limbs = std::array::from_fn(|i| self.ir_unary(UnaryOp::Bnot, IrType::I64, a[i]));
        self.push_value(ValueRepr::I256 { limbs, known_const: None })
    }

    pub(crate) fn i256_select(
        &mut self,
        cond: IrValue,
        then_val: ForgeValue,
        else_val: ForgeValue,
    ) -> ForgeValue {
        let t = self.i256_limbs(then_val);
        let e = self.i256_limbs(else_val);
        let limbs = std::array::from_fn(|i| {
            if t[i] == e[i]
                || (self.ir_const_i64(t[i]).is_some()
                    && self.ir_const_i64(t[i]) == self.ir_const_i64(e[i]))
            {
                t[i]
            } else {
                self.ir_select(cond, t[i], e[i])
            }
        });
        self.push_value(ValueRepr::I256 { limbs, known_const: None })
    }

    pub(crate) fn i256_icmp(&mut self, cond: IntCC, lhs: ForgeValue, rhs: ForgeValue) -> IrValue {
        const SIGN_BIT: U256 = U256::from_limbs([0, 0, 0, 1 << 63]);

        let lhs_const = self.known_u256(lhs);
        let rhs_const = self.known_u256(rhs);
        if let (Some(x), Some(y)) = (lhs_const, rhs_const) {
            let res = match cond {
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
            };
            return self.ir_iconst(IrType::I8, i64::from(res));
        }

        if matches!(cond, IntCC::Equal | IntCC::NotEqual) {
            let zero_other = if rhs_const.is_some_and(|c| c.is_zero()) {
                Some(lhs)
            } else if lhs_const.is_some_and(|c| c.is_zero()) {
                Some(rhs)
            } else {
                None
            };
            if let Some(val) = zero_other {
                let v = self.i256_limbs(val);
                let any = self.or_all_4(v);
                let zero = self.ir_iconst(IrType::I64, 0);
                let ir_cc =
                    if cond == IntCC::Equal { forge_ir::IntCC::Eq } else { forge_ir::IntCC::Ne };
                return self.ir_icmp(ir_cc, any, zero);
            }
        }

        if rhs_const.is_some_and(|c| c.is_zero())
            && matches!(cond, IntCC::SignedLessThan | IntCC::SignedGreaterThanOrEqual)
        {
            let a = self.i256_limbs(lhs);
            let zero = self.ir_iconst(IrType::I64, 0);
            let cc = if cond == IntCC::SignedLessThan {
                forge_ir::IntCC::Slt
            } else {
                forge_ir::IntCC::Sge
            };
            return self.ir_icmp(cc, a[3], zero);
        }
        if lhs_const.is_some_and(|c| c.is_zero())
            && matches!(cond, IntCC::SignedGreaterThan | IntCC::SignedLessThanOrEqual)
        {
            let b = self.i256_limbs(rhs);
            let zero = self.ir_iconst(IrType::I64, 0);
            let cc = if cond == IntCC::SignedGreaterThan {
                forge_ir::IntCC::Slt
            } else {
                forge_ir::IntCC::Sge
            };
            return self.ir_icmp(cc, b[3], zero);
        }

        if matches!(
            cond,
            IntCC::UnsignedLessThan
                | IntCC::UnsignedLessThanOrEqual
                | IntCC::UnsignedGreaterThan
                | IntCC::UnsignedGreaterThanOrEqual
        ) {
            let small_rhs = match (lhs_const.and_then(small_u64), rhs_const.and_then(small_u64)) {
                (_, Some(k)) => Some((lhs, k, cond)),
                (Some(k), None) => {
                    let flipped = match cond {
                        IntCC::UnsignedLessThan => IntCC::UnsignedGreaterThan,
                        IntCC::UnsignedLessThanOrEqual => IntCC::UnsignedGreaterThanOrEqual,
                        IntCC::UnsignedGreaterThan => IntCC::UnsignedLessThan,
                        IntCC::UnsignedGreaterThanOrEqual => IntCC::UnsignedLessThanOrEqual,
                        _ => unreachable!(),
                    };
                    Some((rhs, k, flipped))
                }
                (None, None) => None,
            };
            if let Some((val, k, norm_cond)) = small_rhs {
                let a = self.i256_limbs(val);
                let zero = self.ir_iconst(IrType::I64, 0);
                if k == 0 {
                    return match norm_cond {
                        IntCC::UnsignedLessThan => self.ir_iconst(IrType::I8, 0),
                        IntCC::UnsignedGreaterThanOrEqual => self.ir_iconst(IrType::I8, 1),
                        IntCC::UnsignedGreaterThan => {
                            let any = self.or_all_4(a);
                            self.ir_icmp(forge_ir::IntCC::Ne, any, zero)
                        }
                        IntCC::UnsignedLessThanOrEqual => {
                            let any = self.or_all_4(a);
                            self.ir_icmp(forge_ir::IntCC::Eq, any, zero)
                        }
                        _ => unreachable!(),
                    };
                }
                let a_n = self.i256_nonzero_limbs(a);
                let k_ir = self.ir_iconst(IrType::I64, k as i64);
                if a_n <= 1 {
                    let ir_cc = match norm_cond {
                        IntCC::UnsignedLessThan => forge_ir::IntCC::Ult,
                        IntCC::UnsignedLessThanOrEqual => forge_ir::IntCC::Ule,
                        IntCC::UnsignedGreaterThan => forge_ir::IntCC::Ugt,
                        IntCC::UnsignedGreaterThanOrEqual => forge_ir::IntCC::Uge,
                        _ => unreachable!(),
                    };
                    return self.ir_icmp(ir_cc, a[0], k_ir);
                }
                let hi = self.or_all_4([zero, a[1], a[2], a[3]]);
                return match norm_cond {
                    IntCC::UnsignedLessThan => {
                        let hi_zero = self.ir_icmp(forge_ir::IntCC::Eq, hi, zero);
                        let lo_lt = self.ir_icmp(forge_ir::IntCC::Ult, a[0], k_ir);
                        self.ir_binary(BinaryOp::Band, hi_zero, lo_lt)
                    }
                    IntCC::UnsignedLessThanOrEqual => {
                        let hi_zero = self.ir_icmp(forge_ir::IntCC::Eq, hi, zero);
                        let lo_le = self.ir_icmp(forge_ir::IntCC::Ule, a[0], k_ir);
                        self.ir_binary(BinaryOp::Band, hi_zero, lo_le)
                    }
                    IntCC::UnsignedGreaterThan => {
                        let hi_nz = self.ir_icmp(forge_ir::IntCC::Ne, hi, zero);
                        let lo_gt = self.ir_icmp(forge_ir::IntCC::Ugt, a[0], k_ir);
                        self.ir_binary(BinaryOp::Bor, hi_nz, lo_gt)
                    }
                    IntCC::UnsignedGreaterThanOrEqual => {
                        let hi_nz = self.ir_icmp(forge_ir::IntCC::Ne, hi, zero);
                        let lo_ge = self.ir_icmp(forge_ir::IntCC::Uge, a[0], k_ir);
                        self.ir_binary(BinaryOp::Bor, hi_nz, lo_ge)
                    }
                    _ => unreachable!(),
                };
            }
        }

        let a = self.i256_limbs(lhs);
        let b = self.i256_limbs(rhs);
        let a_n = self.i256_nonzero_limbs(a);
        let b_n = self.i256_nonzero_limbs(b);
        if a_n <= 1 && b_n <= 1 {
            // Both values are non-negative u64s (sign bit a[3] = b[3] = 0), so signed == unsigned.
            let ir_cc = match cond {
                IntCC::Equal => forge_ir::IntCC::Eq,
                IntCC::NotEqual => forge_ir::IntCC::Ne,
                IntCC::UnsignedLessThan | IntCC::SignedLessThan => forge_ir::IntCC::Ult,
                IntCC::UnsignedLessThanOrEqual | IntCC::SignedLessThanOrEqual => {
                    forge_ir::IntCC::Ule
                }
                IntCC::UnsignedGreaterThan | IntCC::SignedGreaterThan => forge_ir::IntCC::Ugt,
                IntCC::UnsignedGreaterThanOrEqual | IntCC::SignedGreaterThanOrEqual => {
                    forge_ir::IntCC::Uge
                }
            };
            return self.ir_icmp(ir_cc, a[0], b[0]);
        }
        match cond {
            IntCC::Equal | IntCC::NotEqual => {
                let zero = self.ir_iconst(IrType::I64, 0);
                let mut diff: Option<IrValue> = None;
                for i in 0..4 {
                    if a[i] == b[i] {
                        continue;
                    }
                    let d = if self.is_ir_zero_i64(a[i]) {
                        if self.is_ir_zero_i64(b[i]) {
                            continue;
                        }
                        b[i]
                    } else if self.is_ir_zero_i64(b[i]) {
                        a[i]
                    } else {
                        self.ir_binary(BinaryOp::Bxor, a[i], b[i])
                    };
                    diff = Some(match diff {
                        None => d,
                        Some(acc) => self.ir_binary(BinaryOp::Bor, acc, d),
                    });
                }
                let ir_cc =
                    if cond == IntCC::Equal { forge_ir::IntCC::Eq } else { forge_ir::IntCC::Ne };
                match diff {
                    None => self.ir_iconst(IrType::I8, i64::from(cond == IntCC::Equal)),
                    Some(any) => self.ir_icmp(ir_cc, any, zero),
                }
            }
            IntCC::UnsignedLessThan => self.i256_lt(a, b, false),
            IntCC::UnsignedGreaterThan => self.i256_lt(b, a, false),
            IntCC::UnsignedLessThanOrEqual => {
                let gt = self.i256_lt(b, a, false);
                self.ir_invert_bool(gt)
            }
            IntCC::UnsignedGreaterThanOrEqual => {
                let lt = self.i256_lt(a, b, false);
                self.ir_invert_bool(lt)
            }
            IntCC::SignedLessThan => self.i256_lt(a, b, true),
            IntCC::SignedGreaterThan => self.i256_lt(b, a, true),
            IntCC::SignedLessThanOrEqual => {
                let gt = self.i256_lt(b, a, true);
                self.ir_invert_bool(gt)
            }
            IntCC::SignedGreaterThanOrEqual => {
                let lt = self.i256_lt(a, b, true);
                self.ir_invert_bool(lt)
            }
        }
    }

    fn or_all_4(&mut self, v: [IrValue; 4]) -> IrValue {
        let mut acc: Option<IrValue> = None;
        for limb in v {
            if self.is_ir_zero_i64(limb) {
                continue;
            }
            acc = Some(match acc {
                None => limb,
                Some(prev) => self.ir_binary(BinaryOp::Bor, prev, limb),
            });
        }
        acc.unwrap_or_else(|| self.ir_iconst(IrType::I64, 0))
    }

    fn i256_lt(&mut self, a: [IrValue; 4], b: [IrValue; 4], signed: bool) -> IrValue {
        let a_n = self.i256_nonzero_limbs(a);
        let b_n = self.i256_nonzero_limbs(b);
        if a_n <= 1 && b_n <= 1 {
            return self.ir_icmp(forge_ir::IntCC::Ult, a[0], b[0]);
        }
        let lo_lt = self.u128_ult((a[0], a[1]), (b[0], b[1]));
        if a_n <= 2 && b_n <= 2 {
            return lo_lt;
        }
        if !signed {
            let hi_lt = self.u128_ult((a[2], a[3]), (b[2], b[3]));
            let d2 = self.ir_binary(BinaryOp::Bxor, a[2], b[2]);
            let d3 = self.ir_binary(BinaryOp::Bxor, a[3], b[3]);
            let d23 = self.ir_binary(BinaryOp::Bor, d2, d3);
            let zero = self.ir_iconst(IrType::I64, 0);
            let hi_eq = self.ir_icmp(forge_ir::IntCC::Eq, d23, zero);
            self.ir_select(hi_eq, lo_lt, hi_lt)
        } else {
            let eq2 = self.ir_icmp(forge_ir::IntCC::Eq, a[2], b[2]);
            let lt2 = self.ir_icmp(forge_ir::IntCC::Ult, a[2], b[2]);
            let mid = self.ir_select(eq2, lo_lt, lt2);
            let eq3 = self.ir_icmp(forge_ir::IntCC::Eq, a[3], b[3]);
            let lt3 = self.ir_icmp(forge_ir::IntCC::Slt, a[3], b[3]);
            self.ir_select(eq3, mid, lt3)
        }
    }

    pub(crate) fn i256_shl(&mut self, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        if let Some(shift_const) = self.known_u256(rhs) {
            if shift_const >= U256::from(256u32) {
                return self.alloc_i256_const(U256::ZERO);
            }
            let shift = shift_const.as_limbs()[0] as u32;
            let a = self.i256_limbs(lhs);
            let limbs = self.i256_shl_const(a, shift);
            let known_const = self.known_u256(lhs).map(|x| x.wrapping_shl(shift as usize));
            return self.push_value(ValueRepr::I256 { limbs, known_const });
        }

        let a = self.i256_limbs(lhs);
        let s = self.i256_limbs(rhs)[0];
        let zero = self.ir_iconst(IrType::I64, 0);
        let mask63 = self.ir_iconst(IrType::I64, 63);
        let bit_shift = self.ir_binary(BinaryOp::Band, s, mask63);
        let six = self.ir_iconst(IrType::I64, 6);
        let three = self.ir_iconst(IrType::I64, 3);
        let limb_shift_raw = self.ir_binary(BinaryOp::Ushr, s, six);
        let limb_shift = self.ir_binary(BinaryOp::Band, limb_shift_raw, three);

        let one = self.ir_iconst(IrType::I64, 1);
        let inv_shift = self.ir_unary(UnaryOp::Bnot, IrType::I64, bit_shift);

        let b0 = self.ir_binary(BinaryOp::Ishl, a[0], bit_shift);
        let mut b = [b0; 4];
        for i in 1..4 {
            let main = self.ir_binary(BinaryOp::Ishl, a[i], bit_shift);
            let pre = self.ir_binary(BinaryOp::Ushr, a[i - 1], one);
            let carry = self.ir_binary(BinaryOp::Ushr, pre, inv_shift);
            b[i] = self.ir_binary(BinaryOp::Bor, main, carry);
        }

        // Stage 1: shift left by 2 limbs if (limb_shift & 2) != 0
        let two = self.ir_iconst(IrType::I64, 2);
        let has_2 = self.ir_binary(BinaryOp::Band, limb_shift, two);
        let s2 = self.ir_icmp(forge_ir::IntCC::Ne, has_2, zero);
        let c0 = self.ir_select(s2, zero, b[0]);
        let c1 = self.ir_select(s2, zero, b[1]);
        let c2 = self.ir_select(s2, b[0], b[2]);
        let c3 = self.ir_select(s2, b[1], b[3]);

        // Stage 2: shift left by 1 limb if (limb_shift & 1) != 0
        let one = self.ir_iconst(IrType::I64, 1);
        let has_1 = self.ir_binary(BinaryOp::Band, limb_shift, one);
        let s1 = self.ir_icmp(forge_ir::IntCC::Ne, has_1, zero);
        let r0 = self.ir_select(s1, zero, c0);
        let r1 = self.ir_select(s1, c0, c1);
        let r2 = self.ir_select(s1, c1, c2);
        let r3 = self.ir_select(s1, c2, c3);

        self.push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const: None })
    }

    pub(crate) fn i256_shr(
        &mut self,
        lhs: ForgeValue,
        rhs: ForgeValue,
        signed: bool,
    ) -> ForgeValue {
        if let Some(shift_const) = self.known_u256(rhs) {
            if shift_const >= U256::from(256u32) {
                if !signed {
                    return self.alloc_i256_const(U256::ZERO);
                }
                let a = self.i256_limbs(lhs);
                let c63 = self.ir_iconst(IrType::I64, 63);
                let sign = self.ir_binary(BinaryOp::Sshr, a[3], c63);
                return self.push_value(ValueRepr::I256 { limbs: [sign; 4], known_const: None });
            }
            let shift = shift_const.as_limbs()[0] as u32;
            let a = self.i256_limbs(lhs);
            let limbs = self.i256_shr_const(a, shift, signed);
            let known_const = if !signed {
                self.known_u256(lhs).map(|x| x.wrapping_shr(shift as usize))
            } else {
                None
            };
            return self.push_value(ValueRepr::I256 { limbs, known_const });
        }

        let a = self.i256_limbs(lhs);
        let s = self.i256_limbs(rhs)[0];
        let zero = self.ir_iconst(IrType::I64, 0);
        let c63 = self.ir_iconst(IrType::I64, 63);
        let fill = if signed { self.ir_binary(BinaryOp::Sshr, a[3], c63) } else { zero };

        let bit_shift = self.ir_binary(BinaryOp::Band, s, c63);
        let six = self.ir_iconst(IrType::I64, 6);
        let three = self.ir_iconst(IrType::I64, 3);
        let limb_shift_raw = self.ir_binary(BinaryOp::Ushr, s, six);
        let limb_shift = self.ir_binary(BinaryOp::Band, limb_shift_raw, three);

        let one = self.ir_iconst(IrType::I64, 1);
        let inv_shift = self.ir_unary(UnaryOp::Bnot, IrType::I64, bit_shift);

        let mut b = [zero; 4];
        for i in 0..3 {
            let main = self.ir_binary(BinaryOp::Ushr, a[i], bit_shift);
            let pre = self.ir_binary(BinaryOp::Ishl, a[i + 1], one);
            let carry = self.ir_binary(BinaryOp::Ishl, pre, inv_shift);
            b[i] = self.ir_binary(BinaryOp::Bor, main, carry);
        }
        b[3] =
            self.ir_binary(if signed { BinaryOp::Sshr } else { BinaryOp::Ushr }, a[3], bit_shift);

        // Stage 1: shift right by 2 limbs if (limb_shift & 2) != 0
        let two = self.ir_iconst(IrType::I64, 2);
        let has_2 = self.ir_binary(BinaryOp::Band, limb_shift, two);
        let s2 = self.ir_icmp(forge_ir::IntCC::Ne, has_2, zero);
        let c0 = self.ir_select(s2, b[2], b[0]);
        let c1 = self.ir_select(s2, b[3], b[1]);
        let c2 = self.ir_select(s2, fill, b[2]);
        let c3 = self.ir_select(s2, fill, b[3]);

        // Stage 2: shift right by 1 limb if (limb_shift & 1) != 0
        let has_1 = self.ir_binary(BinaryOp::Band, limb_shift, one);
        let s1 = self.ir_icmp(forge_ir::IntCC::Ne, has_1, zero);
        let r0 = self.ir_select(s1, c1, c0);
        let r1 = self.ir_select(s1, c2, c1);
        let r2 = self.ir_select(s1, c3, c2);
        let r3 = self.ir_select(s1, fill, c3);

        self.push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const: None })
    }

    pub(crate) fn i256_shl_const(&mut self, a: [IrValue; 4], shift: u32) -> [IrValue; 4] {
        let zero = self.ir_iconst(IrType::I64, 0);
        if shift >= 256 {
            return [zero; 4];
        }
        let limb_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        let mut b = [zero; 4];
        if bit_shift == 0 {
            b = a;
        } else {
            let bs = self.ir_iconst(IrType::I64, bit_shift as i64);
            let inv = self.ir_iconst(IrType::I64, (64 - bit_shift) as i64);
            b[0] = self.ir_binary(BinaryOp::Ishl, a[0], bs);
            for i in 1..(4 - limb_shift) {
                let main = self.ir_binary(BinaryOp::Ishl, a[i], bs);
                let carry = self.ir_binary(BinaryOp::Ushr, a[i - 1], inv);
                b[i] = self.ir_binary(BinaryOp::Bor, main, carry);
            }
        }
        let mut r = [zero; 4];
        r[limb_shift..4].copy_from_slice(&b[..(4 - limb_shift)]);
        r
    }

    pub(crate) fn i256_shr_const(
        &mut self,
        a: [IrValue; 4],
        shift: u32,
        signed: bool,
    ) -> [IrValue; 4] {
        let zero = self.ir_iconst(IrType::I64, 0);
        let fill = if signed {
            let c63 = self.ir_iconst(IrType::I64, 63);
            self.ir_binary(BinaryOp::Sshr, a[3], c63)
        } else {
            zero
        };
        if shift >= 256 {
            return [fill; 4];
        }
        let limb_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        let mut b = [zero; 4];
        if bit_shift == 0 {
            b = a;
        } else {
            let bs = self.ir_iconst(IrType::I64, bit_shift as i64);
            let inv = self.ir_iconst(IrType::I64, (64 - bit_shift) as i64);
            for i in limb_shift..3 {
                let main = self.ir_binary(BinaryOp::Ushr, a[i], bs);
                let carry = self.ir_binary(BinaryOp::Ishl, a[i + 1], inv);
                b[i] = self.ir_binary(BinaryOp::Bor, main, carry);
            }
            b[3] = self.ir_binary(if signed { BinaryOp::Sshr } else { BinaryOp::Ushr }, a[3], bs);
        }
        let mut r = [fill; 4];
        r[..(4 - limb_shift)].copy_from_slice(&b[limb_shift..4]);
        r
    }

    pub(crate) fn i256_bswap(&mut self, value: ForgeValue) -> ForgeValue {
        let a = self.i256_limbs(value);
        let r0 = self.ir_unary(UnaryOp::Bswap, IrType::I64, a[3]);
        let r1 = self.ir_unary(UnaryOp::Bswap, IrType::I64, a[2]);
        let r2 = self.ir_unary(UnaryOp::Bswap, IrType::I64, a[1]);
        let r3 = self.ir_unary(UnaryOp::Bswap, IrType::I64, a[0]);
        let known_const =
            self.known_u256(value).map(|x| U256::from_be_bytes(x.to_le_bytes::<32>()));
        self.push_value(ValueRepr::I256 { limbs: [r0, r1, r2, r3], known_const })
    }

    pub(crate) fn i160_bswap(&mut self, value: ForgeValue) -> ForgeValue {
        let [w0, w1, w2] = self.i160_limbs(value);
        let b0 = self.ir_unary(UnaryOp::Bswap, IrType::I64, w0);
        let b1 = self.ir_unary(UnaryOp::Bswap, IrType::I64, w1);
        let b2 = self.ir_unary(UnaryOp::Bswap, IrType::I32, w2);

        let c32 = self.ir_iconst(IrType::I64, 32);
        let b2_64 = self.ir_uext(IrType::I64, b2);
        let b1_lo = self.ir_binary(BinaryOp::Ishl, b1, c32);
        let new0 = self.ir_binary(BinaryOp::Bor, b1_lo, b2_64);

        let b1_hi = self.ir_binary(BinaryOp::Ushr, b1, c32);
        let b0_lo = self.ir_binary(BinaryOp::Ishl, b0, c32);
        let new1 = self.ir_binary(BinaryOp::Bor, b0_lo, b1_hi);

        let b0_hi = self.ir_binary(BinaryOp::Ushr, b0, c32);
        let new2 = self.ir_trunc(IrType::I32, b0_hi);

        self.push_value(ValueRepr::I160 { limbs: [new0, new1, new2] })
    }

    pub(crate) fn i256_clz(&mut self, value: ForgeValue) -> ForgeValue {
        let a = self.i256_limbs(value);
        let zero = self.ir_iconst(IrType::I64, 0);
        let one = self.ir_iconst(IrType::I64, 1);

        let mut acc = self.ir_iconst(IrType::I64, 256);
        for (idx, &limb) in a.iter().enumerate() {
            let nz = self.ir_icmp(forge_ir::IntCC::Ne, limb, zero);
            // Guard against passing 0 into `clz`, which is undefined on targets without lzcnt.
            let safe = self.ir_select(nz, limb, one);
            let lz = self.ir_unary(UnaryOp::Clz, IrType::I64, safe);
            let offset = self.ir_iconst(IrType::I64, ((3 - idx) * 64) as i64);
            let count = self.ir_binary(BinaryOp::Iadd, lz, offset);
            acc = self.ir_select(nz, count, acc);
        }

        let known_const = self.known_u256(value).map(|x| U256::from(x.leading_zeros()));
        self.push_value(ValueRepr::I256 { limbs: [acc, zero, zero, zero], known_const })
    }

    pub(crate) fn i256_udiv(&mut self, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        if let Some(d) = self.known_u256(rhs) {
            if d.is_zero() {
                return self.alloc_i256_const(U256::ZERO);
            }
            if d == U256::ONE {
                return lhs;
            }
            if d.is_power_of_two() {
                let shift = d.trailing_zeros() as u32;
                let a = self.i256_limbs(lhs);
                let limbs = self.i256_shr_const(a, shift, false);
                let known_const = self.known_u256(lhs).map(|x| x / d);
                return self.push_value(ValueRepr::I256 { limbs, known_const });
            }
        }
        let func = self.get_or_build_i256_div_helper(DivKind::UDiv);
        self.call(func, &[lhs, rhs]).expect("i256 udiv helper returns I256")
    }

    pub(crate) fn i256_urem(&mut self, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        if let Some(m) = self.known_u256(rhs) {
            if m <= U256::ONE {
                return self.alloc_i256_const(U256::ZERO);
            }
            if m.is_power_of_two() {
                let mask = self.alloc_i256_const(m - U256::ONE);
                return self.i256_bitwise(BinaryOp::Band, lhs, mask);
            }
        }
        let func = self.get_or_build_i256_div_helper(DivKind::URem);
        self.call(func, &[lhs, rhs]).expect("i256 urem helper returns I256")
    }

    pub(crate) fn i256_sdiv(&mut self, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        if let Some(d) = self.known_u256(rhs) {
            if d.is_zero() {
                return self.alloc_i256_const(U256::ZERO);
            }
            if d == U256::ONE {
                return lhs;
            }
            if d == U256::MAX {
                let zero = self.alloc_i256_const(U256::ZERO);
                return self.i256_sub(zero, lhs);
            }
            let neg_d = d.wrapping_neg();
            if d.is_power_of_two() || neg_d.is_power_of_two() {
                let is_neg = d.bit(255);
                let abs_d = if is_neg { neg_d } else { d };
                let k = abs_d.trailing_zeros() as u32;
                let a = self.i256_limbs(lhs);
                let c63 = self.ir_iconst(IrType::I64, 63);
                let sign = self.ir_binary(BinaryOp::Sshr, a[3], c63);
                let sign_256 =
                    self.push_value(ValueRepr::I256 { limbs: [sign; 4], known_const: None });
                let bias_shift = self.alloc_i256_const(U256::from(256 - k));
                let bias = self.i256_shr(sign_256, bias_shift, false);
                let adjusted = self.i256_add(lhs, bias);
                let adj_limbs = self.i256_limbs(adjusted);
                let quot_limbs = self.i256_shr_const(adj_limbs, k, true);
                let quot =
                    self.push_value(ValueRepr::I256 { limbs: quot_limbs, known_const: None });
                return if is_neg {
                    let zero = self.alloc_i256_const(U256::ZERO);
                    self.i256_sub(zero, quot)
                } else {
                    quot
                };
            }
        }
        let func = self.get_or_build_i256_div_helper(DivKind::SDiv);
        self.call(func, &[lhs, rhs]).expect("i256 sdiv helper returns I256")
    }

    pub(crate) fn i256_srem(&mut self, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        if let Some(m) = self.known_u256(rhs) {
            if m <= U256::ONE || m == U256::MAX {
                return self.alloc_i256_const(U256::ZERO);
            }
            let neg_m = m.wrapping_neg();
            if m.is_power_of_two() || neg_m.is_power_of_two() {
                let abs_m = if m.is_power_of_two() { m } else { neg_m };
                let k = abs_m.trailing_zeros() as u32;
                let abs_m_val = self.alloc_i256_const(abs_m);
                let quot = self.i256_sdiv(lhs, abs_m_val);
                let quot_limbs = self.i256_limbs(quot);
                let mul_limbs = self.i256_shl_const(quot_limbs, k);
                let mul_val =
                    self.push_value(ValueRepr::I256 { limbs: mul_limbs, known_const: None });
                return self.i256_sub(lhs, mul_val);
            }
        }
        let func = self.get_or_build_i256_div_helper(DivKind::SRem);
        self.call(func, &[lhs, rhs]).expect("i256 srem helper returns I256")
    }

    fn get_or_build_i256_div_helper(&mut self, kind: DivKind) -> ForgeFunc {
        let name = match kind {
            DivKind::UDiv => "__evm2_forge_udiv256",
            DivKind::URem => "__evm2_forge_urem256",
            DivKind::SDiv => "__evm2_forge_sdiv256",
            DivKind::SRem => "__evm2_forge_srem256",
        };
        let i256 = ForgeType::I256;
        self.get_or_build_function(name, &[i256, i256], Some(i256), Linkage::Private, |bcx| {
            let a = bcx.fn_param(0);
            let b = bcx.fn_param(1);
            let res = match kind {
                DivKind::UDiv | DivKind::URem => {
                    bcx.build_i256_udivrem_body(a, b, kind == DivKind::URem)
                }
                DivKind::SDiv => {
                    let udiv = bcx.get_or_build_i256_div_helper(DivKind::UDiv);
                    bcx.build_i256_signed_div_body(a, b, udiv)
                }
                DivKind::SRem => {
                    let urem = bcx.get_or_build_i256_div_helper(DivKind::URem);
                    bcx.build_i256_signed_rem_body(a, b, urem)
                }
            };
            bcx.ret(&[res]);
        })
    }

    fn build_i256_udivrem_body(
        &mut self,
        a: ForgeValue,
        b: ForgeValue,
        is_rem: bool,
    ) -> ForgeValue {
        let entry = self.current_block().unwrap();
        let zero = self.alloc_i256_const(U256::ZERO);
        let one = self.alloc_i256_const(U256::ONE);
        let is_div_zero = self.icmp(IntCC::Equal, b, zero);

        let zero_block = self.create_block("udiv.zero");
        let loop_pre = self.create_block("udiv.pre");
        let loop_head = self.create_block("udiv.loop");
        let loop_exit = self.create_block("udiv.exit");
        self.brif(is_div_zero, zero_block, loop_pre);

        self.switch_to_block(zero_block);
        self.ret(&[zero]);

        self.switch_to_block(loop_pre);
        let i32_ty = self.type_int(32);
        let init_i = self.iconst(i32_ty, 0);
        self.br(loop_head);

        self.switch_to_block(loop_head);
        let iter_var = self.append_ir_block_param_scalar(loop_head, i32_ty);
        let cur_a_param = self.append_ir_block_param_i256(loop_head);
        let q_param = self.append_ir_block_param_i256(loop_head);
        let r_param = self.append_ir_block_param_i256(loop_head);
        let _ = entry;
        self.patch_edge_args(loop_pre, loop_head, &[init_i, a, zero, zero]);

        let cur_a_limbs = self.i256_limbs(cur_a_param);
        let c63 = self.ir_iconst(IrType::I64, 63);
        let top_bit = self.ir_binary(BinaryOp::Ushr, cur_a_limbs[3], c63);
        let next_a_limbs = self.i256_shl_const(cur_a_limbs, 1);
        let next_a = self.push_value(ValueRepr::I256 { limbs: next_a_limbs, known_const: None });

        let r_limbs = self.i256_limbs(r_param);
        let r_shifted = self.i256_shl_const(r_limbs, 1);
        let r_lo = self.ir_binary(BinaryOp::Bor, r_shifted[0], top_bit);
        let r_cand = self.push_value(ValueRepr::I256 {
            limbs: [r_lo, r_shifted[1], r_shifted[2], r_shifted[3]],
            known_const: None,
        });

        let ge = self.icmp(IntCC::UnsignedGreaterThanOrEqual, r_cand, b);
        let r_sub = self.isub(r_cand, b);
        let next_r = self.select(ge, r_sub, r_cand);

        let q_limbs = self.i256_limbs(q_param);
        let q_shifted = self.i256_shl_const(q_limbs, 1);
        let q_shifted_val =
            self.push_value(ValueRepr::I256 { limbs: q_shifted, known_const: None });
        let q_set = self.bitor(q_shifted_val, one);
        let next_q = self.select(ge, q_set, q_shifted_val);

        let next_i = self.iadd_imm(iter_var, 1);
        let done = self.icmp_imm(IntCC::Equal, next_i, 256);
        self.brif(done, loop_exit, loop_head);
        self.patch_edge_args(loop_head, loop_head, &[next_i, next_a, next_q, next_r]);

        self.switch_to_block(loop_exit);
        if is_rem { next_r } else { next_q }
    }

    fn i256_abs_with_sign(&mut self, v: ForgeValue, zero: ForgeValue) -> (ForgeValue, ForgeValue) {
        let is_neg = self.icmp_imm(IntCC::SignedLessThan, v, 0);
        let neg_v = self.isub(zero, v);
        (self.select(is_neg, neg_v, v), is_neg)
    }

    fn build_i256_signed_div_body(
        &mut self,
        a: ForgeValue,
        b: ForgeValue,
        udiv: ForgeFunc,
    ) -> ForgeValue {
        let zero = self.alloc_i256_const(U256::ZERO);
        let (abs_a, a_neg) = self.i256_abs_with_sign(a, zero);
        let (abs_b, b_neg) = self.i256_abs_with_sign(b, zero);
        let q = self.call(udiv, &[abs_a, abs_b]).unwrap();
        let neg_q = self.isub(zero, q);
        let res_neg = self.bitxor(a_neg, b_neg);
        self.select(res_neg, neg_q, q)
    }

    fn build_i256_signed_rem_body(
        &mut self,
        a: ForgeValue,
        b: ForgeValue,
        urem: ForgeFunc,
    ) -> ForgeValue {
        let zero = self.alloc_i256_const(U256::ZERO);
        let (abs_a, a_neg) = self.i256_abs_with_sign(a, zero);
        let (abs_b, _) = self.i256_abs_with_sign(b, zero);
        let r = self.call(urem, &[abs_a, abs_b]).unwrap();
        let neg_r = self.isub(zero, r);
        self.select(a_neg, neg_r, r)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DivKind {
    UDiv,
    URem,
    SDiv,
    SRem,
}

#[inline]
const fn small_u64(v: U256) -> Option<u64> {
    let l = v.as_limbs();
    if l[1] == 0 && l[2] == 0 && l[3] == 0 { Some(l[0]) } else { None }
}
