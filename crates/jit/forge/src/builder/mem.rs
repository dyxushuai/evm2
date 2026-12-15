//! Memory loads/stores, GEP address math, and integer width conversions for [`EvmForgeBuilder`].

use super::EvmForgeBuilder;
use crate::types::{ForgeInst, ForgeType, ForgeValue, ValueRepr};
use forge_ir::{BinaryOp, MemFlags, Type as IrType, Value as IrValue};

impl EvmForgeBuilder<'_> {
    pub(super) fn sign_fill_i64(&mut self, val: IrValue, signed: bool) -> IrValue {
        if signed {
            let c63 = self.ir_iconst(IrType::I64, 63);
            self.ir_binary(BinaryOp::Sshr, val, c63)
        } else {
            self.ir_iconst(IrType::I64, 0)
        }
    }

    pub(super) fn split_i128_limbs(&mut self, val: IrValue, signed: bool) -> (IrValue, IrValue) {
        let w0 = self.ir_trunc(IrType::I64, val);
        let c64 = self.ir_iconst(IrType::I128, 64);
        let hi = self.ir_binary(if signed { BinaryOp::Sshr } else { BinaryOp::Ushr }, val, c64);
        let w1 = self.ir_trunc(IrType::I64, hi);
        (w0, w1)
    }

    pub(super) fn combine_i128_limbs(&mut self, lo: IrValue, hi: IrValue) -> IrValue {
        let lo128 = self.ir_uext(IrType::I128, lo);
        let hi128 = self.ir_uext(IrType::I128, hi);
        let c64 = self.ir_iconst(IrType::I128, 64);
        let hi_shifted = self.ir_binary(BinaryOp::Ishl, hi128, c64);
        self.ir_binary(BinaryOp::Bor, lo128, hi_shifted)
    }

    pub(super) fn cast_to_i64(&mut self, val: ForgeValue, signed: bool) -> IrValue {
        match *self.repr(val) {
            ValueRepr::Scalar { val: ir_v, ty } => match ty {
                ForgeType::I64 | ForgeType::Ptr => ir_v,
                ForgeType::I128 => self.ir_trunc(IrType::I64, ir_v),
                ForgeType::I1 => self.ir_uext(IrType::I64, ir_v),
                ForgeType::I8 | ForgeType::I16 | ForgeType::I32 => {
                    if signed {
                        self.ir_sext(IrType::I64, ir_v)
                    } else {
                        self.ir_uext(IrType::I64, ir_v)
                    }
                }
                ForgeType::Void | ForgeType::I160 | ForgeType::I256 | ForgeType::Array { .. } => {
                    unreachable!()
                }
            },
            ValueRepr::I160 { limbs } => limbs[0],
            ValueRepr::I256 { limbs, .. } => limbs[0],
        }
    }

    pub(super) fn load_with_flags(
        &mut self,
        ty: ForgeType,
        addr: IrValue,
        base_flags: MemFlags,
        align_override: Option<usize>,
    ) -> ForgeValue {
        match ty {
            ForgeType::I256 => {
                let limbs = std::array::from_fn(|i| {
                    let off = i * 8;
                    let flags = limb_mem_flags(base_flags, align_override, off, 8);
                    self.ir_load(IrType::I64, flags, addr, off as i32)
                });
                self.push_value(ValueRepr::I256 { limbs, known_const: None })
            }
            ForgeType::I160 => {
                let l0 = self.ir_load(
                    IrType::I64,
                    limb_mem_flags(base_flags, align_override, 0, 8),
                    addr,
                    0,
                );
                let l1 = self.ir_load(
                    IrType::I64,
                    limb_mem_flags(base_flags, align_override, 8, 8),
                    addr,
                    8,
                );
                let l2 = self.ir_load(
                    IrType::I32,
                    limb_mem_flags(base_flags, align_override, 16, 4),
                    addr,
                    16,
                );
                self.push_value(ValueRepr::I160 { limbs: [l0, l1, l2] })
            }
            ForgeType::I1 => {
                let loaded = self.ir_load(
                    IrType::I8,
                    limb_mem_flags(base_flags, align_override, 0, 1),
                    addr,
                    0,
                );
                let one = self.ir_iconst(IrType::I8, 1);
                let val = self.ir_binary(BinaryOp::Band, loaded, one);
                self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
            }
            scalar => {
                let ir_ty = scalar.to_ir_scalar();
                let flags = limb_mem_flags(base_flags, align_override, 0, ir_ty.bytes() as usize);
                let val = self.ir_load(ir_ty, flags, addr, 0);
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    pub(super) fn store_with_flags(
        &mut self,
        value: ForgeValue,
        addr: IrValue,
        base_flags: MemFlags,
        align_override: Option<usize>,
    ) -> ForgeInst {
        let Some(block) = self.state.cur_block else { return ForgeInst::EMPTY };
        match *self.repr(value) {
            ValueRepr::I256 { limbs, .. } => {
                let mut insts = [None; 4];
                for (i, &limb) in limbs.iter().enumerate() {
                    let off = i * 8;
                    let flags = limb_mem_flags(base_flags, align_override, off, 8);
                    insts[i] = self.ir_store(flags, limb, addr, off as i32);
                }
                ForgeInst { block, insts }
            }
            ValueRepr::I160 { limbs } => {
                let mut insts = [None; 4];
                insts[0] = self.ir_store(
                    limb_mem_flags(base_flags, align_override, 0, 8),
                    limbs[0],
                    addr,
                    0,
                );
                insts[1] = self.ir_store(
                    limb_mem_flags(base_flags, align_override, 8, 8),
                    limbs[1],
                    addr,
                    8,
                );
                insts[2] = self.ir_store(
                    limb_mem_flags(base_flags, align_override, 16, 4),
                    limbs[2],
                    addr,
                    16,
                );
                ForgeInst { block, insts }
            }
            ValueRepr::Scalar { val, ty } => {
                let flags = limb_mem_flags(base_flags, align_override, 0, ty.size_bytes() as usize);
                match self.ir_store(flags, val, addr, 0) {
                    Some(inst) => ForgeInst::single(block, inst),
                    None => ForgeInst::EMPTY,
                }
            }
        }
    }

    pub(super) fn lower_gep(
        &mut self,
        ty: ForgeType,
        ptr: ForgeValue,
        indexes: &[ForgeValue],
    ) -> ForgeValue {
        let mut addr = self.repr(ptr).as_scalar();
        if let Some(&idx0) = indexes.first() {
            let idx0_i64 = self.cast_to_i64(idx0, true);
            let stride = i64::from(ty.size_bytes());
            let byte_off = if stride == 1 {
                idx0_i64
            } else {
                let s = self.ir_iconst(IrType::PTR, stride);
                self.ir_binary(BinaryOp::Imul, idx0_i64, s)
            };
            addr = self.ir_binary(BinaryOp::Iadd, addr, byte_off);
        }
        if let Some(&idx1) = indexes.get(1) {
            let elem_stride = match ty {
                ForgeType::Array { elem_bits, .. } => i64::from(elem_bits.div_ceil(8)),
                other => panic!("multi-index GEP on non-array type {other:?}"),
            };
            let idx1_i64 = self.cast_to_i64(idx1, true);
            let byte_off = if elem_stride == 1 {
                idx1_i64
            } else {
                let s = self.ir_iconst(IrType::PTR, elem_stride);
                self.ir_binary(BinaryOp::Imul, idx1_i64, s)
            };
            addr = self.ir_binary(BinaryOp::Iadd, addr, byte_off);
        }
        assert!(indexes.len() <= 2, "GEP with >2 indexes is unsupported");
        self.push_value(ValueRepr::Scalar { val: addr, ty: ForgeType::Ptr })
    }

    pub(super) fn lower_ireduce(&mut self, to: ForgeType, value: ForgeValue) -> ForgeValue {
        let from_ty = self.repr(value).ty();
        if from_ty == to {
            return value;
        }
        match to {
            ForgeType::I160 => {
                let [w0, w1, w2, _] = self.i256_limbs(value);
                let w2_32 = self.ir_trunc(IrType::I32, w2);
                self.push_value(ValueRepr::I160 { limbs: [w0, w1, w2_32] })
            }
            ForgeType::I1 => {
                let low_i8 = match *self.repr(value) {
                    ValueRepr::Scalar { val, ty } => {
                        if ty == ForgeType::I8 {
                            val
                        } else {
                            self.ir_trunc(IrType::I8, val)
                        }
                    }
                    ValueRepr::I160 { limbs } => self.ir_trunc(IrType::I8, limbs[0]),
                    ValueRepr::I256 { limbs, .. } => self.ir_trunc(IrType::I8, limbs[0]),
                };
                let one = self.ir_iconst(IrType::I8, 1);
                let masked = self.ir_binary(BinaryOp::Band, low_i8, one);
                self.push_value(ValueRepr::Scalar { val: masked, ty: ForgeType::I1 })
            }
            scalar => {
                let to_ir = scalar.to_ir_scalar();
                let val = match *self.repr(value) {
                    ValueRepr::Scalar { val, .. } => self.ir_trunc(to_ir, val),
                    ValueRepr::I160 { limbs: [w0, w1, _] }
                    | ValueRepr::I256 { limbs: [w0, w1, _, _], .. } => {
                        if to_ir == IrType::I128 {
                            self.combine_i128_limbs(w0, w1)
                        } else {
                            self.ir_trunc(to_ir, w0)
                        }
                    }
                };
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    pub(super) fn extend_int(
        &mut self,
        to: ForgeType,
        value: ForgeValue,
        signed: bool,
    ) -> ForgeValue {
        let from_ty = self.repr(value).ty();
        if from_ty == to {
            return value;
        }
        let extend_ir =
            |this: &mut Self, ir_to: IrType, ir_v: IrValue, from_is_i1: bool| -> IrValue {
                if from_is_i1 && signed {
                    let zero = this.ir_iconst(ir_to, 0);
                    let ext = this.ir_uext(ir_to, ir_v);
                    this.ir_binary(BinaryOp::Isub, zero, ext)
                } else if signed {
                    this.ir_sext(ir_to, ir_v)
                } else {
                    this.ir_uext(ir_to, ir_v)
                }
            };

        match to {
            ForgeType::I256 => match *self.repr(value) {
                ValueRepr::I160 { limbs } => {
                    let w2 = extend_ir(self, IrType::I64, limbs[2], false);
                    let w3 = self.sign_fill_i64(w2, signed);
                    self.push_value(ValueRepr::I256 {
                        limbs: [limbs[0], limbs[1], w2, w3],
                        known_const: None,
                    })
                }
                ValueRepr::Scalar { val, ty: ForgeType::I128 } => {
                    let (w0, w1) = self.split_i128_limbs(val, signed);
                    let fill = self.sign_fill_i64(w1, signed);
                    self.push_value(ValueRepr::I256 {
                        limbs: [w0, w1, fill, fill],
                        known_const: None,
                    })
                }
                ValueRepr::Scalar { val, ty } => {
                    let w0 = extend_ir(self, IrType::I64, val, ty == ForgeType::I1);
                    let fill = self.sign_fill_i64(w0, signed);
                    self.push_value(ValueRepr::I256 {
                        limbs: [w0, fill, fill, fill],
                        known_const: None,
                    })
                }
                ValueRepr::I256 { .. } => value,
            },
            ForgeType::I160 => match *self.repr(value) {
                ValueRepr::Scalar { val, ty: ForgeType::I128 } => {
                    let (w0, w1) = self.split_i128_limbs(val, signed);
                    let fill64 = self.sign_fill_i64(w1, signed);
                    let w2 = self.ir_trunc(IrType::I32, fill64);
                    self.push_value(ValueRepr::I160 { limbs: [w0, w1, w2] })
                }
                ValueRepr::Scalar { val, ty } => {
                    let w0 = extend_ir(self, IrType::I64, val, ty == ForgeType::I1);
                    let fill64 = self.sign_fill_i64(w0, signed);
                    let fill32 = self.ir_trunc(IrType::I32, fill64);
                    self.push_value(ValueRepr::I160 { limbs: [w0, fill64, fill32] })
                }
                ValueRepr::I160 { .. } => value,
                ValueRepr::I256 { .. } => unreachable!("cannot extend I256 to I160"),
            },
            scalar => {
                let ir_to = scalar.to_ir_scalar();
                let val = match *self.repr(value) {
                    ValueRepr::Scalar { val, ty } => {
                        extend_ir(self, ir_to, val, ty == ForgeType::I1)
                    }
                    ValueRepr::I160 { .. } | ValueRepr::I256 { .. } => {
                        unreachable!("cannot extend wide int to {scalar:?}")
                    }
                };
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }
}

fn limb_mem_flags(
    base_flags: MemFlags,
    align_override: Option<usize>,
    offset: usize,
    bytes: usize,
) -> MemFlags {
    match align_override {
        Some(align) => {
            if align >= bytes && offset.is_multiple_of(bytes) {
                base_flags.with(MemFlags::ALIGNED)
            } else {
                base_flags.without(MemFlags::ALIGNED)
            }
        }
        None => base_flags,
    }
}
