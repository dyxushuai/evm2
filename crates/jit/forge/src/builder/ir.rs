//! Low-level Forge IR emission helpers and ABI/type conversion utilities.

use super::EvmForgeBuilder;
use crate::types::{ForgeBlock, ForgeType, ForgeValue, ValueRepr};
use alloy_primitives::U256;
use evm2_jit_backend::{Builder, CallConv, IntCC, Linkage};
use forge_ir::{
    BinaryOp, Function, Inst, InstData, MemFlags, OverflowOp, Signature, TrapCode, Type as IrType,
    UnaryOp, Value as IrValue, ValueList,
};

impl EvmForgeBuilder<'_> {
    pub(super) fn emit_inst(&mut self, data: InstData, result_tys: &[IrType]) -> Option<Inst> {
        let b = self.state.cur_block?;
        if self.state.func.terminator(b).is_some() {
            return None;
        }
        let inst = self.state.func.make_inst(data, result_tys);
        self.state.func.append_inst(b, inst);
        Some(inst)
    }

    pub(super) fn emit_inst1(&mut self, data: InstData, ty: IrType) -> IrValue {
        if let Some(inst) = self.emit_inst(data, &[ty]) {
            self.state.func.first_result(inst)
        } else {
            // Detached fallback value when emitting into an already-terminated block.
            let inst = self.state.func.make_inst(InstData::Iconst { ty, imm: 0 }, &[ty]);
            self.state.func.first_result(inst)
        }
    }

    pub(crate) fn ir_iconst(&mut self, ty: IrType, imm: i64) -> IrValue {
        // Wide values often have several zero limbs. Reuse their definition within this block.
        if ty == IrType::I64 && imm == 0 {
            if let Some(zero) = self.state.block_zero {
                return zero;
            }
            let zero = self.emit_inst1(InstData::Iconst { ty, imm }, ty);
            self.state.block_zero = Some(zero);
            return zero;
        }
        self.emit_inst1(InstData::Iconst { ty, imm }, ty)
    }

    pub(crate) fn ir_const_i64(&self, v: IrValue) -> Option<i64> {
        match self.state.func.value_def(v) {
            forge_ir::ValueDef::Result(inst, _) => match *self.state.func.inst(inst) {
                InstData::Iconst { ty: IrType::I64, imm } => Some(imm),
                _ => None,
            },
            _ => None,
        }
    }

    pub(crate) fn is_ir_zero_i64(&self, v: IrValue) -> bool {
        self.ir_const_i64(v) == Some(0)
    }

    pub(crate) fn ir_unary(&mut self, op: UnaryOp, ty: IrType, arg: IrValue) -> IrValue {
        self.emit_inst1(InstData::Unary { op, ty, arg }, ty)
    }

    pub(crate) fn ir_binary(&mut self, op: BinaryOp, lhs: IrValue, rhs: IrValue) -> IrValue {
        let ty = self.state.func.value_type(lhs);
        self.emit_inst1(InstData::Binary { op, args: [lhs, rhs] }, ty)
    }

    pub(crate) fn ir_icmp(&mut self, cc: forge_ir::IntCC, lhs: IrValue, rhs: IrValue) -> IrValue {
        self.emit_inst1(InstData::Icmp { cc, args: [lhs, rhs] }, IrType::I8)
    }

    pub(crate) fn ir_select(&mut self, cond: IrValue, t: IrValue, e: IrValue) -> IrValue {
        let ty = self.state.func.value_type(t);
        self.emit_inst1(InstData::Select { cond, args: [t, e] }, ty)
    }

    pub(crate) fn ir_invert_bool(&mut self, v: IrValue) -> IrValue {
        let one = self.ir_iconst(IrType::I8, 1);
        self.ir_binary(BinaryOp::Bxor, v, one)
    }

    pub(crate) fn ir_uext(&mut self, to: IrType, v: IrValue) -> IrValue {
        let from = self.state.func.value_type(v);
        if from == to { v } else { self.ir_unary(UnaryOp::Uext, to, v) }
    }

    pub(crate) fn ir_sext(&mut self, to: IrType, v: IrValue) -> IrValue {
        let from = self.state.func.value_type(v);
        if from == to { v } else { self.ir_unary(UnaryOp::Sext, to, v) }
    }

    pub(crate) fn ir_trunc(&mut self, to: IrType, v: IrValue) -> IrValue {
        let from = self.state.func.value_type(v);
        if from == to { v } else { self.ir_unary(UnaryOp::Trunc, to, v) }
    }

    pub(crate) fn ir_overflow(
        &mut self,
        op: OverflowOp,
        lhs: IrValue,
        rhs: IrValue,
    ) -> (IrValue, IrValue) {
        let ty = self.state.func.value_type(lhs);
        if let Some(inst) =
            self.emit_inst(InstData::Overflow { op, args: [lhs, rhs] }, &[ty, IrType::I8])
        {
            (self.state.func.result(inst, 0), self.state.func.result(inst, 1))
        } else {
            (self.ir_iconst(ty, 0), self.ir_iconst(IrType::I8, 0))
        }
    }

    pub(super) fn scalar_binary(
        &mut self,
        op: BinaryOp,
        lhs: ForgeValue,
        rhs: ForgeValue,
    ) -> ForgeValue {
        let ty = self.repr(lhs).ty();
        let a = self.repr(lhs).as_scalar();
        let b = self.repr(rhs).as_scalar();
        let val = self.ir_binary(op, a, b);
        self.push_value(ValueRepr::Scalar { val, ty })
    }

    pub(super) fn ir_load(
        &mut self,
        ty: IrType,
        flags: MemFlags,
        addr: IrValue,
        offset: i32,
    ) -> IrValue {
        self.emit_inst1(InstData::Load { ty, flags, addr, offset }, ty)
    }

    pub(super) fn ir_store(
        &mut self,
        flags: MemFlags,
        value: IrValue,
        addr: IrValue,
        offset: i32,
    ) -> Option<Inst> {
        self.emit_inst(InstData::Store { flags, value, addr, offset }, &[])
    }

    pub(crate) fn append_ir_block_param_scalar(
        &mut self,
        block: ForgeBlock,
        ty: ForgeType,
    ) -> ForgeValue {
        let p = self.state.func.append_block_param(block.0, ty.to_ir_scalar());
        self.push_value(ValueRepr::Scalar { val: p, ty })
    }

    pub(crate) fn append_ir_block_param_i256(&mut self, block: ForgeBlock) -> ForgeValue {
        let limbs =
            std::array::from_fn(|_| self.state.func.append_block_param(block.0, IrType::I64));
        self.push_value(ValueRepr::I256 { limbs, known_const: None })
    }

    pub(crate) fn patch_edge_args(
        &mut self,
        from: ForgeBlock,
        to: ForgeBlock,
        vals: &[ForgeValue],
    ) {
        let mut ir_vals = Vec::new();
        for &v in vals {
            self.repr(v).push_ir_values(&mut ir_vals);
        }
        let Some(term) = self.state.func.terminator(from.0) else { return };
        let mut existing = Vec::new();
        self.state.func.for_each_dest(term, |bc| {
            existing.push((bc.block == to.0, self.state.func.list(bc.args).to_vec()));
        });
        let built: Vec<Option<ValueList>> = existing
            .into_iter()
            .map(|(matches, mut args)| {
                matches.then(|| {
                    args.extend_from_slice(&ir_vals);
                    self.state.func.make_list(&args)
                })
            })
            .collect();
        let mut idx = 0usize;
        self.state.func.for_each_dest_mut(term, |bc| {
            if let Some(list) = built[idx] {
                bc.args = list;
            }
            idx += 1;
        });
    }

    pub(super) fn zero_value(&mut self, ty: ForgeType) -> ForgeValue {
        match ty {
            ForgeType::I160 => self.alloc_i160_from_i64(0),
            ForgeType::I256 => self.alloc_i256_const(U256::ZERO),
            ForgeType::I1 => self.bool_const(false),
            scalar => self.iconst(scalar, 0),
        }
    }
}

pub(crate) fn compute_param_ir_ranges(params: &[ForgeType]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(params.len());
    let mut ir_idx = 0usize;
    for &p in params {
        let len = match p {
            ForgeType::Void => 0,
            ForgeType::I160 => 3,
            ForgeType::I256 => 4,
            ForgeType::Array { .. } => panic!("array types cannot be passed by value"),
            _ => 1,
        };
        ranges.push((ir_idx, len));
        ir_idx += len;
    }
    ranges
}

pub(crate) fn forge_signature(
    ret: Option<ForgeType>,
    params: &[ForgeType],
    call_conv: CallConv,
    variadic_from: Option<u16>,
) -> Signature {
    let mut ir_params = Vec::new();
    for &p in params {
        p.push_ir_types(&mut ir_params);
    }
    let mut ir_returns = Vec::new();
    if let Some(r) = ret {
        r.push_ir_types(&mut ir_returns);
    }
    let mut sig = Signature::new(&ir_params, &ir_returns);
    sig.call_conv = match call_conv {
        CallConv::Default => forge_ir::CallConv::Default,
        CallConv::Cold => forge_ir::CallConv::Cold,
    };
    sig.variadic_from = variadic_from;
    sig
}

pub(crate) const fn convert_linkage(linkage: Linkage) -> forge_ir::Linkage {
    match linkage {
        Linkage::Import => forge_ir::Linkage::Import,
        Linkage::Public => forge_ir::Linkage::Export,
        Linkage::Private => forge_ir::Linkage::Local,
    }
}

pub(super) const fn convert_intcc(cc: IntCC) -> forge_ir::IntCC {
    match cc {
        IntCC::Equal => forge_ir::IntCC::Eq,
        IntCC::NotEqual => forge_ir::IntCC::Ne,
        IntCC::SignedLessThan => forge_ir::IntCC::Slt,
        IntCC::SignedGreaterThanOrEqual => forge_ir::IntCC::Sge,
        IntCC::SignedGreaterThan => forge_ir::IntCC::Sgt,
        IntCC::SignedLessThanOrEqual => forge_ir::IntCC::Sle,
        IntCC::UnsignedLessThan => forge_ir::IntCC::Ult,
        IntCC::UnsignedGreaterThanOrEqual => forge_ir::IntCC::Uge,
        IntCC::UnsignedGreaterThan => forge_ir::IntCC::Ugt,
        IntCC::UnsignedLessThanOrEqual => forge_ir::IntCC::Ule,
    }
}

pub(super) fn finalize_function(func: &mut Function) {
    let n = func.layout.len();
    for i in 0..n {
        let b = func.layout[i];
        if func.terminator(b).is_none() {
            let trap = func.make_inst(InstData::Trap { code: TrapCode(0) }, &[]);
            func.append_inst(b, trap);
        }
    }
    func.resolve_all_aliases();
}
