//! Forge IR builder implementing [`evm2_jit_backend::Builder`].

use crate::{
    EvmForgeBackend,
    types::{ForgeBlock, ForgeFunc, ForgeInst, ForgeStackSlot, ForgeType, ForgeValue, ValueRepr},
};
use alloy_primitives::U256;
use evm2_jit_backend::{
    Attribute, BackendTypes, Builder, CallConv, FunctionAttributeLocation, IntCC, Linkage,
    TailCallKind, TypeMethods,
};
use forge_ir::{
    BinaryOp, Block, DataKind, Function, InstData, MemFlags, MemOpKind, OverflowOp, Symbol,
    TrapCode, Type as IrType, UnaryOp,
};

mod control;
mod ir;
mod mem;

pub(crate) use ir::{compute_param_ir_ranges, convert_linkage, forge_signature};

#[derive(Debug)]
struct BuilderState {
    func_id: forge_ir::FuncId,
    func: Function,
    cur_block: Option<Block>,
    block_zero: Option<forge_ir::Value>,
    values: Vec<ValueRepr>,
    param_types: Vec<ForgeType>,
    param_ir_ranges: Vec<(usize, usize)>,
}

impl BuilderState {
    fn new(
        func_id: forge_ir::FuncId,
        name: &str,
        ret: Option<ForgeType>,
        params: &[ForgeType],
    ) -> Self {
        let sig = forge_signature(ret, params, CallConv::Default, None);
        let mut func = Function::new(name, sig);
        let entry = func.append_block();

        let param_ir_ranges = compute_param_ir_ranges(params);
        let mut values = Vec::with_capacity(params.len());

        for &pty in params {
            let repr = match pty {
                ForgeType::I160 => {
                    let l0 = func.append_block_param(entry, IrType::I64);
                    let l1 = func.append_block_param(entry, IrType::I64);
                    let l2 = func.append_block_param(entry, IrType::I32);
                    ValueRepr::I160 { limbs: [l0, l1, l2] }
                }
                ForgeType::I256 => {
                    let limbs =
                        std::array::from_fn(|_| func.append_block_param(entry, IrType::I64));
                    ValueRepr::I256 { limbs, known_const: None }
                }
                scalar => {
                    let p = func.append_block_param(entry, scalar.to_ir_scalar());
                    ValueRepr::Scalar { val: p, ty: scalar }
                }
            };
            values.push(repr);
        }

        Self {
            func_id,
            func,
            cur_block: Some(entry),
            block_zero: None,
            values,
            param_types: params.to_vec(),
            param_ir_ranges,
        }
    }
}

/// Forge IR function builder for [`EvmForgeBackend`].
#[derive(Debug)]
pub struct EvmForgeBuilder<'a> {
    pub(crate) backend: &'a mut EvmForgeBackend,
    state: BuilderState,
    finished: bool,
}

impl<'a> EvmForgeBuilder<'a> {
    pub(crate) fn new(
        backend: &'a mut EvmForgeBackend,
        func_id: forge_ir::FuncId,
        name: &str,
        ret: Option<ForgeType>,
        params: &[ForgeType],
    ) -> Self {
        Self { backend, state: BuilderState::new(func_id, name, ret, params), finished: false }
    }

    fn finish_in_place(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        ir::finalize_function(&mut self.state.func);
        let func = std::mem::take(&mut self.state.func);
        self.backend.module.define_func(self.state.func_id, func);
    }

    #[inline]
    pub(crate) fn push_value(&mut self, repr: ValueRepr) -> ForgeValue {
        let id = ForgeValue(self.state.values.len() as u32);
        self.state.values.push(repr);
        id
    }

    #[inline]
    pub(crate) fn repr(&self, value: ForgeValue) -> &ValueRepr {
        &self.state.values[value.0 as usize]
    }

    #[inline]
    pub(crate) fn known_u256(&self, value: ForgeValue) -> Option<U256> {
        match self.repr(value) {
            ValueRepr::I256 { known_const, .. } => *known_const,
            _ => None,
        }
    }

    fn binop(&mut self, op: BinaryOp, lhs: ForgeValue, rhs: ForgeValue) -> ForgeValue {
        let ty = self.repr(lhs).ty();
        debug_assert_eq!(ty, self.repr(rhs).ty());
        match ty {
            ForgeType::I256 => match op {
                BinaryOp::Iadd => self.i256_add(lhs, rhs),
                BinaryOp::Isub => self.i256_sub(lhs, rhs),
                BinaryOp::Imul => self.i256_mul(lhs, rhs),
                BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => self.i256_bitwise(op, lhs, rhs),
                _ => unreachable!("unexpected binary op on I256: {op:?}"),
            },
            ForgeType::I1 => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                let val = self.ir_binary(op, a, b);
                let one = self.ir_iconst(IrType::I8, 1);
                let masked = self.ir_binary(BinaryOp::Band, val, one);
                self.push_value(ValueRepr::Scalar { val: masked, ty: ForgeType::I1 })
            }
            _ => self.scalar_binary(op, lhs, rhs),
        }
    }
}

impl Drop for EvmForgeBuilder<'_> {
    fn drop(&mut self) {
        self.finish_in_place();
    }
}

impl BackendTypes for EvmForgeBuilder<'_> {
    type Type = ForgeType;
    type Value = ForgeValue;
    type StackSlot = ForgeStackSlot;
    type BasicBlock = ForgeBlock;
    type Function = ForgeFunc;
    type Inst = ForgeInst;
}

impl TypeMethods for EvmForgeBuilder<'_> {
    fn type_ptr(&self) -> Self::Type {
        self.backend.type_ptr()
    }

    fn type_ptr_sized_int(&self) -> Self::Type {
        self.backend.type_ptr_sized_int()
    }

    fn type_int(&self, bits: u32) -> Self::Type {
        self.backend.type_int(bits)
    }

    fn type_array(&self, ty: Self::Type, size: u32) -> Self::Type {
        self.backend.type_array(ty, size)
    }

    fn type_bit_width(&self, ty: Self::Type) -> u32 {
        self.backend.type_bit_width(ty)
    }
}

impl Builder for EvmForgeBuilder<'_> {
    fn create_block(&mut self, _name: &str) -> Self::BasicBlock {
        ForgeBlock(self.state.func.append_block())
    }

    fn create_block_after(&mut self, after: Self::BasicBlock, _name: &str) -> Self::BasicBlock {
        let b = self.state.func.create_block();
        if let Some(pos) = self.state.func.layout.iter().position(|&x| x == after.0) {
            self.state.func.layout.insert(pos + 1, b);
        } else {
            self.state.func.layout.push(b);
        }
        ForgeBlock(b)
    }

    fn switch_to_block(&mut self, block: Self::BasicBlock) {
        self.state.cur_block = Some(block.0);
        self.state.block_zero = None;
    }

    fn seal_block(&mut self, _block: Self::BasicBlock) {}

    fn seal_all_blocks(&mut self) {}

    fn current_block(&mut self) -> Option<Self::BasicBlock> {
        self.state.cur_block.map(ForgeBlock)
    }

    fn block_addr(&mut self, _block: Self::BasicBlock) -> Option<Self::Value> {
        None
    }

    fn add_comment_to_current_inst(&mut self, _comment: &str) {}

    fn fn_param(&mut self, index: usize) -> Self::Value {
        let ty = self.state.param_types[index];
        let (start, len) = self.state.param_ir_ranges[index];
        let entry = self.state.func.entry_block().expect("entry block missing");
        let params = self.state.func.block_params(entry);
        let repr = match ty {
            ForgeType::I160 => {
                debug_assert_eq!(len, 3);
                ValueRepr::I160 { limbs: [params[start], params[start + 1], params[start + 2]] }
            }
            ForgeType::I256 => {
                debug_assert_eq!(len, 4);
                ValueRepr::I256 {
                    limbs: [params[start], params[start + 1], params[start + 2], params[start + 3]],
                    known_const: None,
                }
            }
            scalar => {
                debug_assert_eq!(len, 1);
                ValueRepr::Scalar { val: params[start], ty: scalar }
            }
        };
        self.push_value(repr)
    }

    fn num_fn_params(&self) -> usize {
        self.state.param_types.len()
    }

    fn bool_const(&mut self, value: bool) -> Self::Value {
        let val = self.ir_iconst(IrType::I8, i64::from(value));
        self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
    }

    fn iconst(&mut self, ty: Self::Type, value: i64) -> Self::Value {
        match ty {
            ForgeType::I256 => {
                let u = if value < 0 {
                    U256::from_limbs([value as u64, u64::MAX, u64::MAX, u64::MAX])
                } else {
                    U256::from(value as u64)
                };
                self.alloc_i256_const(u)
            }
            ForgeType::I160 => self.alloc_i160_from_i64(value),
            ForgeType::I1 => self.bool_const((value & 1) != 0),
            scalar => {
                let val = self.ir_iconst(scalar.to_ir_scalar(), value);
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    fn uconst(&mut self, ty: Self::Type, value: u64) -> Self::Value {
        match ty {
            ForgeType::I256 => self.alloc_i256_const(U256::from(value)),
            ForgeType::I160 => {
                let w0 = self.ir_iconst(IrType::I64, value as i64);
                let w1 = self.ir_iconst(IrType::I64, 0);
                let w2 = self.ir_iconst(IrType::I32, 0);
                self.push_value(ValueRepr::I160 { limbs: [w0, w1, w2] })
            }
            ForgeType::I1 => self.bool_const((value & 1) != 0),
            scalar => {
                let val = self.ir_iconst(scalar.to_ir_scalar(), value as i64);
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    fn iconst_256(&mut self, value: impl TryInto<U256>) -> Self::Value {
        let value = value.try_into().ok().expect("invalid U256 value");
        self.alloc_i256_const(value)
    }

    fn str_const(&mut self, value: &str) -> Self::Value {
        let mut bytes = value.as_bytes().to_vec();
        bytes.push(0);
        let data_id = self.backend.module.decls.anon_data(DataKind::ReadOnly, 1, bytes, Vec::new());
        let val = self.emit_inst1(
            InstData::SymbolAddr { sym: Symbol::Data(data_id), offset: 0 },
            IrType::PTR,
        );
        self.push_value(ValueRepr::Scalar { val, ty: ForgeType::Ptr })
    }

    fn const_array(&mut self, ty: Self::Type, values: &[u64]) -> Self::Value {
        let elem_bytes = ty.size_bytes() as usize;
        let mut bytes = Vec::with_capacity(values.len() * elem_bytes);
        for &v in values {
            match elem_bytes {
                1 => bytes.push(v as u8),
                2 => bytes.extend_from_slice(&(v as u16).to_le_bytes()),
                4 => bytes.extend_from_slice(&(v as u32).to_le_bytes()),
                8 => bytes.extend_from_slice(&v.to_le_bytes()),
                other => panic!("unsupported const_array element byte width: {other}"),
            }
        }
        let align = ty.align_bytes();
        let data_id =
            self.backend.module.decls.anon_data(DataKind::ReadOnly, align, bytes, Vec::new());
        let val = self.emit_inst1(
            InstData::SymbolAddr { sym: Symbol::Data(data_id), offset: 0 },
            IrType::PTR,
        );
        self.push_value(ValueRepr::Scalar { val, ty: ForgeType::Ptr })
    }

    fn nullptr(&mut self) -> Self::Value {
        let val = self.ir_iconst(IrType::PTR, 0);
        self.push_value(ValueRepr::Scalar { val, ty: ForgeType::Ptr })
    }

    fn new_stack_slot_raw(&mut self, ty: Self::Type, _name: &str) -> Self::StackSlot {
        ForgeStackSlot(self.state.func.create_stack_slot(ty.size_bytes(), ty.align_bytes()))
    }

    fn stack_load(&mut self, ty: Self::Type, slot: Self::StackSlot, _name: &str) -> Self::Value {
        let addr = self.emit_inst1(InstData::StackAddr { slot: slot.0, offset: 0 }, IrType::PTR);
        let flags = MemFlags::STACK.with(MemFlags::NOTRAP).with(MemFlags::ALIGNED);
        self.load_with_flags(ty, addr, flags, None)
    }

    fn stack_store(&mut self, value: Self::Value, slot: Self::StackSlot) {
        let addr = self.emit_inst1(InstData::StackAddr { slot: slot.0, offset: 0 }, IrType::PTR);
        let flags = MemFlags::STACK.with(MemFlags::NOTRAP).with(MemFlags::ALIGNED);
        let _ = self.store_with_flags(value, addr, flags, None);
    }

    fn stack_addr(&mut self, _ty: Self::Type, slot: Self::StackSlot) -> Self::Value {
        let val = self.emit_inst1(InstData::StackAddr { slot: slot.0, offset: 0 }, IrType::PTR);
        self.push_value(ValueRepr::Scalar { val, ty: ForgeType::Ptr })
    }

    fn load(&mut self, ty: Self::Type, ptr: Self::Value, _name: &str) -> Self::Value {
        let addr = self.repr(ptr).as_scalar();
        self.load_with_flags(ty, addr, MemFlags::ALIGNED, None)
    }

    fn load_aligned(
        &mut self,
        ty: Self::Type,
        ptr: Self::Value,
        align: usize,
        _name: &str,
    ) -> Self::Value {
        let addr = self.repr(ptr).as_scalar();
        self.load_with_flags(ty, addr, MemFlags::default(), Some(align))
    }

    fn store(&mut self, value: Self::Value, ptr: Self::Value) -> Self::Inst {
        let addr = self.repr(ptr).as_scalar();
        self.store_with_flags(value, addr, MemFlags::ALIGNED, None)
    }

    fn store_aligned(&mut self, value: Self::Value, ptr: Self::Value, align: usize) {
        let addr = self.repr(ptr).as_scalar();
        let _ = self.store_with_flags(value, addr, MemFlags::default(), Some(align));
    }

    fn remove_inst(&mut self, inst: Self::Inst) {
        if !inst.block.is_valid() {
            return;
        }
        let block_insts = &mut self.state.func.blocks[inst.block.index()].insts;
        block_insts.retain(|&i| !inst.insts.contains(&Some(i)));
    }

    fn nop(&mut self) {}

    fn ret(&mut self, values: &[Self::Value]) {
        let mut ir_vals = Vec::with_capacity(values.len() * 4);
        for &v in values {
            self.repr(v).push_ir_values(&mut ir_vals);
        }
        let args = self.state.func.make_list(&ir_vals);
        let _ = self.emit_inst(InstData::Return { args }, &[]);
    }

    fn icmp(&mut self, cond: IntCC, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.lower_icmp(cond, lhs, rhs)
    }

    fn icmp_imm(&mut self, cond: IntCC, lhs: Self::Value, rhs: i64) -> Self::Value {
        let rhs_val = self.iconst(self.repr(lhs).ty(), rhs);
        self.icmp(cond, lhs, rhs_val)
    }

    fn is_null(&mut self, ptr: Self::Value) -> Self::Value {
        let p = self.repr(ptr).as_scalar();
        let zero = self.ir_iconst(IrType::PTR, 0);
        let val = self.ir_icmp(forge_ir::IntCC::Eq, p, zero);
        self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
    }

    fn is_not_null(&mut self, ptr: Self::Value) -> Self::Value {
        let p = self.repr(ptr).as_scalar();
        let zero = self.ir_iconst(IrType::PTR, 0);
        let val = self.ir_icmp(forge_ir::IntCC::Ne, p, zero);
        self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
    }

    fn br(&mut self, dest: Self::BasicBlock) {
        let dest = self.state.func.block_call(dest.0, &[]);
        let _ = self.emit_inst(InstData::Jump { dest }, &[]);
    }

    fn brif(
        &mut self,
        cond: Self::Value,
        then_block: Self::BasicBlock,
        else_block: Self::BasicBlock,
    ) {
        let cond = self.repr(cond).as_scalar();
        let then_dest = self.state.func.block_call(then_block.0, &[]);
        let else_dest = self.state.func.block_call(else_block.0, &[]);
        let _ = self.emit_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
    }

    fn brif_cold(
        &mut self,
        cond: Self::Value,
        then_block: Self::BasicBlock,
        else_block: Self::BasicBlock,
        then_is_cold: bool,
    ) {
        let cold_block = if then_is_cold { then_block } else { else_block };
        self.state.func.blocks[cold_block.0.index()].cold = true;
        self.brif(cond, then_block, else_block);
    }

    fn switch(
        &mut self,
        index: Self::Value,
        default: Self::BasicBlock,
        targets: &[(u64, Self::BasicBlock)],
        default_is_cold: bool,
    ) {
        self.lower_switch(index, default, targets, default_is_cold);
    }

    fn br_indirect(&mut self, _address: Self::Value, _destinations: &[Self::BasicBlock]) {
        panic!("br_indirect is not supported by Forge backend");
    }

    fn phi(&mut self, ty: Self::Type, incoming: &[(Self::Value, Self::BasicBlock)]) -> Self::Value {
        self.lower_phi(ty, incoming)
    }

    fn select(
        &mut self,
        cond: Self::Value,
        then_value: Self::Value,
        else_value: Self::Value,
    ) -> Self::Value {
        let cond_ir = self.repr(cond).as_scalar();
        match self.repr(then_value).ty() {
            ForgeType::I256 => self.i256_select(cond_ir, then_value, else_value),
            ForgeType::I160 => {
                let t = self.i160_limbs(then_value);
                let e = self.i160_limbs(else_value);
                let limbs = std::array::from_fn(|i| self.ir_select(cond_ir, t[i], e[i]));
                self.push_value(ValueRepr::I160 { limbs })
            }
            scalar => {
                let t = self.repr(then_value).as_scalar();
                let e = self.repr(else_value).as_scalar();
                let val = self.ir_select(cond_ir, t, e);
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    fn iadd(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.binop(BinaryOp::Iadd, lhs, rhs)
    }

    fn isub(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.binop(BinaryOp::Isub, lhs, rhs)
    }

    fn imul(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.binop(BinaryOp::Imul, lhs, rhs)
    }

    fn udiv(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        if self.repr(lhs).ty() == ForgeType::I256 {
            self.i256_udiv(lhs, rhs)
        } else {
            self.scalar_binary(BinaryOp::Udiv, lhs, rhs)
        }
    }

    fn sdiv(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        if self.repr(lhs).ty() == ForgeType::I256 {
            self.i256_sdiv(lhs, rhs)
        } else {
            self.scalar_binary(BinaryOp::Sdiv, lhs, rhs)
        }
    }

    fn urem(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        if self.repr(lhs).ty() == ForgeType::I256 {
            self.i256_urem(lhs, rhs)
        } else {
            self.scalar_binary(BinaryOp::Urem, lhs, rhs)
        }
    }

    fn srem(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        if self.repr(lhs).ty() == ForgeType::I256 {
            self.i256_srem(lhs, rhs)
        } else {
            self.scalar_binary(BinaryOp::Srem, lhs, rhs)
        }
    }

    fn iadd_imm(&mut self, lhs: Self::Value, rhs: i64) -> Self::Value {
        let rhs_val = self.iconst(self.repr(lhs).ty(), rhs);
        self.iadd(lhs, rhs_val)
    }

    fn isub_imm(&mut self, lhs: Self::Value, rhs: i64) -> Self::Value {
        let rhs_val = self.iconst(self.repr(lhs).ty(), rhs);
        self.isub(lhs, rhs_val)
    }

    fn imul_imm(&mut self, lhs: Self::Value, rhs: i64) -> Self::Value {
        let rhs_val = self.iconst(self.repr(lhs).ty(), rhs);
        self.imul(lhs, rhs_val)
    }

    fn uadd_overflow(&mut self, lhs: Self::Value, rhs: Self::Value) -> (Self::Value, Self::Value) {
        match self.repr(lhs).ty() {
            ForgeType::I256 => {
                let sum = self.i256_add(lhs, rhs);
                let ovf = self.icmp(IntCC::UnsignedLessThan, sum, lhs);
                (sum, ovf)
            }
            ForgeType::I1 => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                let sum = self.ir_binary(BinaryOp::Bxor, a, b);
                let ovf = self.ir_binary(BinaryOp::Band, a, b);
                (
                    self.push_value(ValueRepr::Scalar { val: sum, ty: ForgeType::I1 }),
                    self.push_value(ValueRepr::Scalar { val: ovf, ty: ForgeType::I1 }),
                )
            }
            scalar => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                let (sum, ovf) = self.ir_overflow(OverflowOp::Uadd, a, b);
                (
                    self.push_value(ValueRepr::Scalar { val: sum, ty: scalar }),
                    self.push_value(ValueRepr::Scalar { val: ovf, ty: ForgeType::I1 }),
                )
            }
        }
    }

    fn usub_overflow(&mut self, lhs: Self::Value, rhs: Self::Value) -> (Self::Value, Self::Value) {
        match self.repr(lhs).ty() {
            ForgeType::I256 => {
                let diff = self.i256_sub(lhs, rhs);
                let ovf = self.icmp(IntCC::UnsignedLessThan, lhs, rhs);
                (diff, ovf)
            }
            ForgeType::I1 => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                let diff = self.ir_binary(BinaryOp::Bxor, a, b);
                let not_a = self.ir_invert_bool(a);
                let ovf = self.ir_binary(BinaryOp::Band, not_a, b);
                (
                    self.push_value(ValueRepr::Scalar { val: diff, ty: ForgeType::I1 }),
                    self.push_value(ValueRepr::Scalar { val: ovf, ty: ForgeType::I1 }),
                )
            }
            scalar => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                let (diff, ovf) = self.ir_overflow(OverflowOp::Usub, a, b);
                (
                    self.push_value(ValueRepr::Scalar { val: diff, ty: scalar }),
                    self.push_value(ValueRepr::Scalar { val: ovf, ty: ForgeType::I1 }),
                )
            }
        }
    }

    fn uadd_sat(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        let ty = self.repr(lhs).ty();
        let (sum, ovf) = self.uadd_overflow(lhs, rhs);
        let max = match ty {
            ForgeType::I256 => self.alloc_i256_const(U256::MAX),
            ForgeType::I1 => self.bool_const(true),
            scalar => self.iconst(scalar, -1),
        };
        self.select(ovf, max, sum)
    }

    fn umax(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        match self.repr(lhs).ty() {
            ForgeType::I256 | ForgeType::I160 | ForgeType::I1 => {
                let gt = self.icmp(IntCC::UnsignedGreaterThan, lhs, rhs);
                self.select(gt, lhs, rhs)
            }
            _ => self.scalar_binary(BinaryOp::Umax, lhs, rhs),
        }
    }

    fn umin(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        match self.repr(lhs).ty() {
            ForgeType::I256 | ForgeType::I160 | ForgeType::I1 => {
                let lt = self.icmp(IntCC::UnsignedLessThan, lhs, rhs);
                self.select(lt, lhs, rhs)
            }
            _ => self.scalar_binary(BinaryOp::Umin, lhs, rhs),
        }
    }

    fn bswap(&mut self, value: Self::Value) -> Self::Value {
        match self.repr(value).ty() {
            ForgeType::I256 => self.i256_bswap(value),
            ForgeType::I160 => self.i160_bswap(value),
            ForgeType::I1 | ForgeType::I8 => value,
            scalar => {
                let v = self.repr(value).as_scalar();
                let val = self.ir_unary(UnaryOp::Bswap, scalar.to_ir_scalar(), v);
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    fn bitor(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.binop(BinaryOp::Bor, lhs, rhs)
    }

    fn bitand(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.binop(BinaryOp::Band, lhs, rhs)
    }

    fn bitxor(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        self.binop(BinaryOp::Bxor, lhs, rhs)
    }

    fn bitnot(&mut self, value: Self::Value) -> Self::Value {
        match self.repr(value).ty() {
            ForgeType::I256 => self.i256_not(value),
            ForgeType::I1 => {
                let v = self.repr(value).as_scalar();
                let val = self.ir_invert_bool(v);
                self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
            }
            scalar => {
                let v = self.repr(value).as_scalar();
                let val = self.ir_unary(UnaryOp::Bnot, scalar.to_ir_scalar(), v);
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    fn clz(&mut self, value: Self::Value) -> Self::Value {
        match self.repr(value).ty() {
            ForgeType::I256 => self.i256_clz(value),
            ForgeType::I1 => {
                let v = self.repr(value).as_scalar();
                let val = self.ir_invert_bool(v);
                self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
            }
            scalar => {
                let ir_ty = scalar.to_ir_scalar();
                let v = self.repr(value).as_scalar();
                let zero = self.ir_iconst(ir_ty, 0);
                let one = self.ir_iconst(ir_ty, 1);
                let nz = self.ir_icmp(forge_ir::IntCC::Ne, v, zero);
                let safe = self.ir_select(nz, v, one);
                let lz = self.ir_unary(UnaryOp::Clz, ir_ty, safe);
                let width = self.ir_iconst(ir_ty, i64::from(scalar.bit_width()));
                let val = self.ir_select(nz, lz, width);
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    fn popcnt(&mut self, value: Self::Value) -> Self::Value {
        match self.repr(value).ty() {
            ForgeType::I256 => {
                let a = self.i256_limbs(value);
                let mut sum = self.ir_unary(UnaryOp::Popcnt, IrType::I64, a[0]);
                for &limb in &a[1..] {
                    let c = self.ir_unary(UnaryOp::Popcnt, IrType::I64, limb);
                    sum = self.ir_binary(BinaryOp::Iadd, sum, c);
                }
                let zero = self.ir_iconst(IrType::I64, 0);
                self.push_value(ValueRepr::I256 {
                    limbs: [sum, zero, zero, zero],
                    known_const: None,
                })
            }
            ForgeType::I1 => value,
            scalar => {
                let v = self.repr(value).as_scalar();
                let val = self.ir_unary(UnaryOp::Popcnt, scalar.to_ir_scalar(), v);
                self.push_value(ValueRepr::Scalar { val, ty: scalar })
            }
        }
    }

    fn bitor_imm(&mut self, lhs: Self::Value, rhs: i64) -> Self::Value {
        let rhs_val = self.iconst(self.repr(lhs).ty(), rhs);
        self.bitor(lhs, rhs_val)
    }

    fn bitand_imm(&mut self, lhs: Self::Value, rhs: i64) -> Self::Value {
        let rhs_val = self.iconst(self.repr(lhs).ty(), rhs);
        self.bitand(lhs, rhs_val)
    }

    fn bitxor_imm(&mut self, lhs: Self::Value, rhs: i64) -> Self::Value {
        let rhs_val = self.iconst(self.repr(lhs).ty(), rhs);
        self.bitxor(lhs, rhs_val)
    }

    fn ishl(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        match self.repr(lhs).ty() {
            ForgeType::I256 => self.i256_shl(lhs, rhs),
            ForgeType::I1 => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                let shifted = self.ir_binary(BinaryOp::Ishl, a, b);
                let one = self.ir_iconst(IrType::I8, 1);
                let val = self.ir_binary(BinaryOp::Band, shifted, one);
                self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
            }
            _ => self.scalar_binary(BinaryOp::Ishl, lhs, rhs),
        }
    }

    fn ushr(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        match self.repr(lhs).ty() {
            ForgeType::I256 => self.i256_shr(lhs, rhs, false),
            ForgeType::I1 => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                let shifted = self.ir_binary(BinaryOp::Ushr, a, b);
                let one = self.ir_iconst(IrType::I8, 1);
                let val = self.ir_binary(BinaryOp::Band, shifted, one);
                self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
            }
            _ => self.scalar_binary(BinaryOp::Ushr, lhs, rhs),
        }
    }

    fn sshr(&mut self, lhs: Self::Value, rhs: Self::Value) -> Self::Value {
        match self.repr(lhs).ty() {
            ForgeType::I256 => self.i256_shr(lhs, rhs, true),
            ForgeType::I1 => lhs,
            _ => self.scalar_binary(BinaryOp::Sshr, lhs, rhs),
        }
    }

    fn zext(&mut self, ty: Self::Type, value: Self::Value) -> Self::Value {
        self.extend_int(ty, value, false)
    }

    fn sext(&mut self, ty: Self::Type, value: Self::Value) -> Self::Value {
        self.extend_int(ty, value, true)
    }

    fn ireduce(&mut self, to: Self::Type, value: Self::Value) -> Self::Value {
        self.lower_ireduce(to, value)
    }

    fn inttoptr(&mut self, value: Self::Value, _ty: Self::Type) -> Self::Value {
        let ir_v = self.cast_to_i64(value, false);
        self.push_value(ValueRepr::Scalar { val: ir_v, ty: ForgeType::Ptr })
    }

    fn gep(
        &mut self,
        ty: Self::Type,
        ptr: Self::Value,
        indexes: &[Self::Value],
        _name: &str,
    ) -> Self::Value {
        self.lower_gep(ty, ptr, indexes)
    }

    fn tail_call(
        &mut self,
        function: Self::Function,
        args: &[Self::Value],
        _tail_call: TailCallKind,
    ) -> Option<Self::Value> {
        self.lower_call(function, args)
    }

    fn is_compile_time_known(&mut self, value: Self::Value) -> Option<Self::Value> {
        Some(self.bool_const(self.known_u256(value).is_some()))
    }

    fn memcpy(&mut self, dst: Self::Value, src: Self::Value, len: Self::Value) {
        let dst = self.repr(dst).as_scalar();
        let src = self.repr(src).as_scalar();
        let len = self.cast_to_i64(len, false);
        let _ =
            self.emit_inst(InstData::MemOp { kind: MemOpKind::Copy, args: [dst, src, len] }, &[]);
    }

    fn unreachable(&mut self) {
        let _ = self.emit_inst(InstData::Trap { code: TrapCode(1) }, &[]);
    }

    fn get_or_build_function(
        &mut self,
        name: &str,
        params: &[Self::Type],
        ret: Option<Self::Type>,
        linkage: Linkage,
        build: impl FnOnce(&mut Self),
    ) -> Self::Function {
        self.lower_get_or_build_function(name, params, ret, linkage, build)
    }

    fn get_function(&mut self, name: &str) -> Option<Self::Function> {
        let id = self.backend.module.decls.func_by_name(name)?;
        let ret = self.backend.func_returns.get(&id).copied().flatten();
        Some(ForgeFunc { id, ret })
    }

    fn get_printf_function(&mut self) -> Self::Function {
        let name = "printf";
        if let Some(f) = self.get_function(name) {
            return f;
        }
        let sig =
            forge_signature(Some(ForgeType::I32), &[ForgeType::Ptr], CallConv::Default, Some(1));
        let id = self.backend.module.declare_func(name, sig, forge_ir::Linkage::Import);
        self.backend.func_returns.insert(id, Some(ForgeType::I32));
        self.backend.func_param_ir_ranges.insert(id, compute_param_ir_ranges(&[ForgeType::Ptr]));
        ForgeFunc { id, ret: Some(ForgeType::I32) }
    }

    fn add_function(
        &mut self,
        name: &str,
        params: &[Self::Type],
        ret: Option<Self::Type>,
        address: Option<usize>,
        linkage: Linkage,
        call_conv: CallConv,
    ) -> Self::Function {
        let sig = forge_signature(ret, params, call_conv, None);
        let id = self.backend.module.declare_func(name, sig, convert_linkage(linkage));
        self.backend.func_returns.insert(id, ret);
        self.backend.func_param_ir_ranges.insert(id, compute_param_ir_ranges(params));
        if let Some(addr) = address {
            self.backend.symbol_addrs.insert(name.to_owned(), addr);
        }
        ForgeFunc { id, ret }
    }

    fn add_function_attribute(
        &mut self,
        function: Option<Self::Function>,
        attribute: Attribute,
        loc: FunctionAttributeLocation,
    ) {
        self.lower_add_function_attribute(function, attribute, loc);
    }
}
