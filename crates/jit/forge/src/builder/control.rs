//! Control-flow (`switch`, `phi`, `icmp`, `tail_call`) and function-attribute lowering.

use super::{
    BuilderState, EvmForgeBuilder,
    ir::{
        compute_param_ir_ranges, convert_intcc, convert_linkage, finalize_function, forge_signature,
    },
};
use crate::types::{ForgeBlock, ForgeFunc, ForgeType, ForgeValue, ValueRepr};
use evm2_jit_backend::{Attribute, CallConv, FunctionAttributeLocation, IntCC, Linkage};
use forge_ir::{
    BinaryOp, Block, InlineHint, InstData, SwitchData, Type as IrType, Value as IrValue, ValueList,
};
use std::collections::HashSet;

impl EvmForgeBuilder<'_> {
    pub(super) fn lower_icmp(
        &mut self,
        cond: IntCC,
        lhs: ForgeValue,
        rhs: ForgeValue,
    ) -> ForgeValue {
        let ty = self.repr(lhs).ty();
        debug_assert_eq!(ty, self.repr(rhs).ty());
        let val = match ty {
            ForgeType::I256 => self.i256_icmp(cond, lhs, rhs),
            ForgeType::I160 => {
                let a = self.i160_limbs(lhs);
                let b = self.i160_limbs(rhs);
                let is_signed = matches!(
                    cond,
                    IntCC::SignedLessThan
                        | IntCC::SignedLessThanOrEqual
                        | IntCC::SignedGreaterThan
                        | IntCC::SignedGreaterThanOrEqual
                );
                let (a_ext, a_hi, b_ext, b_hi) = if is_signed {
                    let a_ext = self.ir_sext(IrType::I64, a[2]);
                    let b_ext = self.ir_sext(IrType::I64, b[2]);
                    let c63 = self.ir_iconst(IrType::I64, 63);
                    let a_hi = self.ir_binary(BinaryOp::Sshr, a_ext, c63);
                    let b_hi = self.ir_binary(BinaryOp::Sshr, b_ext, c63);
                    (a_ext, a_hi, b_ext, b_hi)
                } else {
                    let zero = self.ir_iconst(IrType::I64, 0);
                    (self.ir_uext(IrType::I64, a[2]), zero, self.ir_uext(IrType::I64, b[2]), zero)
                };
                let l = self.push_value(ValueRepr::I256 {
                    limbs: [a[0], a[1], a_ext, a_hi],
                    known_const: None,
                });
                let r = self.push_value(ValueRepr::I256 {
                    limbs: [b[0], b[1], b_ext, b_hi],
                    known_const: None,
                });
                self.i256_icmp(cond, l, r)
            }
            ForgeType::I1 => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                if matches!(
                    cond,
                    IntCC::SignedLessThan
                        | IntCC::SignedLessThanOrEqual
                        | IntCC::SignedGreaterThan
                        | IntCC::SignedGreaterThanOrEqual
                ) {
                    // Sign-extend 1-bit values (1 -> -1, 0 -> 0) before signed comparison.
                    let zero = self.ir_iconst(IrType::I8, 0);
                    let a_s = self.ir_binary(BinaryOp::Isub, zero, a);
                    let b_s = self.ir_binary(BinaryOp::Isub, zero, b);
                    self.ir_icmp(convert_intcc(cond), a_s, b_s)
                } else {
                    self.ir_icmp(convert_intcc(cond), a, b)
                }
            }
            _ => {
                let a = self.repr(lhs).as_scalar();
                let b = self.repr(rhs).as_scalar();
                self.ir_icmp(convert_intcc(cond), a, b)
            }
        };
        self.push_value(ValueRepr::Scalar { val, ty: ForgeType::I1 })
    }

    pub(super) fn lower_switch(
        &mut self,
        index: ForgeValue,
        default: ForgeBlock,
        targets: &[(u64, ForgeBlock)],
        default_is_cold: bool,
    ) {
        if default_is_cold {
            self.state.func.blocks[default.0.index()].cold = true;
        }
        let mut seen = HashSet::with_capacity(targets.len());
        let mut cases = Vec::with_capacity(targets.len());
        for &(val, blk) in targets {
            if seen.insert(val) {
                cases.push((val, self.state.func.block_call(blk.0, &[])));
            }
        }
        let sentinel = |seen: &HashSet<u64>| -> i64 {
            (0..=seen.len() as u64)
                .map(|k| u64::MAX - k)
                .find(|v| !seen.contains(v))
                .expect("u64 sentinel available") as i64
        };
        let arg = match *self.repr(index) {
            ValueRepr::Scalar { val, ty } => match ty {
                ForgeType::I8
                | ForgeType::I16
                | ForgeType::I32
                | ForgeType::I64
                | ForgeType::I1
                | ForgeType::Ptr => val,
                ForgeType::I128 => {
                    let lo = self.ir_trunc(IrType::I64, val);
                    let c64 = self.ir_iconst(IrType::I128, 64);
                    let hi128 = self.ir_binary(BinaryOp::Ushr, val, c64);
                    let hi = self.ir_trunc(IrType::I64, hi128);
                    let zero = self.ir_iconst(IrType::I64, 0);
                    let hi_zero = self.ir_icmp(forge_ir::IntCC::Eq, hi, zero);
                    let miss = self.ir_iconst(IrType::I64, sentinel(&seen));
                    self.ir_select(hi_zero, lo, miss)
                }
                ForgeType::Void | ForgeType::I160 | ForgeType::I256 | ForgeType::Array { .. } => {
                    unreachable!()
                }
            },
            ValueRepr::I160 { limbs } => {
                let w2_64 = self.ir_uext(IrType::I64, limbs[2]);
                let hi = self.ir_binary(BinaryOp::Bor, limbs[1], w2_64);
                let zero = self.ir_iconst(IrType::I64, 0);
                let hi_zero = self.ir_icmp(forge_ir::IntCC::Eq, hi, zero);
                let miss = self.ir_iconst(IrType::I64, sentinel(&seen));
                self.ir_select(hi_zero, limbs[0], miss)
            }
            ValueRepr::I256 { limbs, .. } => {
                let hi12 = self.ir_binary(BinaryOp::Bor, limbs[1], limbs[2]);
                let hi = self.ir_binary(BinaryOp::Bor, hi12, limbs[3]);
                let zero = self.ir_iconst(IrType::I64, 0);
                let hi_zero = self.ir_icmp(forge_ir::IntCC::Eq, hi, zero);
                let miss = self.ir_iconst(IrType::I64, sentinel(&seen));
                self.ir_select(hi_zero, limbs[0], miss)
            }
        };

        let default = self.state.func.block_call(default.0, &[]);
        let table = self.state.func.create_switch(SwitchData { cases, default });
        let _ = self.emit_inst(InstData::Switch { arg, table }, &[]);
    }

    pub(super) fn lower_phi(
        &mut self,
        ty: ForgeType,
        incoming: &[(ForgeValue, ForgeBlock)],
    ) -> ForgeValue {
        let Some(cur) = self.state.cur_block else {
            return self.zero_value(ty);
        };
        if incoming.is_empty() {
            return self.zero_value(ty);
        }

        let (result, ir_param_types): (ForgeValue, Vec<IrType>) = match ty {
            ForgeType::I160 => {
                let l0 = self.state.func.append_block_param(cur, IrType::I64);
                let l1 = self.state.func.append_block_param(cur, IrType::I64);
                let l2 = self.state.func.append_block_param(cur, IrType::I32);
                (
                    self.push_value(ValueRepr::I160 { limbs: [l0, l1, l2] }),
                    vec![IrType::I64, IrType::I64, IrType::I32],
                )
            }
            ForgeType::I256 => {
                let limbs =
                    std::array::from_fn(|_| self.state.func.append_block_param(cur, IrType::I64));
                (
                    self.push_value(ValueRepr::I256 { limbs, known_const: None }),
                    vec![IrType::I64; 4],
                )
            }
            scalar => {
                let ir_ty = scalar.to_ir_scalar();
                let p = self.state.func.append_block_param(cur, ir_ty);
                (self.push_value(ValueRepr::Scalar { val: p, ty: scalar }), vec![ir_ty])
            }
        };

        let incoming_ir: Vec<(Block, Vec<IrValue>)> = incoming
            .iter()
            .map(|&(val, pred)| {
                let mut ir_vals = Vec::with_capacity(ir_param_types.len());
                self.repr(val).push_ir_values(&mut ir_vals);
                (pred.0, ir_vals)
            })
            .collect();

        let layout_len = self.state.func.layout.len();
        for bi in 0..layout_len {
            let pred = self.state.func.layout[bi];
            let Some(term) = self.state.func.terminator(pred) else { continue };

            let mut dest_args = Vec::new();
            let mut has_target = false;
            self.state.func.for_each_dest(term, |bc| {
                let matches = bc.block == cur;
                has_target |= matches;
                dest_args.push((matches, self.state.func.list(bc.args).to_vec()));
            });
            if !has_target {
                continue;
            }

            let matching_entries: Vec<&[IrValue]> = incoming_ir
                .iter()
                .filter_map(|(p, vals)| (*p == pred).then_some(vals.as_slice()))
                .collect();
            let mut pred_zero: Option<Vec<IrValue>> = None;
            let mut match_cursor = 0usize;

            let edge_updates: Vec<Option<ValueList>> = dest_args
                .into_iter()
                .map(|(matches, mut args)| {
                    if !matches {
                        return None;
                    }
                    if let Some(vals) = matching_entries.get(match_cursor) {
                        args.extend_from_slice(vals);
                        match_cursor += 1;
                    } else if let Some(vals) = matching_entries.last() {
                        args.extend_from_slice(vals);
                    } else {
                        let zeros = pred_zero.get_or_insert_with(|| {
                            let insert_pos =
                                self.state.func.blocks[pred.index()].insts.len().saturating_sub(1);
                            let mut zs = Vec::with_capacity(ir_param_types.len());
                            for (k, &ir_ty) in ir_param_types.iter().enumerate() {
                                let c = self
                                    .state
                                    .func
                                    .make_inst(InstData::Iconst { ty: ir_ty, imm: 0 }, &[ir_ty]);
                                self.state.func.blocks[pred.index()]
                                    .insts
                                    .insert(insert_pos + k, c);
                                zs.push(self.state.func.first_result(c));
                            }
                            zs
                        });
                        args.extend_from_slice(zeros);
                    }
                    Some(self.state.func.make_list(&args))
                })
                .collect();

            let mut idx = 0usize;
            self.state.func.for_each_dest_mut(term, |bc| {
                if let Some(list) = edge_updates[idx] {
                    bc.args = list;
                }
                idx += 1;
            });
        }

        result
    }

    pub(super) fn lower_call(
        &mut self,
        function: ForgeFunc,
        args: &[ForgeValue],
    ) -> Option<ForgeValue> {
        let mut ir_args = Vec::with_capacity(args.len() * 4);
        for &arg in args {
            self.repr(arg).push_ir_values(&mut ir_args);
        }
        let arg_list = self.state.func.make_list(&ir_args);
        let mut ret_ir_tys = Vec::new();
        if let Some(ret_ty) = function.ret {
            ret_ty.push_ir_types(&mut ret_ir_tys);
        }

        let inst =
            self.emit_inst(InstData::Call { callee: function.id, args: arg_list }, &ret_ir_tys);
        let ret_ty = function.ret?;
        if ret_ty == ForgeType::Void {
            return None;
        }
        let Some(inst) = inst else {
            return Some(self.zero_value(ret_ty));
        };
        let repr = match ret_ty {
            ForgeType::I160 => ValueRepr::I160 {
                limbs: [
                    self.state.func.result(inst, 0),
                    self.state.func.result(inst, 1),
                    self.state.func.result(inst, 2),
                ],
            },
            ForgeType::I256 => ValueRepr::I256 {
                limbs: [
                    self.state.func.result(inst, 0),
                    self.state.func.result(inst, 1),
                    self.state.func.result(inst, 2),
                    self.state.func.result(inst, 3),
                ],
                known_const: None,
            },
            scalar => ValueRepr::Scalar { val: self.state.func.result(inst, 0), ty: scalar },
        };
        Some(self.push_value(repr))
    }

    pub(super) fn lower_get_or_build_function(
        &mut self,
        name: &str,
        params: &[ForgeType],
        ret: Option<ForgeType>,
        linkage: Linkage,
        build: impl FnOnce(&mut Self),
    ) -> ForgeFunc {
        if let Some(id) = self.backend.module.decls.func_by_name(name)
            && self.backend.module.body(id).is_some()
        {
            return ForgeFunc { id, ret };
        }

        let sig = forge_signature(ret, params, CallConv::Default, None);
        let helper_id = self.backend.module.declare_func(name, sig, convert_linkage(linkage));
        self.backend.func_returns.insert(helper_id, ret);
        self.backend.func_param_ir_ranges.insert(helper_id, compute_param_ir_ranges(params));

        let helper_state = BuilderState::new(helper_id, name, ret, params);
        let saved = std::mem::replace(&mut self.state, helper_state);
        build(self);
        let mut built_state = std::mem::replace(&mut self.state, saved);
        finalize_function(&mut built_state.func);
        self.backend.module.define_func(helper_id, built_state.func);

        ForgeFunc { id: helper_id, ret }
    }

    pub(super) fn lower_add_function_attribute(
        &mut self,
        function: Option<ForgeFunc>,
        attribute: Attribute,
        loc: FunctionAttributeLocation,
    ) {
        let func_id = function.map_or(self.state.func_id, |f| f.id);
        let decl = &mut self.backend.module.decls.funcs[func_id.index()];

        match loc {
            FunctionAttributeLocation::Function => match attribute {
                Attribute::NoReturn => decl.noreturn = true,
                Attribute::NoUnwind => decl.nounwind = true,
                Attribute::Cold => decl.cold = true,
                Attribute::AlwaysInline => decl.inline = InlineHint::Always,
                Attribute::HintInline => decl.inline = InlineHint::Hint,
                Attribute::NoInline => decl.inline = InlineHint::Never,
                Attribute::AllFramePointers if function.is_none() => {
                    self.backend.set_all_frame_pointers();
                }
                _ => {}
            },
            FunctionAttributeLocation::Param(idx) => {
                // Map high-level ForgeType parameter index to its lowered Forge IR parameter index
                // so attributes never land on a wide-int limb when earlier params are I160/I256.
                let ir_range = if func_id == self.state.func_id {
                    self.state.param_ir_ranges.get(idx as usize).copied()
                } else {
                    self.backend
                        .func_param_ir_ranges
                        .get(&func_id)
                        .and_then(|ranges| ranges.get(idx as usize).copied())
                };
                let Some((ir_start, ir_len)) = ir_range else { return };
                if ir_len != 1 {
                    return;
                }
                let ir_idx = ir_start as u32;
                if attribute == Attribute::Writable && ir_idx < 32 {
                    *self.backend.writable_params.entry(func_id).or_default() |= 1u32 << ir_idx;
                }
                if attribute == Attribute::NoCapture
                    && (ir_idx as usize) < forge_ir::NOCAPTURE_MAX_ARGS
                {
                    decl.nocapture |= 1u32 << ir_idx;
                }
                let body = if func_id == self.state.func_id {
                    Some(&mut self.state.func)
                } else {
                    self.backend.module.bodies.get_mut(func_id.index()).and_then(|b| b.as_mut())
                };
                if let Some(body) = body
                    && (ir_idx as usize) < body.sig.params.len()
                {
                    match attribute {
                        Attribute::NoAlias => {
                            if !body.noalias_args.contains(&ir_idx) {
                                body.noalias_args.push(ir_idx);
                            }
                        }
                        Attribute::Dereferenceable(size) => {
                            let size = size.min(u32::MAX as u64) as u32;
                            if let Some((_, existing)) =
                                body.deref_args.iter_mut().find(|(p, _)| *p == ir_idx)
                            {
                                *existing = (*existing).max(size);
                            } else {
                                body.deref_args.push((ir_idx, size));
                            }
                        }
                        _ => {}
                    }
                }
            }
            FunctionAttributeLocation::Return => {}
        }
    }
}
