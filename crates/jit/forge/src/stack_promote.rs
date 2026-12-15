//! Scalar promotion of loop-carried `Writable + NoAlias + Dereferenceable` stack slots.

use crate::FxHashMap;
use forge_ir::{
    Block, BlockCall, FuncId, Function, Inst, InstData, MemFlags, Module, Type, Value, ValueDef,
    ValueList,
    analysis::{Cfg, DomTree, Loop, LoopInfo},
};

const MAX_PROMOTED_SLOTS: usize = 12;
const MAX_PROMOTIONS_PER_FUNC: usize = 16;

/// Promotes `I64` loads/stores on `Writable + NoAlias + Dereferenceable` pointer parameters
/// inside call-free, single-path natural loops into loop-carried block parameters.
pub(crate) fn promote_writable_loop_slots(
    module: &mut Module,
    writable_params: &FxHashMap<FuncId, u32>,
) {
    for (idx, body) in module.bodies.iter_mut().enumerate() {
        let Some(func) = body.as_mut() else { continue };
        let writable_mask = writable_params.get(&FuncId::new(idx)).copied().unwrap_or(0);
        if writable_mask == 0 {
            continue;
        }
        promote_function(func, writable_mask);
    }
}

fn promote_function(func: &mut Function, writable_mask: u32) {
    if func.has_aliases() {
        func.resolve_all_aliases();
    }

    for _ in 0..MAX_PROMOTIONS_PER_FUNC {
        let cfg = Cfg::compute(func);
        let dt = DomTree::compute(func, &cfg);
        let loop_info = LoopInfo::compute(func, &cfg, &dt);
        if loop_info.loops.is_empty() {
            break;
        }

        // Process innermost loops first so inner promotions do not get blocked by outer headers.
        let mut order: Vec<usize> = (0..loop_info.loops.len()).collect();
        order.sort_by(|&a, &b| loop_info.loops[b].depth.cmp(&loop_info.loops[a].depth));

        let mut promoted = false;
        for li in order {
            if let Some(plan) = find_candidate(func, &cfg, &dt, &loop_info, li, writable_mask) {
                apply_promotion(func, &plan);
                promoted = true;
                break;
            }
        }
        if !promoted {
            break;
        }
    }
}

struct PromotionPlan {
    entry: Block,
    pidx: u32,
    header: Block,
    preheader: Block,
    latch: Block,
    chain: Vec<Block>,
    in_loop: Vec<bool>,
    base_val: Value,
    offsets: Vec<i32>,
}

fn find_candidate(
    func: &Function,
    cfg: &Cfg,
    dt: &DomTree,
    loop_info: &LoopInfo,
    loop_idx: usize,
    writable_mask: u32,
) -> Option<PromotionPlan> {
    let lp: &Loop = &loop_info.loops[loop_idx];
    let header = lp.header;
    let entry = func.entry_block()?;
    if header == entry || lp.blocks.len() < 2 {
        return None;
    }

    let mut in_loop = vec![false; func.blocks.len()];
    for &b in &lp.blocks {
        if loop_info.block_loop[b.index()] != Some(loop_idx as u32) {
            return None;
        }
        in_loop[b.index()] = true;
    }

    // Header must have exactly 2 predecessors total (both reachable): one preheader outside L and
    // one latch in L. Reject if any unreachable block also targets header, since appending block
    // params to header would leave that dead predecessor with mismatched edge arity.
    let all_header_preds = cfg.preds(header);
    if all_header_preds.len() != 2 {
        return None;
    }
    let mut preheader = None;
    let mut latch = None;
    for &p in all_header_preds {
        if !dt.is_reachable(p) {
            return None;
        }
        if in_loop[p.index()] {
            latch = Some(p);
        } else {
            preheader = Some(p);
        }
    }
    let (preheader, latch) = (preheader?, latch?);
    if latch == header {
        return None;
    }

    if !matches!(
        func.terminator(preheader).map(|t| func.inst(t)),
        Some(InstData::Jump { dest }) if dest.block == header
    ) || !matches!(
        func.terminator(latch).map(|t| func.inst(t)),
        Some(InstData::Jump { dest }) if dest.block == header
    ) {
        return None;
    }

    // Every block in L \ {header} must have a single reachable predecessor inside L.
    for &b in &lp.blocks {
        if b == header {
            continue;
        }
        let mut pred_count = 0usize;
        let mut pred_in_loop = false;
        for &p in cfg.preds(b) {
            if dt.is_reachable(p) {
                pred_count += 1;
                pred_in_loop = in_loop[p.index()];
            }
        }
        if pred_count != 1 || !pred_in_loop {
            return None;
        }
    }

    // Reconstruct the single linear path from header to latch.
    let chain = build_linear_chain(func, header, latch, &in_loop, lp.blocks.len())?;

    // Try each eligible Writable + NoAlias + Dereferenceable entry parameter.
    for (pidx, &base_val) in func.block_params(entry).iter().enumerate() {
        if pidx >= 32 || (writable_mask & (1u32 << pidx)) == 0 {
            continue;
        }
        let pidx_u32 = pidx as u32;
        if !func.noalias_args.contains(&pidx_u32) {
            continue;
        }
        let Some(&(_, deref_size)) = func.deref_args.iter().find(|&&(p, _)| p == pidx_u32) else {
            continue;
        };

        if let Some(offsets) =
            collect_promotable_offsets(func, entry, &chain, pidx_u32, base_val, deref_size)
        {
            return Some(PromotionPlan {
                entry,
                pidx: pidx_u32,
                header,
                preheader,
                latch,
                chain,
                in_loop,
                base_val,
                offsets,
            });
        }
    }

    None
}

fn build_linear_chain(
    func: &Function,
    header: Block,
    latch: Block,
    in_loop: &[bool],
    expected_len: usize,
) -> Option<Vec<Block>> {
    let mut chain = Vec::with_capacity(expected_len);
    let mut cur = header;
    loop {
        if chain.contains(&cur) {
            return None;
        }
        chain.push(cur);

        let term = func.terminator(cur)?;
        match func.inst(term) {
            InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {}
            _ => return None,
        }

        if cur == latch {
            break;
        }

        let mut next = None;
        for succ in func.successors(cur) {
            if !in_loop[succ.index()] {
                continue;
            }
            if succ == header {
                return None;
            }
            match next {
                None => next = Some(succ),
                Some(prev) if prev == succ => {}
                Some(_) => return None,
            }
        }
        cur = next?;
    }

    (chain.len() == expected_len).then_some(chain)
}

fn is_disjoint_base(func: &Function, entry: Block, target_pidx: u32, addr: Value) -> bool {
    match func.value_def(addr) {
        ValueDef::Param(b, idx) if b == entry => {
            let idx_u32 = u32::from(idx);
            idx_u32 != target_pidx && func.noalias_args.contains(&idx_u32)
        }
        ValueDef::Result(inst, _) => matches!(func.inst(inst), InstData::StackAddr { .. }),
        _ => false,
    }
}

fn is_valid_base_offset(offset: i32, deref_size: u32) -> bool {
    offset >= 0
        && offset % 8 == 0
        && (offset as u32).checked_add(8).is_some_and(|end| end <= deref_size)
}

fn collect_promotable_offsets(
    func: &Function,
    entry: Block,
    chain: &[Block],
    pidx: u32,
    base_val: Value,
    deref_size: u32,
) -> Option<Vec<i32>> {
    let mut stored_offsets = Vec::new();

    for &b in chain {
        for &inst in func.block_insts(b) {
            match *func.inst(inst) {
                InstData::Call { .. }
                | InstData::CallIndirect { .. }
                | InstData::Invoke { .. }
                | InstData::MemOp { .. }
                | InstData::AtomicLoad { .. }
                | InstData::AtomicStore { .. }
                | InstData::AtomicRmw { .. }
                | InstData::AtomicCas { .. }
                | InstData::Fence { .. }
                | InstData::Trap { .. } => return None,
                InstData::Load { ty, flags, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) {
                        return None;
                    }
                    let a = func.resolve(addr);
                    if a == base_val {
                        if ty != Type::I64 || !is_valid_base_offset(offset, deref_size) {
                            return None;
                        }
                    } else if !is_disjoint_base(func, entry, pidx, a) {
                        return None;
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) || func.resolve(value) == base_val {
                        return None;
                    }
                    let a = func.resolve(addr);
                    if a == base_val {
                        if func.value_type(func.resolve(value)) != Type::I64
                            || !is_valid_base_offset(offset, deref_size)
                        {
                            return None;
                        }
                        stored_offsets.push(offset);
                    } else if !is_disjoint_base(func, entry, pidx, a) {
                        return None;
                    }
                }
                _ => {
                    let mut uses_base = false;
                    func.for_each_arg(inst, |arg| {
                        if func.resolve(arg) == base_val {
                            uses_base = true;
                        }
                    });
                    if uses_base {
                        return None;
                    }
                }
            }
        }
    }

    stored_offsets.sort_unstable();
    stored_offsets.dedup();
    if stored_offsets.is_empty() || stored_offsets.len() > MAX_PROMOTED_SLOTS {
        return None;
    }
    Some(stored_offsets)
}

fn find_preheader_stored_value(
    func: &Function,
    plan: &PromotionPlan,
    offset: i32,
) -> Option<Value> {
    for &inst in func.block_insts(plan.preheader).iter().rev() {
        match *func.inst(inst) {
            InstData::Call { .. }
            | InstData::CallIndirect { .. }
            | InstData::Invoke { .. }
            | InstData::MemOp { .. }
            | InstData::AtomicLoad { .. }
            | InstData::AtomicStore { .. }
            | InstData::AtomicRmw { .. }
            | InstData::AtomicCas { .. }
            | InstData::Fence { .. } => return None,
            InstData::Store { flags, value, addr, offset: st_off } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                let a = func.resolve(addr);
                if a == plan.base_val {
                    if st_off == offset {
                        let v = func.resolve(value);
                        return (func.value_type(v) == Type::I64).then_some(v);
                    }
                    if st_off % 8 != 0 || func.value_type(func.resolve(value)) != Type::I64 {
                        return None;
                    }
                } else if !is_disjoint_base(func, plan.entry, plan.pidx, a) {
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

fn apply_promotion(func: &mut Function, plan: &PromotionPlan) {
    // 1. Preload all promoted slots in the preheader right before its Jump to header, forwarding
    //    any non-clobbered I64 store already in the preheader.
    let term_ph = func.blocks[plan.preheader.index()].insts.pop().expect("preheader terminator");
    let mut init_vals = Vec::with_capacity(plan.offsets.len());
    for &offset in &plan.offsets {
        if let Some(forwarded) = find_preheader_stored_value(func, plan, offset) {
            init_vals.push(forwarded);
            continue;
        }
        let load = func.make_inst(
            InstData::Load {
                ty: Type::I64,
                flags: MemFlags::trusted(),
                addr: plan.base_val,
                offset,
            },
            &[Type::I64],
        );
        func.append_inst(plan.preheader, load);
        init_vals.push(func.first_result(load));
    }
    func.append_inst(plan.preheader, term_ph);
    append_jump_args(func, term_ph, &init_vals);

    // 2. Append loop-carried I64 parameters to the loop header.
    let mut cur_vals = Vec::with_capacity(plan.offsets.len());
    for _ in &plan.offsets {
        cur_vals.push(func.append_block_param(plan.header, Type::I64));
    }

    // 3. Walk the linear chain, folding loads/stores and materializing exit writebacks.
    for &b in &plan.chain {
        let old_insts = std::mem::take(&mut func.blocks[b.index()].insts);
        let mut kept = Vec::with_capacity(old_insts.len());
        for inst in old_insts {
            match *func.inst(inst) {
                InstData::Load { addr, offset, .. } if func.resolve(addr) == plan.base_val => {
                    if let Ok(slot_idx) = plan.offsets.binary_search(&offset) {
                        let res = func.first_result(inst);
                        func.replace_uses(res, cur_vals[slot_idx]);
                        continue;
                    }
                }
                InstData::Store { value, addr, offset, .. }
                    if func.resolve(addr) == plan.base_val =>
                {
                    if let Ok(slot_idx) = plan.offsets.binary_search(&offset) {
                        cur_vals[slot_idx] = func.resolve(value);
                        continue;
                    }
                }
                _ => {}
            }
            kept.push(inst);
        }
        func.blocks[b.index()].insts = kept;

        if let Some(term) = func.terminator(b) {
            redirect_exit_edges(func, term, plan, &cur_vals);
        }
    }

    // 4. Pass updated slot values along the latch back-edge.
    let term_latch = func.terminator(plan.latch).expect("latch terminator");
    for v in &mut cur_vals {
        *v = func.resolve(*v);
    }
    append_jump_args(func, term_latch, &cur_vals);

    if func.has_aliases() {
        func.resolve_all_aliases();
    }
}

fn append_jump_args(func: &mut Function, jump_inst: Inst, extra: &[Value]) {
    let (target_block, old_list) = match *func.inst(jump_inst) {
        InstData::Jump { dest } => (dest.block, dest.args),
        _ => unreachable!("expected Jump terminator"),
    };
    let mut args = func.list(old_list).to_vec();
    args.extend_from_slice(extra);
    let new_list = func.make_list(&args);
    *func.inst_mut(jump_inst) =
        InstData::Jump { dest: BlockCall { block: target_block, args: new_list } };
}

fn redirect_exit_edges(func: &mut Function, term: Inst, plan: &PromotionPlan, cur_vals: &[Value]) {
    let mut exit_calls: Vec<BlockCall> = Vec::new();
    func.for_each_dest(term, |bc| {
        if !plan.in_loop[bc.block.index()] {
            exit_calls.push(*bc);
        }
    });
    if exit_calls.is_empty() {
        return;
    }

    let mut replacements: Vec<(Block, Vec<Value>, Block)> = Vec::new();
    for bc in exit_calls {
        let resolved_args: Vec<Value> =
            func.list(bc.args).iter().map(|&v| func.resolve(v)).collect();
        if replacements.iter().any(|(eb, ea, _)| *eb == bc.block && *ea == resolved_args) {
            continue;
        }

        let wb = func.append_block();
        func.blocks[wb.index()].cold = func.blocks[bc.block.index()].cold;
        if !func.emit_order.is_empty() {
            func.emit_order.push(wb);
        }

        for (&off, &val) in plan.offsets.iter().zip(cur_vals) {
            let val = func.resolve(val);
            let store = func.make_inst(
                InstData::Store {
                    flags: MemFlags::trusted(),
                    value: val,
                    addr: plan.base_val,
                    offset: off,
                },
                &[],
            );
            func.append_inst(wb, store);
        }

        let dest_call = func.block_call(bc.block, &resolved_args);
        let jump = func.make_inst(InstData::Jump { dest: dest_call }, &[]);
        func.append_inst(wb, jump);

        replacements.push((bc.block, resolved_args, wb));
    }

    // Rewrite each out-of-loop BlockCall on `term` to point to its writeback block.
    let mut mapped = Vec::new();
    func.for_each_dest(term, |bc| {
        if !plan.in_loop[bc.block.index()] {
            let resolved: Vec<Value> =
                func.list(bc.args).iter().map(|&v| func.resolve(v)).collect();
            let wb = replacements
                .iter()
                .find(|(eb, ea, _)| *eb == bc.block && *ea == resolved)
                .map(|&(_, _, wb)| wb)
                .expect("writeback block created");
            mapped.push(Some(wb));
        } else {
            mapped.push(None);
        }
    });
    let mut idx = 0usize;
    func.for_each_dest_mut(term, |bc| {
        if let Some(wb) = mapped[idx] {
            *bc = BlockCall { block: wb, args: ValueList::EMPTY };
        }
        idx += 1;
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{AbiParam, BinaryOp, IntCC, Linkage, Signature, verify};

    fn make_loop_module(writable: bool, with_call_in_loop: bool) -> (Module, FuncId) {
        let mut module = Module::new();
        let sig = Signature {
            params: vec![AbiParam::new(Type::I64), AbiParam::new(Type::I64)],
            returns: vec![AbiParam::new(Type::I64)],
            ..Default::default()
        };
        let fid = module.declare_func("test_loop", sig.clone(), Linkage::Export);

        let mut f = Function { name: "test_loop".into(), sig, ..Default::default() };
        f.noalias_args = vec![0, 1];
        f.deref_args = vec![(1, 256)];

        let entry = f.append_block();
        let _p0 = f.append_block_param(entry, Type::I64);
        let p1 = f.append_block_param(entry, Type::I64);

        let head = f.append_block();
        let body = f.append_block();
        let latch = f.append_block();
        let early_exit = f.append_block();
        let done_exit = f.append_block();

        let c0 = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 0 }, &[Type::I64]);
        f.append_inst(entry, c0);
        let c10 = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 10 }, &[Type::I64]);
        f.append_inst(entry, c10);
        let c1 = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 1 }, &[Type::I64]);
        f.append_inst(entry, c1);
        let s0 = f.make_inst(
            InstData::Store {
                flags: MemFlags::trusted(),
                value: f.first_result(c10),
                addr: p1,
                offset: 0,
            },
            &[],
        );
        f.append_inst(entry, s0);
        let s1 = f.make_inst(
            InstData::Store {
                flags: MemFlags::trusted(),
                value: f.first_result(c0),
                addr: p1,
                offset: 8,
            },
            &[],
        );
        f.append_inst(entry, s1);
        let j_head = f.make_inst(
            InstData::Jump { dest: BlockCall { block: head, args: ValueList::EMPTY } },
            &[],
        );
        f.append_inst(entry, j_head);

        let l_n = f.make_inst(
            InstData::Load { ty: Type::I64, flags: MemFlags::trusted(), addr: p1, offset: 0 },
            &[Type::I64],
        );
        f.append_inst(head, l_n);
        let cond_zero = f.make_inst(
            InstData::Icmp { cc: IntCC::Eq, args: [f.first_result(l_n), f.first_result(c0)] },
            &[Type::I8],
        );
        f.append_inst(head, cond_zero);
        let br_head = f.make_inst(
            InstData::Brif {
                cond: f.first_result(cond_zero),
                then_dest: BlockCall { block: done_exit, args: ValueList::EMPTY },
                else_dest: BlockCall { block: body, args: ValueList::EMPTY },
            },
            &[],
        );
        f.append_inst(head, br_head);

        let cond_early = f.make_inst(
            InstData::Icmp { cc: IntCC::Eq, args: [f.first_result(l_n), f.first_result(c1)] },
            &[Type::I8],
        );
        f.append_inst(body, cond_early);
        let br_body = f.make_inst(
            InstData::Brif {
                cond: f.first_result(cond_early),
                then_dest: BlockCall { block: early_exit, args: ValueList::EMPTY },
                else_dest: BlockCall { block: latch, args: ValueList::EMPTY },
            },
            &[],
        );
        f.append_inst(body, br_body);

        if with_call_in_loop {
            let ext_sig = Signature {
                params: vec![AbiParam::new(Type::I64)],
                returns: vec![],
                ..Default::default()
            };
            let ext_id = module.declare_func("ext_sink", ext_sig, Linkage::Import);
            let call_args = f.make_list(&[f.first_result(l_n)]);
            let call = f.make_inst(InstData::Call { callee: ext_id, args: call_args }, &[]);
            f.append_inst(latch, call);
        }
        let l_acc = f.make_inst(
            InstData::Load { ty: Type::I64, flags: MemFlags::trusted(), addr: p1, offset: 8 },
            &[Type::I64],
        );
        f.append_inst(latch, l_acc);
        let next_acc = f.make_inst(
            InstData::Binary {
                op: BinaryOp::Iadd,
                args: [f.first_result(l_acc), f.first_result(l_n)],
            },
            &[Type::I64],
        );
        f.append_inst(latch, next_acc);
        let next_n = f.make_inst(
            InstData::Binary {
                op: BinaryOp::Isub,
                args: [f.first_result(l_n), f.first_result(c1)],
            },
            &[Type::I64],
        );
        f.append_inst(latch, next_n);
        let st_acc = f.make_inst(
            InstData::Store {
                flags: MemFlags::trusted(),
                value: f.first_result(next_acc),
                addr: p1,
                offset: 8,
            },
            &[],
        );
        f.append_inst(latch, st_acc);
        let st_n = f.make_inst(
            InstData::Store {
                flags: MemFlags::trusted(),
                value: f.first_result(next_n),
                addr: p1,
                offset: 0,
            },
            &[],
        );
        f.append_inst(latch, st_n);
        let j_back = f.make_inst(
            InstData::Jump { dest: BlockCall { block: head, args: ValueList::EMPTY } },
            &[],
        );
        f.append_inst(latch, j_back);

        for exit_b in [early_exit, done_exit] {
            let out = f.make_inst(
                InstData::Load { ty: Type::I64, flags: MemFlags::trusted(), addr: p1, offset: 8 },
                &[Type::I64],
            );
            f.append_inst(exit_b, out);
            let ret_args = f.make_list(&[f.first_result(out)]);
            let ret = f.make_inst(InstData::Return { args: ret_args }, &[]);
            f.append_inst(exit_b, ret);
        }

        module.bodies[fid.index()] = Some(f);
        verify::verify_module(&module).unwrap();

        let mut writable_map = FxHashMap::default();
        if writable {
            writable_map.insert(fid, 1u32 << 1);
        }
        promote_writable_loop_slots(&mut module, &writable_map);
        verify::verify_module(&module).unwrap();
        (module, fid)
    }

    fn count_in_loop_mem(f: &Function, header: Block, body: Block, latch: Block) -> usize {
        [header, body, latch]
            .into_iter()
            .flat_map(|b| f.block_insts(b).iter().copied())
            .filter(|&i| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. }))
            .count()
    }

    #[test]
    fn promotes_writable_call_free_loop_and_skips_unsafe() {
        let (mod_ok, fid_ok) = make_loop_module(true, false);
        let f_ok = mod_ok.bodies[fid_ok.index()].as_ref().unwrap();
        assert_eq!(count_in_loop_mem(f_ok, Block::new(1), Block::new(2), Block::new(3)), 0);
        // Header gained 2 loop-carried params for offsets 0 and 8, plus 2 writeback blocks.
        assert_eq!(f_ok.block_params(Block::new(1)).len(), 2);
        assert_eq!(f_ok.layout.len(), 8);

        let (mod_ro, fid_ro) = make_loop_module(false, false);
        let f_ro = mod_ro.bodies[fid_ro.index()].as_ref().unwrap();
        assert_eq!(count_in_loop_mem(f_ro, Block::new(1), Block::new(2), Block::new(3)), 4);

        let (mod_call, fid_call) = make_loop_module(true, true);
        let f_call = mod_call.bodies[fid_call.index()].as_ref().unwrap();
        assert_eq!(count_in_loop_mem(f_call, Block::new(1), Block::new(2), Block::new(3)), 4);
    }

    #[test]
    fn skips_header_with_unreachable_extra_predecessor() {
        // Regression for Bug #1: an unreachable block jumping to the loop header must block
        // promotion so header block-param arity never desynchronizes from the dead edge.
        let mut module = Module::new();
        let sig = Signature {
            params: vec![AbiParam::new(Type::I64)],
            returns: vec![AbiParam::new(Type::I64)],
            ..Default::default()
        };
        let fid = module.declare_func("dead_pred_loop", sig.clone(), Linkage::Export);

        let mut f = Function { name: "dead_pred_loop".into(), sig, ..Default::default() };
        f.noalias_args = vec![0];
        f.deref_args = vec![(0, 64)];

        let entry = f.append_block();
        let p0 = f.append_block_param(entry, Type::I64);
        let head = f.append_block();
        let latch = f.append_block();
        let exit = f.append_block();
        let dead = f.append_block();

        let c0 = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 0 }, &[Type::I64]);
        let c1 = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 1 }, &[Type::I64]);
        f.append_inst(entry, c0);
        f.append_inst(entry, c1);
        let j_head = f.make_inst(
            InstData::Jump { dest: BlockCall { block: head, args: ValueList::EMPTY } },
            &[],
        );
        f.append_inst(entry, j_head);

        let l_n = f.make_inst(
            InstData::Load { ty: Type::I64, flags: MemFlags::trusted(), addr: p0, offset: 0 },
            &[Type::I64],
        );
        f.append_inst(head, l_n);
        let cond = f.make_inst(
            InstData::Icmp { cc: IntCC::Eq, args: [f.first_result(l_n), f.first_result(c0)] },
            &[Type::I8],
        );
        f.append_inst(head, cond);
        let br = f.make_inst(
            InstData::Brif {
                cond: f.first_result(cond),
                then_dest: BlockCall { block: exit, args: ValueList::EMPTY },
                else_dest: BlockCall { block: latch, args: ValueList::EMPTY },
            },
            &[],
        );
        f.append_inst(head, br);

        let next = f.make_inst(
            InstData::Binary {
                op: BinaryOp::Isub,
                args: [f.first_result(l_n), f.first_result(c1)],
            },
            &[Type::I64],
        );
        f.append_inst(latch, next);
        let st = f.make_inst(
            InstData::Store {
                flags: MemFlags::trusted(),
                value: f.first_result(next),
                addr: p0,
                offset: 0,
            },
            &[],
        );
        f.append_inst(latch, st);
        let j_back = f.make_inst(
            InstData::Jump { dest: BlockCall { block: head, args: ValueList::EMPTY } },
            &[],
        );
        f.append_inst(latch, j_back);

        let ret_args = f.make_list(&[f.first_result(c0)]);
        let ret = f.make_inst(InstData::Return { args: ret_args }, &[]);
        f.append_inst(exit, ret);

        // Unreachable block with a live CFG edge into `head`.
        let j_dead = f.make_inst(
            InstData::Jump { dest: BlockCall { block: head, args: ValueList::EMPTY } },
            &[],
        );
        f.append_inst(dead, j_dead);

        module.bodies[fid.index()] = Some(f);
        verify::verify_module(&module).unwrap();

        let mut writable_map = FxHashMap::default();
        writable_map.insert(fid, 1u32);
        promote_writable_loop_slots(&mut module, &writable_map);
        verify::verify_module(&module).unwrap();

        let f_after = module.bodies[fid.index()].as_ref().unwrap();
        assert!(f_after.block_params(head).is_empty(), "must not promote with unreachable pred");
    }

    #[test]
    fn preheader_forwarding_respects_overlapping_store_clobber() {
        // An overlapping I32 store at offset 4 after an I64 store at offset 0 must inhibit
        // forwarding and fall back to emitting a preheader load.
        let mut module = Module::new();
        let sig = Signature {
            params: vec![AbiParam::new(Type::I64)],
            returns: vec![AbiParam::new(Type::I64)],
            ..Default::default()
        };
        let fid = module.declare_func("overlap_ph", sig.clone(), Linkage::Export);

        let mut f = Function { name: "overlap_ph".into(), sig, ..Default::default() };
        f.noalias_args = vec![0];
        f.deref_args = vec![(0, 64)];

        let entry = f.append_block();
        let p0 = f.append_block_param(entry, Type::I64);
        let head = f.append_block();
        let latch = f.append_block();
        let exit = f.append_block();

        let c0 = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 0 }, &[Type::I64]);
        let c1 = f.make_inst(InstData::Iconst { ty: Type::I64, imm: 1 }, &[Type::I64]);
        let c_hi = f.make_inst(InstData::Iconst { ty: Type::I32, imm: 7 }, &[Type::I32]);
        f.append_inst(entry, c0);
        f.append_inst(entry, c1);
        f.append_inst(entry, c_hi);

        let st_full = f.make_inst(
            InstData::Store {
                flags: MemFlags::trusted(),
                value: f.first_result(c1),
                addr: p0,
                offset: 0,
            },
            &[],
        );
        f.append_inst(entry, st_full);
        let st_half = f.make_inst(
            InstData::Store {
                flags: MemFlags::trusted(),
                value: f.first_result(c_hi),
                addr: p0,
                offset: 4,
            },
            &[],
        );
        f.append_inst(entry, st_half);
        let j_head = f.make_inst(
            InstData::Jump { dest: BlockCall { block: head, args: ValueList::EMPTY } },
            &[],
        );
        f.append_inst(entry, j_head);

        let l_n = f.make_inst(
            InstData::Load { ty: Type::I64, flags: MemFlags::trusted(), addr: p0, offset: 0 },
            &[Type::I64],
        );
        f.append_inst(head, l_n);
        let cond = f.make_inst(
            InstData::Icmp { cc: IntCC::Eq, args: [f.first_result(l_n), f.first_result(c0)] },
            &[Type::I8],
        );
        f.append_inst(head, cond);
        let br = f.make_inst(
            InstData::Brif {
                cond: f.first_result(cond),
                then_dest: BlockCall { block: exit, args: ValueList::EMPTY },
                else_dest: BlockCall { block: latch, args: ValueList::EMPTY },
            },
            &[],
        );
        f.append_inst(head, br);

        let next = f.make_inst(
            InstData::Binary {
                op: BinaryOp::Isub,
                args: [f.first_result(l_n), f.first_result(c1)],
            },
            &[Type::I64],
        );
        f.append_inst(latch, next);
        let st = f.make_inst(
            InstData::Store {
                flags: MemFlags::trusted(),
                value: f.first_result(next),
                addr: p0,
                offset: 0,
            },
            &[],
        );
        f.append_inst(latch, st);
        let j_back = f.make_inst(
            InstData::Jump { dest: BlockCall { block: head, args: ValueList::EMPTY } },
            &[],
        );
        f.append_inst(latch, j_back);

        let ret_args = f.make_list(&[f.first_result(l_n)]);
        let ret = f.make_inst(InstData::Return { args: ret_args }, &[]);
        f.append_inst(exit, ret);

        module.bodies[fid.index()] = Some(f);
        verify::verify_module(&module).unwrap();

        let mut writable_map = FxHashMap::default();
        writable_map.insert(fid, 1u32);
        promote_writable_loop_slots(&mut module, &writable_map);
        verify::verify_module(&module).unwrap();

        let f_after = module.bodies[fid.index()].as_ref().unwrap();
        assert_eq!(f_after.block_params(head).len(), 1);
        let ph_loads = f_after
            .block_insts(entry)
            .iter()
            .filter(|&&i| matches!(f_after.inst(i), InstData::Load { offset: 0, .. }))
            .count();
        assert_eq!(ph_loads, 1, "overlapping store at +4 must prevent forwarding stale I64 at +0");
    }
}
