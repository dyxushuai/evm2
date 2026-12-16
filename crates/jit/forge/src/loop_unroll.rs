//! Unroll small, register-only loops that rotate wide stack values on the back edge.

use crate::FxHashMap;
use forge_ir::{
    Block, BlockCall, Function, Inst, InstData, Type, Value, ValueList,
    analysis::{Cfg, DomTree},
};

/// Copy one iteration so register allocation sees both sides of a stack rotation.
pub(crate) fn unroll(func: &mut Function) -> bool {
    if !func.pgo_block_counts.is_empty()
        || !func
            .layout
            .iter()
            .skip(1)
            .any(|&b| (4..=24).contains(&func.block_params(b).len()) && split(func, b).is_some())
    {
        return false;
    }
    let cfg = Cfg::compute(func);
    let dt = DomTree::compute(func, &cfg);
    for &header in &dt.rpo {
        if let Some(plan) = plan_loop(func, &cfg, &dt, header) {
            apply(func, plan);
            return true;
        }
    }
    false
}

struct Plan {
    hot: [Block; 3],
    exits: [Block; 2],
    live: [Vec<Value>; 2],
    users: [Vec<Inst>; 2],
    back: Vec<Value>,
}

fn split(func: &Function, block: Block) -> Option<(Block, Block)> {
    let InstData::Brif { then_dest, else_dest, .. } = *func.inst(func.terminator(block)?) else {
        return None;
    };
    if !then_dest.args.is_empty() || !else_dest.args.is_empty() {
        return None;
    }
    let a = then_dest.block;
    let b = else_dest.block;
    match (func.blocks[a.index()].cold, func.blocks[b.index()].cold) {
        (true, false) => Some((b, a)),
        (false, true) => Some((a, b)),
        _ => None,
    }
}

// These forms have inline operands, so remapping a copy cannot mutate shared value lists.
fn scalar(data: &InstData) -> bool {
    data.is_pure()
        && matches!(
            data,
            InstData::Iconst { .. }
                | InstData::Unary { .. }
                | InstData::Binary { .. }
                | InstData::Overflow { .. }
                | InstData::Icmp { .. }
                | InstData::Select { .. }
        )
}

fn plan_loop(func: &Function, cfg: &Cfg, dt: &DomTree, header: Block) -> Option<Plan> {
    let params = func.block_params(header);
    if !(4..=24).contains(&params.len())
        || func.blocks[header.index()].cold
        || params.iter().any(|&v| func.value_type(v) != Type::I64)
        || cfg.preds(header).len() != 2
    {
        return None;
    }
    let (test, first) = split(func, header)?;
    let (latch, second) = split(func, test)?;
    let hot = [header, test, latch];
    let exits = [first, second];
    let InstData::Jump { dest } = *func.inst(func.terminator(latch)?) else { return None };
    if dest.block != header
        || header == func.entry_block()?
        || cfg.preds(test) != [header]
        || cfg.preds(latch) != [test]
        || cfg.preds(first) != [header]
        || cfg.preds(second) != [test]
        || !dt.dominates(header, latch)
        || !func.block_params(test).is_empty()
        || !func.block_params(latch).is_empty()
        || hot.iter().map(|&b| func.block_insts(b).len()).sum::<usize>() > 80
    {
        return None;
    }
    let back = func.list(dest.args);
    if back.len() != params.len()
        || back.iter().zip(params).filter(|(v, p)| v != p && params.contains(v)).count() < 4
    {
        return None;
    }
    let mut defs = FxHashMap::default();
    for block in hot {
        for &v in func.block_params(block) {
            defs.insert(v, block);
        }
        let term = func.terminator(block)?;
        for &inst in func.block_insts(block) {
            // Stack promotion normally resolves aliases. A stale reference would
            // otherwise keep a first-iteration operand in the second iteration.
            if func.inst_args(inst).iter().any(|&v| func.resolve(v) != v)
                || (inst != term && !scalar(func.inst(inst)))
            {
                return None;
            }
            for v in func.inst_results(inst) {
                defs.insert(v, block);
            }
        }
    }

    // Only remap uses dominated by one exclusive exit. A shared tail would
    // need a further phi, and a non-header definition might not reach both exits.
    let mut live = [Vec::new(), Vec::new()];
    let mut users = [Vec::new(), Vec::new()];
    for (block, inst) in func.layout_insts() {
        if hot.contains(&block) {
            continue;
        }
        for v in func.inst_args(inst) {
            if let Some(&def) = defs.get(&func.resolve(v)) {
                if def != header
                    || !dt.is_reachable(block)
                    || !(scalar(func.inst(inst))
                        || matches!(func.inst(inst), InstData::Store { .. }))
                {
                    return None;
                }
                let i = exits.iter().position(|&exit| dt.dominates(exit, block))?;
                if !live[i].contains(&v) {
                    live[i].push(v);
                }
                if users[i].last() != Some(&inst) {
                    users[i].push(inst);
                }
            }
        }
    }
    Some(Plan { hot, exits, live, users, back: back.to_vec() })
}

fn apply(func: &mut Function, plan: Plan) {
    let [header, _, latch] = plan.hot;
    let copies = plan.hot.map(|_| func.append_block());
    if let Some(i) = func.emit_order.iter().position(|&b| b == latch) {
        func.emit_order.splice(i + 1..i + 1, copies);
    }
    let mut map = FxHashMap::default();
    for (&param, &arg) in func.block_params(header).iter().zip(&plan.back) {
        map.insert(param, arg);
    }
    for (block, copy) in plan.hot.into_iter().zip(copies) {
        let insts = func.block_insts(block).to_vec();
        for &inst in &insts[..insts.len() - 1] {
            let types = func.inst_results(inst).map(|v| func.value_type(v)).collect::<Vec<_>>();
            let new = func.make_inst(*func.inst(inst), &types);
            func.map_args(new, |v| map.get(&v).copied().unwrap_or(v));
            func.copy_loc(inst, new);
            func.append_inst(copy, new);
            map.extend(func.inst_results(inst).zip(func.inst_results(new)));
        }
    }
    for i in 0..2 {
        let exit = plan.exits[i];
        let mut replacements = FxHashMap::default();
        for &v in &plan.live[i] {
            let param = func.append_block_param(exit, func.value_type(v));
            replacements.insert(v, param);
        }
        for &inst in &plan.users[i] {
            func.map_args(inst, |v| replacements.get(&v).copied().unwrap_or(v));
        }
        let term = func.terminator(plan.hot[i]).unwrap();
        let mut data = *func.inst(term);
        let args = func.make_list(&plan.live[i]);
        func.for_each_dest_mut(term, |dest| {
            if dest.block == exit {
                dest.args = args;
            }
        });
        let args = plan.live[i].iter().map(|&v| map[&func.resolve(v)]).collect::<Vec<_>>();
        let leave = func.block_call(exit, &args);
        let next = BlockCall { block: copies[i + 1], args: ValueList::EMPTY };
        if let InstData::Brif { cond, then_dest, else_dest } = &mut data {
            *cond = map.get(cond).copied().unwrap_or(*cond);
            for dest in [then_dest, else_dest] {
                *dest = if dest.block == exit { leave } else { next };
            }
        }
        let branch = func.make_inst(data, &[]);
        func.copy_loc(term, branch);
        func.append_inst(copies[i], branch);
    }
    let args = plan.back.iter().map(|v| map.get(v).copied().unwrap_or(*v)).collect::<Vec<_>>();
    let dest = func.block_call(header, &args);
    let jump = func.make_inst(InstData::Jump { dest }, &[]);
    let original = func.terminator(latch).unwrap();
    func.copy_loc(original, jump);
    func.append_inst(copies[2], jump);
    *func.inst_mut(original) =
        InstData::Jump { dest: BlockCall { block: copies[0], args: ValueList::EMPTY } };
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{parse::parse_module, print::module_to_string, verify::verify_module};

    const ROTATE: &str = r#"
func @rotate(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  jump block1(v0, v1, v2, v3, v0, v1, v3, v2, v1, v0)
block1(v4: i64, v5: i64, v6: i64, v7: i64, v8: i64, v9: i64, v10: i64, v11: i64, v12: i64, v13: i64):
  v14 = isub v4, v3
  v15 = icmp eq v4, v2
  brif v15, block4, block2
block2:
  v16 = icmp ne v5, v2
  brif v16, block3, block5
block3:
  v17 = isub v5, v3
  v18, v19 = uadd_overflow v6, v10
  v20 = uext.i64 v19
  v21 = iadd v7, v11
  v22 = iadd v8, v12
  v23 = iadd v9, v13
  v24 = iadd v21, v20
  jump block1(v14, v17, v10, v11, v12, v13, v18, v24, v22, v23)
block4: cold
  v25 = iadd v14, v6
  return v25
block5: cold
  v26 = isub v10, v4
  return v26
}
"#;

    #[test]
    fn both_exits_receive_the_correct_iteration() {
        let mut module = parse_module(ROTATE).unwrap();
        verify_module(&module).unwrap();
        let f = module.bodies[0].as_mut().unwrap();
        let [_, head, test, latch, first, second] = f.layout[..] else { unreachable!() };
        let params = f.block_params(head).to_vec();
        let InstData::Jump { dest } = *f.inst(f.terminator(latch).unwrap()) else { unreachable!() };
        let back = f.list(dest.args).to_vec();
        assert!(unroll(f));
        let copy = f.successors(latch)[0];
        let next = f.successors(copy)[1];
        let args = |block| {
            let InstData::Brif { then_dest, else_dest, .. } = *f.inst(f.terminator(block).unwrap())
            else {
                unreachable!()
            };
            let exit = if then_dest.block == first { then_dest } else { else_dest };
            f.list(exit.args).to_vec()
        };
        assert_eq!(args(head), [f.first_result(f.block_insts(head)[0]), params[2]]);
        assert_eq!(args(copy), [f.first_result(f.block_insts(copy)[0]), back[2]]);
        assert_eq!(args(test), [params[6], params[0]]);
        assert_eq!(args(next), [back[6], back[0]]);
        for exit in [first, second] {
            assert_eq!(f.inst_args(f.block_insts(exit)[0]).as_slice(), f.block_params(exit));
        }
        assert!(!unroll(f));
        verify_module(&module).unwrap();
    }

    #[test]
    fn unsuitable_loops_are_left_intact() {
        for src in [
            ROTATE.replace("v17, v10, v11, v12, v13,", "v17, v6, v7, v8, v9,"),
            ROTATE.replace("block3:", "block3:\n  store v5, v0"),
            ROTATE.replace("block5: cold", "block5:"),
            ROTATE.replace("isub v10, v4", "isub v10, v4\n  store v16, v0"),
            ROTATE.replace("return v25", "jump block6").replace(
                "return v26",
                "jump block6\nblock6: cold\n  v27 = iadd v6, v7\n  return v27",
            ),
        ] {
            let mut module = parse_module(&src).unwrap();
            verify_module(&module).unwrap();
            let before = module_to_string(&module);
            assert!(!unroll(module.bodies[0].as_mut().unwrap()));
            assert_eq!(module_to_string(&module), before);
        }
    }
}
