/**
 * divergence.ts — what happens when threads in one warp disagree on a branch.
 *
 * A warp's threads are tracked as a set of *paths*: (pc, active lanes,
 * reconvergence stack). Before any branch there is one path with every lane.
 * A divergent branch splits a path in two; both remember where they should
 * meet again (the reconvergence pc). When siblings reach that point they merge.
 *
 * The two models below share all of that bookkeeping. They differ in ONE
 * decision: which paths the scheduler may issue from.
 *
 *  - SIMT stack (pre-Volta NVIDIA, most GPUs historically): only the most
 *    recently created path runs. The "then" side runs to completion, then the
 *    "else" side, then they merge. If the "then" side stalls on memory, the
 *    "else" lanes sit idle even though they have work.
 *
 *  - Independent Thread Scheduling (Volta and later): every path has its own
 *    pc and the scheduler can interleave them. A stall on one side can be
 *    hidden by the other. This model always takes that chance, so it is a best
 *    case: on the RTX 3080 measured in ground-truth/, real divergent branches
 *    ran one side after the other, as the SIMT stack does. (ITS also makes intra-warp locks deadlock-free,
 *    which a timing model can't show, but it's the original motivation.)
 */
import type { Reg } from './isa';

export interface RegState { readyAt: number; fromMemory: boolean }

export interface Path {
  pc: number;
  lanes: number[];
  /** reconvergence pcs, innermost last */
  stack: number[];
  /** creation order; the SIMT stack always runs the newest path */
  seq: number;
  /** scoreboard: when each register's pending write completes */
  regs: Map<Reg, RegState>;
}

export interface DivergenceModel {
  id: string;
  label: string;
  summary: string;
  /** Which of a warp's paths may issue this cycle? */
  issuable(paths: Path[]): Path[];
}

export const isParked = (p: Path) => p.stack.length > 0 && p.pc === p.stack[p.stack.length - 1];

// #region models
export const SIMT_STACK: DivergenceModel = {
  id: 'simt-stack',
  label: 'SIMT reconvergence stack',
  summary: 'One path at a time; divergent sides are serialized.',
  issuable(paths) {
    let best: Path | null = null;
    for (const p of paths) if (!isParked(p) && (!best || p.seq > best.seq)) best = p;
    return best ? [best] : [];
  },
};

export const INDEPENDENT_THREAD_SCHEDULING: DivergenceModel = {
  id: 'its',
  label: 'Independent thread scheduling',
  summary: 'Every path is schedulable; divergent sides can interleave to hide latency (best case; not seen on a measured RTX 3080).',
  issuable(paths) {
    return paths.filter((p) => !isParked(p));
  },
};

// #endregion

export const DIVERGENCE_MODELS = { 'simt-stack': SIMT_STACK, its: INDEPENDENT_THREAD_SCHEDULING };

// #region splitPath
/** Split a path at a divergent branch. Returns [else, then] (then is newer, so it runs first on a stack). */
export function splitPath(p: Path, taken: number[], notTaken: number[], thenPc: number, elsePc: number, reconvPc: number, nextSeq: () => number): Path[] {
  const stack = [...p.stack, reconvPc];
  const e: Path = { pc: elsePc, lanes: notTaken, stack, seq: nextSeq(), regs: new Map(p.regs) };
  const t: Path = { pc: thenPc, lanes: taken, stack: [...stack], seq: nextSeq(), regs: new Map(p.regs) };
  return [e, t];
}
// #endregion

const isPrefix = (a: number[], b: number[]) => a.length <= b.length && a.every((x, i) => x === b[i]);
const sameStack = (a: number[], b: number[]) => a.length === b.length && isPrefix(a, b);

function merge(a: Path, b: Path): Path {
  const regs = new Map(a.regs);
  for (const [r, s] of b.regs) {
    const cur = regs.get(r);
    if (!cur || s.readyAt > cur.readyAt) regs.set(r, s);
  }
  return { pc: a.pc, lanes: [...a.lanes, ...b.lanes].sort((x, y) => x - y), stack: a.stack, seq: Math.max(a.seq, b.seq), regs };
}

// #region reconcile
/**
 * Merge paths that meet, and pop a reconvergence point once nobody else
 * from that branch is still out there.
 */
export function reconcile(paths: Path[]): Path[] {
  let changed = true;
  while (changed) {
    changed = false;
    outer: for (let i = 0; i < paths.length; i++) {
      for (let j = i + 1; j < paths.length; j++) {
        if (paths[i].pc === paths[j].pc && sameStack(paths[i].stack, paths[j].stack)) {
          paths[i] = merge(paths[i], paths[j]);
          paths.splice(j, 1);
          changed = true;
          break outer;
        }
      }
    }
    if (changed) continue;
    for (const p of paths) {
      if (isParked(p) && !paths.some((q) => q !== p && isPrefix(p.stack, q.stack))) {
        p.stack = p.stack.slice(0, -1);
        changed = true;
        break;
      }
    }
  }
  return paths;
}
// #endregion
