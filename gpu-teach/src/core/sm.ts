/**
 * sm.ts — one Streaming Multiprocessor, simulated cycle by cycle.
 *
 * Each cycle, every warp scheduler on the SM tries to issue one instruction:
 *   1. ask the scheduling policy for an order over its warps,
 *   2. ask the divergence model which of each warp's paths may run,
 *   3. issue the first instruction whose operands are ready and whose
 *      functional unit is free.
 * What each instruction *does* lives in ops.ts; this file is the machinery
 * around it. If nothing can issue, we record *why*: that stall breakdown is
 * the most useful thing a GPU profiler tells you.
 */
import type { GPUConfig } from './config';
import type { Instr, Kernel, OpStmt, Reg, ThreadCtx } from './isa';
import { Cache, MemorySystem } from './memory';
import { reconcile, splitPath, type DivergenceModel, type Path } from './divergence';
import type { WarpSchedulerPolicy } from './scheduler';
import { OPCODES, type Blocker, type OpEnv, type Unit } from './ops';

/** SIMD passes for one instruction: the whole warp, or only active lanes with compaction. */
export function passesFor(cfg: GPUConfig, activeLanes: number): number {
  const lanes = cfg.sm.compaction ? activeLanes : cfg.sm.warpSize;
  return Math.max(1, Math.ceil(lanes / cfg.sm.simdWidth));
}

export type StallReason = 'memory' | 'async' | 'dependency' | 'pipe' | 'barrier' | 'idle';
/** When several warps are blocked for different reasons, report the first in this list. */
export const STALL_ORDER: StallReason[] = ['memory', 'async', 'dependency', 'pipe', 'barrier', 'idle'];

export interface Stats {
  issued: number;
  activeLanes: number;
  stalls: Record<StallReason, number>;
  globalRequestedBytes: number;
  globalSectorBytes: number;
  sharedAccesses: number;
  bankConflictCycles: number;
}

export const emptyStats = (): Stats => ({
  issued: 0, activeLanes: 0,
  stalls: { memory: 0, async: 0, dependency: 0, pipe: 0, barrier: 0, idle: 0 },
  globalRequestedBytes: 0, globalSectorBytes: 0, sharedAccesses: 0, bankConflictCycles: 0,
});

/** One issued instruction, as recorded for the trace view. */
export interface TraceEvent {
  cycle: number;
  sm: number;
  block: number;
  warp: number;
  pc: number;
  text: string;
  lanes: number[];
  unit: Unit | 'none';
  /** cycle the unit is free again */
  busyUntil: number;
  /** cycle the destination register is ready, if any */
  readyAt?: number;
  notes: Record<string, string | number>;
}

export interface SimContext {
  cfg: GPUConfig;
  kernel: Kernel;
  program: Instr[];
  mem: MemorySystem;
  stats: Stats;
  divergence: DivergenceModel;
  policy: WarpSchedulerPolicy;
  trace?: TraceEvent[];
}

interface Block { id: number; warps: Warp[]; live: number; arrived: number; /** barrier release time, while one is pending */ releaseAt: number; asyncDone: Map<number, number> }
interface Warp { indexInBlock: number; block: Block; sched: number; paths: Path[]; atBarrier: boolean; done: boolean; seq: number }

const srcsOf = (s: OpStmt): Reg[] => ('src' in s && s.src) || [];
const dstOf = (s: OpStmt): Reg | undefined => ('dst' in s ? s.dst : undefined);

/** Human-readable form of an instruction, e.g. "fma acc ← acc, a, b". */
export function disasm(ins: Instr): string {
  switch (ins.kind) {
    case 'exit': return 'exit';
    case 'jump': return `jump → ${ins.target}`;
    case 'branch': return `branch  else → ${ins.elsePc}, reconverge @ ${ins.reconvPc}`;
    case 'op': {
      const s = ins.stmt;
      const d = dstOf(s), src = srcsOf(s);
      const size = 'bytes' in s && s.bytes ? `.b${s.bytes * 8}` : '';
      const stage = 'stage' in s ? ` [stage ${s.stage}]` : '';
      if (s.op.startsWith('st.')) return `${s.op}${size} [addr] ← ${src.join(', ') || '…'}`;
      if ('addr' in s) return `${s.op}${size}${d ? ` ${d} ←` : ''} [addr]${stage}`;
      return `${s.op}${stage}${d ? ` ${d} ←` : ''}${src.length ? ` ${src.join(', ')}` : ''}`;
    }
  }
}

export class SM {
  readonly l1: Cache | null;
  private queues: Warp[][];
  private last: (Warp | null)[];
  private busy: Record<'alu' | 'sfu' | 'tensor', number>[];
  private lsuBusy = 0;
  private blocks: Block[] = [];
  private nextSched = 0;
  /** the stall reason each scheduler had last cycle (used when fast-forwarding) */
  lastReasons: StallReason[];

  constructor(private ctx: SimContext, readonly id: number) {
    const n = ctx.cfg.sm.schedulers;
    this.queues = Array.from({ length: n }, () => []);
    this.last = Array(n).fill(null);
    this.busy = Array.from({ length: n }, () => ({ alu: 0, sfu: 0, tensor: 0 }));
    this.lastReasons = Array(n).fill('idle');
    this.l1 = ctx.cfg.sm.l1 ? new Cache(ctx.cfg.sm.l1, ctx.cfg.sm.sectorBytes) : null;
  }

  get residentBlocks() { return this.blocks.length; }

  launch(blockId: number) {
    const { warpSize } = this.ctx.cfg.sm;
    const { blockDim } = this.ctx.kernel;
    const nWarps = Math.ceil(blockDim / warpSize);
    const block: Block = { id: blockId, warps: [], live: nWarps, arrived: 0, releaseAt: Infinity, asyncDone: new Map() };
    for (let w = 0; w < nWarps; w++) {
      const lanes: number[] = [];
      for (let l = 0; l < warpSize; l++) if (w * warpSize + l < blockDim) lanes.push(l);
      const warp: Warp = {
        indexInBlock: w, block, sched: this.nextSched++ % this.queues.length,
        paths: [{ pc: 0, lanes, stack: [], seq: 0, regs: new Map() }],
        atBarrier: false, done: false, seq: 0,
      };
      block.warps.push(warp);
      this.queues[warp.sched].push(warp);
    }
    this.blocks.push(block);
  }

  /** Advance one cycle. Returns issued count, the earliest cycle anything could change, and blocks finished. */
  step(cycle: number): { issued: number; wake: number; finished: number } {
    let issued = 0, wake = Infinity, finished = 0;
    const { divergence, policy, program, stats } = this.ctx;

    for (let s = 0; s < this.queues.length; s++) {
      const q = this.queues[s];
      let worst: StallReason = 'idle';
      const note = (b: Blocker) => {
        if (STALL_ORDER.indexOf(b.reason) < STALL_ORDER.indexOf(worst)) worst = b.reason;
        if (b.wake < wake) wake = b.wake;
      };
      let did = false;
      for (const w of policy.order(q, this.last[s])) {
        if (w.atBarrier) {
          if (cycle < w.block.releaseAt) { note({ reason: 'barrier', wake: w.block.releaseAt }); continue; }
          this.release(w.block);
        }
        for (const p of divergence.issuable(w.paths)) {
          const ins = program[p.pc];
          const blocker = this.check(ins, p, w, s, cycle);
          if (blocker) { note(blocker); continue; }
          finished += this.execute(ins, p, w, s, cycle);
          did = true;
          break;
        }
        if (did) { this.last[s] = w; break; }
      }
      if (did) issued++;
      else stats.stalls[worst]++;
      this.lastReasons[s] = did ? 'idle' : worst;
    }
    return { issued, wake, finished };
  }

  private busyUntil(unit: Unit, s: number) { return unit === 'lsu' ? this.lsuBusy : this.busy[s][unit]; }

  // #region check
  /** Can this path issue its next instruction right now? null = yes. */
  private check(ins: Instr, p: Path, w: Warp, s: number, cycle: number): Blocker | null {
    // Control flow (branch / jump / exit) only needs the ALU.
    if (ins.kind !== 'op') return this.busy[s].alu > cycle ? { reason: 'pipe', wake: this.busy[s].alu } : null;
    const st = ins.stmt;
    // 1. Scoreboard: are the operands (and the destination) free of pending writes?
    const dst = dstOf(st);
    for (const r of dst ? [...srcsOf(st), dst] : srcsOf(st)) {
      const rs = p.regs.get(r);
      if (rs && rs.readyAt > cycle) return { reason: rs.fromMemory ? 'memory' : 'dependency', wake: rs.readyAt };
    }
    // 2. Is the functional unit free?
    const def = OPCODES[st.op];
    if (def.unit !== 'none') {
      const until = this.busyUntil(def.unit, s);
      if (until > cycle) return { reason: 'pipe', wake: until };
    }
    // 3. Anything opcode-specific (async.wait)?
    return def.ready ? (def.ready as (s: OpStmt, e: OpEnv) => Blocker | null)(st, this.env(st, ins.loops, p, w, s, cycle)) : null;
  }
  // #endregion

  private ctxFor(w: Warp, lane: number, loops: number[]): ThreadCtx {
    const { warpSize } = this.ctx.cfg.sm;
    const { blockDim, gridDim } = this.ctx.kernel;
    const tid = w.indexInBlock * warpSize + lane;
    return { tid, lane, warp: w.indexInBlock, block: w.block.id, blockDim, gridDim, gtid: w.block.id * blockDim + tid, i: loops.length ? loops[loops.length - 1] : 0, loops };
  }

  /** Build the window through which an opcode sees the machine. */
  private env(_st: OpStmt, loops: number[], p: Path, w: Warp, s: number, cycle: number, ev?: TraceEvent): OpEnv {
    const { cfg, mem, stats } = this.ctx;
    return {
      cycle, cfg, lanes: p.lanes, passes: passesFor(cfg, p.lanes.length),
      perLane: (fn) => p.lanes.map((l) => fn(this.ctxFor(w, l, loops))),
      firstLane: (fn) => fn(this.ctxFor(w, p.lanes[0], loops)),
      setReg: (r, readyAt, fromMemory) => { if (r) { p.regs.set(r, { readyAt, fromMemory }); if (ev) ev.readyAt = readyAt; } },
      occupy: (unit, cycles) => {
        if (unit === 'lsu') this.lsuBusy = cycle + cycles; else this.busy[s][unit] = cycle + cycles;
        if (ev) ev.busyUntil = cycle + cycles;
      },
      mem, l1: this.l1, lineBytes: cfg.sm.l1?.lineBytes ?? cfg.l2.lineBytes, stats,
      asyncDone: (stage) => w.block.asyncDone.get(stage) ?? 0,
      setAsyncDone: (stage, t) => { w.block.asyncDone.set(stage, t); },
      arriveAtBarrier: () => this.arrive(w, cycle),
      note: (k, v) => { if (ev) ev.notes[k] = v; },
    };
  }

  /** Issue the instruction. Returns 1 if this finished the warp's block. */
  private execute(ins: Instr, p: Path, w: Warp, s: number, cycle: number): number {
    const { cfg, stats, trace } = this.ctx;
    stats.issued++;
    stats.activeLanes += p.lanes.length;
    const ev: TraceEvent | undefined = trace ? {
      cycle, sm: this.id, block: w.block.id, warp: w.indexInBlock, pc: p.pc, text: disasm(ins), lanes: [...p.lanes],
      unit: ins.kind === 'op' ? OPCODES[ins.stmt.op].unit : 'alu', busyUntil: cycle + 1, notes: {},
    } : undefined;
    if (ev) trace!.push(ev);

    switch (ins.kind) {
      case 'exit':
        w.paths = w.paths.filter((x) => x !== p);
        break;
      case 'jump':
        p.pc = ins.target;
        break;
      // #region branch
      case 'branch': {
        this.busy[s].alu = cycle + passesFor(cfg, p.lanes.length);
        // Evaluate the condition separately for every active lane.
        const taken: number[] = [], notTaken: number[] = [];
        for (const l of p.lanes) (ins.pred(this.ctxFor(w, l, ins.loops)) ? taken : notTaken).push(l);
        if (!notTaken.length) p.pc++;                // everyone agrees: fall into "then"
        else if (!taken.length) p.pc = ins.elsePc;   // everyone agrees: jump to "else"
        else {                                       // disagreement: split the path in two
          const halves = splitPath(p, taken, notTaken, p.pc + 1, ins.elsePc, ins.reconvPc, () => ++w.seq);
          w.paths = w.paths.flatMap((x) => (x === p ? halves : [x]));
        }
        if (ev) { ev.notes.taken = taken.length; ev.notes['not taken'] = notTaken.length; }
        break;
      }
      // #endregion
      case 'op': {
        const def = OPCODES[ins.stmt.op] as { execute(s: OpStmt, e: OpEnv): void };
        def.execute(ins.stmt, this.env(ins.stmt, ins.loops, p, w, s, cycle, ev));
        p.pc++;
        break;
      }
    }

    w.paths = reconcile(w.paths);
    if (ev) ev.notes.paths = w.paths.length;
    return w.paths.length ? 0 : this.retire(w, cycle);
  }

  // #region barrier
  private arrive(w: Warp, cycle: number) {
    w.atBarrier = true;
    w.block.arrived++;
    this.maybeReleaseBarrier(w.block, cycle);
  }

  private maybeReleaseBarrier(b: Block, cycle: number) {
    // Warps that already exited don't count, or the barrier would never open.
    if (b.live > 0 && b.arrived >= b.live) {
      const { base, perWarp } = this.ctx.cfg.sm.barrier;
      const latency = Math.ceil(base + perWarp * b.live);
      if (latency === 0) this.release(b);
      else b.releaseAt = cycle + latency; // step() releases the block once this cycle comes
    }
  }

  private release(b: Block) {
    for (const x of b.warps) x.atBarrier = false;
    b.arrived = 0;
    b.releaseAt = Infinity;
  }
  // #endregion

  private retire(w: Warp, cycle: number): number {
    w.done = true;
    const q = this.queues[w.sched];
    q.splice(q.indexOf(w), 1);
    if (this.last[w.sched] === w) this.last[w.sched] = null;
    const b = w.block;
    b.live--;
    this.maybeReleaseBarrier(b, cycle);
    if (b.live === 0) {
      this.blocks.splice(this.blocks.indexOf(b), 1);
      return 1;
    }
    return 0;
  }
}
