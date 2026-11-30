/**
 * ops.ts — the opcode table. One entry per instruction, holding ALL of its
 * timing logic.
 *
 * When a warp issues an instruction, the SM:
 *   1. checks that its source registers are ready (the scoreboard),
 *   2. checks that the functional unit it needs is free (`unit`),
 *   3. asks the opcode for any extra condition (`ready`),
 *   4. calls `execute`, which decides how long the unit stays busy and
 *      when the destination register becomes ready.
 *
 * Each region between `#region` and `#endregion` is shown verbatim in the
 * lab's Op codes tab, so this file *is* the documentation.
 */
import type { Feature, LaneFn, OpStmt, Reg } from './isa';
import type { GPUConfig } from './config';
import { bankConflicts, coalesce, type Cache, type MemorySystem } from './memory';
import type { StallReason, Stats } from './sm';

export type Unit = 'alu' | 'sfu' | 'tensor' | 'lsu';
export type Blocker = { reason: StallReason; wake: number };
export type OpName = OpStmt['op'];
type Of<O extends OpName> = Extract<OpStmt, { op: O }>;

/** Everything an opcode is allowed to see and change. */
export interface OpEnv {
  cycle: number;
  cfg: GPUConfig;
  /** active lanes of the issuing path */
  lanes: number[];
  /** warpSize / simdWidth: how many clocks the SIMD needs for one warp (active lanes only, with lane compaction) */
  passes: number;
  /** evaluate a per-thread function for every active lane */
  perLane<T>(fn: LaneFn<T>): T[];
  /** evaluate a per-thread function for the first active lane only */
  firstLane<T>(fn: LaneFn<T>): T;
  setReg(r: Reg | undefined, readyAt: number, fromMemory: boolean): void;
  /** keep a functional unit busy for `cycles` from now */
  occupy(unit: Unit, cycles: number): void;
  mem: MemorySystem;
  l1: Cache | null;
  lineBytes: number;
  stats: Stats;
  asyncDone(stage: number): number;
  setAsyncDone(stage: number, cycle: number): void;
  arriveAtBarrier(): void;
  /** record a detail for the trace view */
  note(key: string, value: string | number): void;
}

export interface OpcodeDef<O extends OpName = OpName> {
  op: O;
  group: 'Arithmetic' | 'Global memory' | 'Shared memory' | 'Async copy' | 'Synchronization';
  unit: Unit | 'none';
  summary: string;
  requires?: Feature;
  ready?(s: Of<O>, env: OpEnv): Blocker | null;
  execute(s: Of<O>, env: OpEnv): void;
}

// #region alu
export const ALU: OpcodeDef<'alu'> = {
  op: 'alu', group: 'Arithmetic', unit: 'alu',
  summary: 'Integer, logic or simple floating-point op. Pipelined: a new one can issue every pass (every second pass where integer lanes are half rate), and the result is ready a few cycles later.',
  execute(s, env) {
    env.occupy('alu', env.cfg.sm.intPasses * env.passes);
    env.setReg(s.dst, env.cycle + env.cfg.sm.aluLatency + env.passes - 1, false);
  },
};
// #endregion

// #region fma
export const FMA: OpcodeDef<'fma'> = {
  op: 'fma', group: 'Arithmetic', unit: 'alu',
  summary: 'Fused multiply-add, d = a × b + c, on the FP32 pipe. It is the workhorse of scalar matrix math.',
  execute(s, env) {
    env.occupy('alu', env.passes);
    env.setReg(s.dst, env.cycle + env.cfg.sm.aluLatency + env.passes - 1, false);
  },
};
// #endregion

// #region sfu
export const SFU: OpcodeDef<'sfu'> = {
  op: 'sfu', group: 'Arithmetic', unit: 'sfu',
  summary: 'Special-function unit: sin, cos, exp, log, rsqrt. It has only a fraction of the ALU\'s lanes, so one warp occupies it for several passes (4 by default, 8 on the RTX 3080 preset), and the latency is long.',
  execute(s, env) {
    env.occupy('sfu', env.cfg.sm.sfuPasses * env.passes); // e.g. 4 passes = 8 SFU lanes for a 32-lane warp
    env.setReg(s.dst, env.cycle + env.cfg.sm.sfuLatency, false);
  },
};
// #endregion

// #region mma
export const MMA: OpcodeDef<'mma'> = {
  op: 'mma', group: 'Arithmetic', unit: 'tensor', requires: 'tensor',
  summary: 'Warp-wide matrix multiply-accumulate (m16n8k16 = 2,048 multiply-adds) on a tensor core. One instruction replaces 64 FMAs per thread.',
  execute(s, env) {
    const t = env.cfg.sm.tensor!.mmaCycles;
    env.occupy('tensor', t);
    env.setReg(s.dst, env.cycle + t + 2, false);
    env.note('FMAs', 16 * 8 * 16);
  },
};
// #endregion

// #region ld.global
export const LD_GLOBAL: OpcodeDef<'ld.global'> = {
  op: 'ld.global', group: 'Global memory', unit: 'lsu',
  summary: 'Load from device memory. The 32 lane addresses are coalesced into sectors; each sector is looked up in L1, then L2, then DRAM. The destination is ready when the slowest sector arrives.',
  execute(s, env) {
    const bytes = s.bytes ?? 4;
    const addrs = env.perLane(s.addr);
    const { sectors, lines } = coalesce(addrs, bytes, env.cfg.sm.sectorBytes, env.lineBytes);
    env.stats.globalRequestedBytes += addrs.length * bytes;
    env.stats.globalSectorBytes += sectors.length * env.cfg.sm.sectorBytes;
    env.occupy('lsu', lines); // one cache-tag lookup per line, one line per cycle
    let done = env.cycle;
    const from = { L1: 0, L2: 0, DRAM: 0 };
    for (const sec of sectors) {
      done = Math.max(done, env.mem.load(env.cycle, sec, env.l1));
      from[env.mem.lastLevel]++;
    }
    env.setReg(s.dst, done, true);
    env.note('sectors', sectors.length);
    env.note('served by', `L1 ${from.L1} · L2 ${from.L2} · DRAM ${from.DRAM}`);
  },
};
// #endregion

// #region st.global
export const ST_GLOBAL: OpcodeDef<'st.global'> = {
  op: 'st.global', group: 'Global memory', unit: 'lsu',
  summary: 'Store to device memory. Coalesced the same way as a load, then written through to L2. The warp doesn\'t wait for it, but it still uses LSU cycles and memory bandwidth.',
  execute(s, env) {
    const bytes = s.bytes ?? 4;
    const addrs = env.perLane(s.addr);
    const { sectors, lines } = coalesce(addrs, bytes, env.cfg.sm.sectorBytes, env.lineBytes);
    env.stats.globalRequestedBytes += addrs.length * bytes;
    env.stats.globalSectorBytes += sectors.length * env.cfg.sm.sectorBytes;
    env.occupy('lsu', lines);
    for (const sec of sectors) env.mem.store(env.cycle, sec);
    env.note('sectors', sectors.length);
  },
};
// #endregion

// #region ld.shared
export const LD_SHARED: OpcodeDef<'ld.shared'> = {
  op: 'ld.shared', group: 'Shared memory', unit: 'lsu',
  summary: 'Load from on-chip shared memory. It is split into banks that each serve one word per cycle; lanes that hit different words in the same bank are serialized.',
  execute(s, env) {
    const { cycles, ideal } = bankConflicts(env.perLane(s.addr), env.cfg.sm.sharedBanks, s.bytes ?? 4);
    env.stats.sharedAccesses++;
    env.stats.bankConflictCycles += cycles - ideal;
    env.occupy('lsu', cycles);
    env.setReg(s.dst, env.cycle + env.cfg.sm.sharedLatency + cycles - 1, true);
    env.note('bank cycles', `${cycles} (ideal ${ideal})`);
  },
};
// #endregion

// #region st.shared
export const ST_SHARED: OpcodeDef<'st.shared'> = {
  op: 'st.shared', group: 'Shared memory', unit: 'lsu',
  summary: 'Store to shared memory. The bank rules are the same as for ld.shared, but nothing waits on a result.',
  execute(s, env) {
    const { cycles, ideal } = bankConflicts(env.perLane(s.addr), env.cfg.sm.sharedBanks, s.bytes ?? 4);
    env.stats.sharedAccesses++;
    env.stats.bankConflictCycles += cycles - ideal;
    env.occupy('lsu', cycles);
    env.note('bank cycles', `${cycles} (ideal ${ideal})`);
  },
};
// #endregion

// #region cp.async
export const CP_ASYNC: OpcodeDef<'cp.async'> = {
  op: 'cp.async', group: 'Async copy', unit: 'lsu', requires: 'asyncCopy',
  summary: 'Ampere: each thread copies global → shared directly, bypassing registers and L1. The warp keeps going; completion is recorded against a stage number.',
  execute(s, env) {
    const bytes = s.bytes ?? 16;
    const addrs = env.perLane(s.addr);
    const { sectors, lines } = coalesce(addrs, bytes, env.cfg.sm.sectorBytes, env.lineBytes);
    env.stats.globalRequestedBytes += addrs.length * bytes;
    env.stats.globalSectorBytes += sectors.length * env.cfg.sm.sectorBytes;
    env.occupy('lsu', lines);
    let done = env.asyncDone(s.stage);
    for (const sec of sectors) done = Math.max(done, env.mem.load(env.cycle, sec, null) + env.cfg.sm.sharedLatency);
    env.setAsyncDone(s.stage, done);
    env.note('lands at cycle', done);
  },
};
// #endregion

// #region tma.load
export const TMA_LOAD: OpcodeDef<'tma.load'> = {
  op: 'tma.load', group: 'Async copy', unit: 'lsu', requires: 'tma',
  summary: 'Hopper: one thread hands a tile description to the Tensor Memory Accelerator, which copies the whole contiguous block. No per-thread addresses and no registers, and the LSU is busy for one cycle.',
  execute(s, env) {
    const base = env.firstLane(s.addr);
    const { sectors } = coalesce([base], s.bytes, env.cfg.sm.sectorBytes, env.lineBytes);
    env.stats.globalRequestedBytes += s.bytes;
    env.stats.globalSectorBytes += sectors.length * env.cfg.sm.sectorBytes;
    env.occupy('lsu', 1);
    let done = env.asyncDone(s.stage);
    for (const sec of sectors) done = Math.max(done, env.mem.load(env.cycle, sec, null) + env.cfg.sm.sharedLatency);
    env.setAsyncDone(s.stage, done);
    env.note('sectors', sectors.length);
    env.note('lands at cycle', done);
  },
};
// #endregion

// #region async.wait
export const ASYNC_WAIT: OpcodeDef<'async.wait'> = {
  op: 'async.wait', group: 'Async copy', unit: 'none',
  summary: 'Block until every async copy tagged with this stage has landed in shared memory. This is where async copy latency is finally paid, if prefetching didn\'t hide it.',
  ready(s, env) {
    const done = env.asyncDone(s.stage);
    return done > env.cycle ? { reason: 'async', wake: done } : null;
  },
  execute() {},
};
// #endregion

// #region bar
export const BAR: OpcodeDef<'bar'> = {
  op: 'bar', group: 'Synchronization', unit: 'none',
  summary: '__syncthreads(). The warp parks until every warp in its block has arrived, then they are all released together, after the preset\'s barrier latency.',
  execute(_s, env) {
    env.arriveAtBarrier();
  },
};
// #endregion

export const OPCODES: { [O in OpName]: OpcodeDef<O> } = {
  alu: ALU, fma: FMA, sfu: SFU, mma: MMA,
  'ld.global': LD_GLOBAL, 'st.global': ST_GLOBAL,
  'ld.shared': LD_SHARED, 'st.shared': ST_SHARED,
  'cp.async': CP_ASYNC, 'tma.load': TMA_LOAD, 'async.wait': ASYNC_WAIT,
  bar: BAR,
};
