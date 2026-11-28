/**
 * gpu.ts — the top-level simulation loop.
 *
 *   while blocks remain:
 *     hand pending blocks to any SM with room (occupancy decides "room")
 *     step every SM one cycle
 *
 * When nothing at all can issue, we fast-forward to the next cycle where
 * something might change (a load returning, a pipe freeing up). That keeps
 * memory-bound kernels quick to simulate without changing the answer.
 */
import type { GPUConfig } from './config';
import { compile, type Kernel } from './isa';
import { MemorySystem } from './memory';
import { DIVERGENCE_MODELS } from './divergence';
import { SCHEDULER_POLICIES } from './scheduler';
import { occupancy, type Occupancy } from './occupancy';
import { emptyStats, SM, type StallReason, type Stats, type TraceEvent } from './sm';

export interface SimResult {
  gpu: string;
  kernel: string;
  cycles: number;
  microseconds: number;
  issued: number;
  /** warp-instructions per cycle across the whole GPU */
  ipc: number;
  /** issue slots used / issue slots available */
  issueUtilization: number;
  /** average fraction of lanes active per issued instruction */
  simdEfficiency: number;
  /** useful bytes requested / bytes actually moved in sectors */
  coalescingEfficiency: number;
  stalls: Record<StallReason, number>;
  l1HitRate: number | null;
  l2HitRate: number;
  dramBytes: number;
  /** fraction of peak DRAM bandwidth used */
  dramUtilization: number;
  bankConflictCycles: number;
  sharedAccesses: number;
  occupancy: Occupancy;
  /** issue utilization over time, ~100 points */
  timeline: number[];
  stats: Stats;
}

export class UnsupportedKernelError extends Error {}

export function simulate(cfg: GPUConfig, kernel: Kernel, opts: { maxCycles?: number; trace?: TraceEvent[] } = {}): SimResult {
  const missing = (kernel.requires ?? []).filter((f) =>
    f === 'tensor' ? !cfg.sm.tensor : f === 'asyncCopy' ? !cfg.sm.asyncCopy : !cfg.sm.tma);
  if (missing.length) throw new UnsupportedKernelError(`${cfg.name} has no ${missing.join(', ')}`);

  const occ = occupancy(cfg, kernel);
  if (occ.blocksPerSM === 0) throw new UnsupportedKernelError(`a block does not fit on an SM (limited by ${occ.limiter})`);

  const mem = new MemorySystem(cfg);
  const stats = emptyStats();
  const ctx = {
    cfg, kernel, program: compile(kernel.body), mem, stats,
    divergence: DIVERGENCE_MODELS[cfg.sm.divergence],
    policy: SCHEDULER_POLICIES[cfg.sm.policy],
    trace: opts.trace,
  };
  const sms = Array.from({ length: cfg.smCount }, (_, i) => new SM(ctx, i));

  const BIN = 16;
  const bins: number[] = [];
  let next = 0, finished = 0, cycle = 0;
  const maxCycles = opts.maxCycles ?? 5_000_000;

  while (finished < kernel.gridDim && cycle < maxCycles) {
    let dispatched = false;
    for (const sm of sms) {
      while (next < kernel.gridDim && sm.residentBlocks < occ.blocksPerSM) { sm.launch(next++); dispatched = true; }
    }
    let issued = 0, wake = Infinity;
    for (const sm of sms) {
      const r = sm.step(cycle);
      issued += r.issued; finished += r.finished;
      if (r.wake < wake) wake = r.wake;
    }
    const b = Math.floor(cycle / BIN);
    bins[b] = (bins[b] ?? 0) + issued;

    if (!issued && !dispatched && finished < kernel.gridDim && Number.isFinite(wake)) {
      const skip = Math.floor(wake) - cycle - 1;
      if (skip > 0) {
        for (const sm of sms) for (const r of sm.lastReasons) stats.stalls[r] += skip;
        cycle += skip;
      }
    }
    cycle++;
  }

  // The kernel isn't done until queued stores have drained to memory.
  cycle = Math.ceil(Math.max(cycle, Math.min(mem.dram.nextFree, mem.l2Port.nextFree + cfg.l2.latency)));
  const slotsPerCycle = cfg.smCount * cfg.sm.schedulers;
  const totalBins = Math.ceil(cycle / BIN);
  const raw = Array.from({ length: totalBins }, (_, i) => (bins[i] ?? 0) / (BIN * slotsPerCycle));
  const points = Math.min(100, raw.length);
  const timeline = Array.from({ length: points }, (_, i) => {
    const lo = Math.floor((i * raw.length) / points), hi = Math.max(lo + 1, Math.floor(((i + 1) * raw.length) / points));
    let sum = 0; for (let j = lo; j < hi; j++) sum += raw[j];
    return sum / (hi - lo);
  });

  const l1s = sms.map((s) => s.l1).filter((c) => c !== null);
  const l1Hits = l1s.reduce((a, c) => a + c!.hits, 0), l1Total = l1s.reduce((a, c) => a + c!.hits + c!.misses, 0);

  return {
    gpu: cfg.name,
    kernel: kernel.name,
    cycles: cycle,
    microseconds: cycle / (cfg.clockGHz * 1000),
    issued: stats.issued,
    ipc: stats.issued / cycle,
    issueUtilization: stats.issued / (cycle * slotsPerCycle),
    simdEfficiency: stats.issued ? stats.activeLanes / (stats.issued * cfg.sm.warpSize) : 0,
    coalescingEfficiency: stats.globalSectorBytes ? stats.globalRequestedBytes / stats.globalSectorBytes : 1,
    stalls: stats.stalls,
    l1HitRate: l1s.length && l1Total ? l1Hits / l1Total : null,
    l2HitRate: mem.l2.hitRate,
    dramBytes: mem.dram.bytes,
    dramUtilization: Math.min(1, mem.dram.bytes / (cycle * cfg.dram.bytesPerCycle)),
    bankConflictCycles: stats.bankConflictCycles,
    sharedAccesses: stats.sharedAccesses,
    occupancy: occ,
    timeline,
    stats,
  };
}
