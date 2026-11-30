/**
 * groundTruth.tsx — compare the RTX3080 preset with measurements of a real card
 * (../ground-truth/results/rtx3080.json, produced by ../ground-truth/bench.cu).
 *
 * CHECK rows are things the preset was calibrated to: they fail the run if the
 * model drifts. The transpose rows were NOT calibrated to: they test whether the
 * calibrated parts add up on a whole kernel. GAP rows are known mismatches the model doesn't try to fix;
 * they're printed so nobody mistakes them for validated behaviour.
 */
import truth from '../../ground-truth/results/rtx3080.json';
import { cloneConfig } from '../src/core/config';
import { simulate } from '../src/core/gpu';
import { I, type Kernel, type Stmt } from '../src/core/isa';
import { occupancy } from '../src/core/occupancy';
import * as K from '../src/core/kernels';
import { describeGPU } from '../src/dsl/components';
import { RTX3080 } from '../src/dsl/presets';

interface Row { name: string; model: number; real: number; tol: number | null; why?: string }

export function validate(): boolean {
  const gpu = describeGPU(RTX3080);
  const one = cloneConfig(gpu); one.smCount = 1;
  const kernel = (warps: number, body: Stmt[]): Kernel => ({ name: 'probe', gridDim: 1, blockDim: 32 * warps, regsPerThread: 8, smemPerBlock: 0, body });
  const cyc = (warps: number, body: Stmt[]) => simulate(one, kernel(warps, body)).cycles;
  const rep = (n: number, f: (i: number) => Stmt[]) => Array.from({ length: n }, (_, i) => f(i)).flat();

  // Same shapes as bench.cu: one dependent chain for latency, 8 chains × 4 warps for throughput.
  const N = 512;
  const op = (o: 'fma' | 'alu' | 'sfu', d: string): Stmt => I[o](d, d);
  const latency = (o: 'fma' | 'alu' | 'sfu') => cyc(1, rep(N, () => [op(o, 'x')])) / N;
  const rate = (o: 'fma' | 'alu' | 'sfu') => (4 * N * 8) / cyc(4, rep(N, () => rep(8, (i) => [op(o, `x${i}`)])));
  const mmaPer = cyc(4, rep(N, () => rep(4, (i) => [I.mma(`c${i}`, `c${i}`)]))) / (N * 4);
  const mmaLat = cyc(1, rep(N, () => [I.mma('c', 'c')])) / N;
  const barrier = (w: number) => cyc(w, rep(N, () => [I.bar()])) / N;
  const sharedLat = (stride: number) => cyc(1, rep(N, () => [{ op: 'ld.shared', dst: 'p', src: ['p'], addr: (t) => t.lane * stride * 4 }])) / N;
  const sharedPer = (stride: number) => cyc(8, rep(64, () => rep(4, (i) => [I.lds(`p${i}`, (t) => t.lane * stride * 4)]))) / (8 * 64 * 4);

  // Dependent loads over a ring of 128-byte lines; the second half is timed by subtracting a run of half the length.
  const chase = (kb: number, laps: number, n: number) => {
    const run = (m: number) => cyc(1, rep(m, (i) => [{ op: 'ld.global', dst: 'p', src: ['p'], addr: () => (i % (kb * 8)) * 128 }]));
    return (run(laps * n) - run((laps - 1) * n)) / n;
  };
  const strides = (() => { const run = (s: number) => simulate(gpu, K.vectorAdd(s)).cycles; const base = run(1); return (s: number) => run(s) / base; })();

  const chaseBody = (base: number): Stmt[] => rep(100, (i) => [{ op: 'ld.global', dst: 'p', src: ['p'], addr: () => base + i * 4096 }]);
  const diverged = cyc(1, [I.if((t) => t.lane % 2 === 0, chaseBody(0), chaseBody(1 << 27))]) / cyc(1, chaseBody(0));

  const transpose = (pad: 0 | 1) => {
    const W = 32 + pad, row = (t: { tid: number; i: number }) => Math.floor(t.tid / 32) + 8 * (t.i & 3);
    return cyc(8, [I.loop(64, [I.sts((t) => (row(t) * W + (t.tid % 32)) * 4, ['v']), I.bar(), I.lds('w', (t) => ((t.tid % 32) * W + row(t)) * 4), I.alu('v', 'v', 'w'), I.bar()])]);
  };
  const blocks = (threads: number, regs: number) => occupancy(gpu, { ...kernel(1, []), blockDim: threads, regsPerThread: regs }).blocksPerSM;

  const d = truth.divergence.memMemDram, sh = truth.shared, bc = truth.barrierCycles, st = truth.strideSlowdown;
  const scale = (gpu.clockGHz * truth.device.sms) / gpu.smCount; // 4-SM bytes/cycle → whole-card GB/s
  const rows: Row[] = [
    { name: 'fma latency', model: latency('fma'), real: truth.latency.fma, tol: 0.1 },
    { name: 'int latency', model: latency('alu'), real: truth.latency.int, tol: 0.1 },
    { name: 'rsqrt latency', model: latency('sfu'), real: truth.latency.rsqrt, tol: 0.1 },
    { name: 'mma latency (f32 acc)', model: mmaLat, real: truth.latency.mmaF32, tol: 0.1 },
    { name: 'fma per cycle per SM', model: rate('fma'), real: truth.throughput.fmaPerCycle, tol: 0.1 },
    { name: 'int per cycle per SM', model: rate('alu'), real: truth.throughput.intPerCycle, tol: 0.1 },
    { name: 'rsqrt per cycle per SM', model: rate('sfu'), real: truth.throughput.rsqrtPerCycle, tol: 0.1 },
    { name: 'cycles per mma (f32 acc)', model: mmaPer, real: truth.throughput.mmaF32CyclesPerScheduler, tol: 0.1 },
    ...([1, 4, 8, 32] as const).map((w): Row => ({ name: `barrier, ${w} warp${w > 1 ? 's' : ''}`, model: barrier(w), real: bc[w], tol: 0.1 })),
    { name: 'shared load latency', model: sharedLat(1), real: sh.strideLatency[1], tol: 0.1 },
    { name: 'shared, 32-way conflict cyc/load', model: sharedPer(32), real: sh.strideCyclesPerLoad[32], tol: 0.1 },
    { name: 'shared, 33-column cyc/load = 1-col', model: sharedPer(33) / sharedPer(1), real: sh.strideCyclesPerLoad[33] / sh.strideCyclesPerLoad[1], tol: 0.1 },
    { name: 'L1 load latency', model: chase(16, 3, 128), real: truth.loadLatencyByKB[16], tol: 0.1 },
    { name: 'L2 load latency', model: chase(512, 3, 4096), real: truth.loadLatencyByKB[1024], tol: 0.1 },
    { name: 'DRAM load latency', model: cyc(1, chaseBody(0)) / 100, real: truth.dramLatency, tol: 0.1 },
    { name: 'DRAM bandwidth, GB/s', model: gpu.dram.bytesPerCycle * scale, real: truth.bandwidth.dramGBs, tol: 0.1 },
    { name: 'L2 bandwidth, GB/s', model: (gpu.l2.bytesPerCycle ?? 128) * scale, real: truth.bandwidth.l2GBs, tol: 0.1 },
    ...([2, 4, 8, 16] as const).map((s): Row => ({ name: `stride ${s} slowdown`, model: strides(s), real: st[s], tol: 0.15 })),
    { name: 'divergent mem/mem, vs one side', model: diverged, real: d.both / Math.max(d.a, d.b), tol: 0.1 },
    { name: 'blocks/SM, 32 threads', model: blocks(32, 8), real: truth.occupancy[0].blocks, tol: 0 },
    { name: 'blocks/SM, 128 threads', model: blocks(128, 8), real: truth.occupancy[1].blocks, tol: 0 },
    { name: 'shared, no conflict cyc/load', model: sharedPer(1), real: sh.strideCyclesPerLoad[1], tol: null, why: 'real LSU is 16 lanes wide; the model assumes 32' },
    { name: 'shared, 32-way conflict latency', model: sharedLat(32), real: sh.strideLatency[32], tol: null, why: 'each extra conflict costs 2 cycles of latency, not 1' },
    { name: 'stride 32 slowdown', model: strides(32), real: st[32], tol: null, why: 'no DRAM row buffers or TLB in the model' },
    { name: 'transpose core, unpadded', model: transpose(0), real: truth.transposeCore.unpadded, tol: 0.1 },
    { name: 'transpose core, padded', model: transpose(1), real: truth.transposeCore.padded, tol: 0.1 },
  ];

  console.log('\n== RTX3080 preset vs measured RTX 3080');
  let ok = true;
  for (const r of rows) {
    const err = r.model / r.real - 1;
    const bad = r.tol !== null && Math.abs(err) > r.tol + 1e-9;
    if (bad) ok = false;
    console.log(r.tol === null ? 'GAP  ' : bad ? 'FAIL ' : 'ok   ', r.name.padEnd(36), 'model', r.model.toFixed(2).padStart(9), ' real', r.real.toFixed(2).padStart(9), `${(err * 100).toFixed(0).padStart(5)}%`, r.why ?? '');
  }
  return ok;
}
