/**
 * experiments.tsx — curated A/B tests, each isolating one idea.
 * A run is (GPU config, kernel). Change exactly one thing per comparison.
 */
import type { GPUConfig } from './core/config';
import { cloneConfig } from './core/config';
import type { Kernel } from './core/isa';
import * as K from './core/kernels';
import { describeGPU } from './dsl/components';
import { Ampere, Classic, Hopper, Volta, Wave32, Wave64 } from './dsl/presets';
import type { SimResult } from './core/gpu';

export interface Run { label: string; gpu: GPUConfig; kernel: Kernel }
export type Metric = 'cycles' | 'coalescingEfficiency' | 'simdEfficiency' | 'l1HitRate' | 'bankConflictCycles' | 'occupancy' | 'dramUtilization' | 'issueUtilization';

export interface Experiment {
  id: string;
  title: string;
  question: string;
  explain: string;
  takeaway: string;
  metrics: Metric[];
  runs: () => Run[];
}

/** Copy a preset and change one thing — the experiment's single variable. */
export function tweak(base: GPUConfig, name: string, fn: (c: GPUConfig) => void): GPUConfig {
  const c = cloneConfig(base); c.name = name; fn(c); return c;
}

export const EXPERIMENTS: Experiment[] = [
  {
    id: 'coalescing',
    title: 'Memory coalescing',
    question: 'Why does the order threads touch memory matter so much?',
    explain: 'A warp issues one load for 32 threads. If neighbouring threads read neighbouring words, the 32 requests collapse into a few 32-byte sectors. Spread them out and every thread drags in its own sector, so most of the bytes moved are wasted. Older GPUs moved whole 128-byte lines, which made the waste worse.',
    takeaway: 'At stride 1 every byte moved is used. Stride 2 wastes half the traffic, and stride 32 wastes 7/8 of it with 32 B sectors. With 128 B transactions (Classic) it wastes 31/32. The kernel is bandwidth-bound, so time scales with the wasted bytes.',
    metrics: ['cycles', 'coalescingEfficiency', 'dramUtilization'],
    runs: () => {
      const v = describeGPU(Volta), c = describeGPU(Classic);
      return [
        { label: 'Volta · stride 1', gpu: v, kernel: K.vectorAdd(1) },
        { label: 'Volta · stride 2', gpu: v, kernel: K.vectorAdd(2) },
        { label: 'Volta · stride 32', gpu: v, kernel: K.vectorAdd(32) },
        { label: 'Classic · stride 32', gpu: c, kernel: K.vectorAdd(32) },
      ];
    },
  },
  {
    id: 'divergence',
    title: 'Branch divergence',
    question: 'What happens when threads in a warp take different branches?',
    explain: 'All lanes in a warp share one instruction stream. On a divergent branch the hardware runs the "then" lanes with the others masked off, then the "else" lanes. With a classic SIMT stack, if the "then" side stalls on memory, the "else" lanes just wait. Independent thread scheduling (Volta+) lets the two sides interleave, so one side\'s memory wait overlaps the other side\'s work. Occupancy is kept low here on purpose, so other warps can\'t hide the latency instead.',
    takeaway: 'Divergence halves SIMD efficiency no matter what. ITS doesn\'t remove that cost, but it recovers some of the time by overlapping the two sides\' stalls. The gain is biggest when few other warps are around to hide latency.',
    metrics: ['cycles', 'simdEfficiency', 'issueUtilization'],
    runs: () => {
      const its = tweak(describeGPU(Volta), 'Volta · ITS', () => {});
      const stack = tweak(its, 'Volta · SIMT stack', (c) => { c.sm.divergence = 'simt-stack'; });
      const opts = { regs: 255 };
      return [
        { label: 'warp-uniform branch', gpu: stack, kernel: K.divergentBranch('warp', opts) },
        { label: 'lane-divergent · SIMT stack', gpu: stack, kernel: K.divergentBranch('lane', opts) },
        { label: 'lane-divergent · ITS', gpu: its, kernel: K.divergentBranch('lane', opts) },
      ];
    },
  },
  {
    id: 'banks',
    title: 'Shared-memory bank conflicts',
    question: 'Why do CUDA programmers pad shared arrays to 33 columns?',
    explain: 'Shared memory is 32 banks, each 4 bytes wide, and each bank serves one word per cycle. Reading a column of a 32×32 float tile hits the same bank 32 times, so the read takes 32 cycles instead of 1. Adding one padding column skews each row by one bank and the conflicts go away.',
    takeaway: 'One wasted column turns a 32-way conflict into none at all.',
    metrics: ['cycles', 'bankConflictCycles'],
    runs: () => {
      const v = describeGPU(Volta);
      return [
        { label: 'tile[32][32]', gpu: v, kernel: K.sharedTranspose(0) },
        { label: 'tile[32][33]', gpu: v, kernel: K.sharedTranspose(1) },
      ];
    },
  },
  {
    id: 'occupancy',
    title: 'Occupancy & latency hiding',
    question: 'Why does register usage change performance?',
    explain: 'GPUs hide memory latency by switching to another warp while one waits. The register file is split among all resident threads, so using more registers per thread means fewer warps fit on the SM and there are fewer warps to switch to.',
    takeaway: 'Up to the point where DRAM bandwidth is saturated, extra warps help (32 vs 64 regs barely differ because both already saturate it). Below that point there aren\'t enough warps to cover a DRAM round trip, and time grows quickly as occupancy drops.',
    metrics: ['cycles', 'occupancy', 'issueUtilization'],
    runs: () => {
      const v = describeGPU(Volta);
      return [32, 64, 128, 255].map((r) => ({ label: `${r} regs/thread`, gpu: v, kernel: K.latencyBound(r) }));
    },
  },
  {
    id: 'scheduling',
    title: 'Warp scheduling & caches',
    question: 'Can the order warps are picked change the cache hit rate?',
    explain: 'Each warp re-reads its own 512-byte buffer. Any single buffer fits in L1, but all resident warps\' buffers together don\'t. Round-robin moves every warp forward together, so every buffer is live at once and they evict each other. Greedy-then-oldest runs one warp until it stalls, so the warps that are active at any moment fit in L1.',
    takeaway: 'Same hardware, same kernel. Only the issue order changed, and the L1 hit rate moved a lot. This is the idea behind cache-conscious scheduling research.',
    metrics: ['cycles', 'l1HitRate'],
    runs: () => {
      const base = tweak(describeGPU(Volta), 'Volta · GTO', (c) => { c.sm.l1 = { ...c.sm.l1!, kb: 16 }; });
      const lrr = tweak(base, 'Volta · LRR', (c) => { c.sm.policy = 'lrr'; });
      return [
        { label: 'loose round robin', gpu: lrr, kernel: K.cacheSensitive() },
        { label: 'greedy-then-oldest', gpu: base, kernel: K.cacheSensitive() },
      ];
    },
  },
  {
    id: 'matrix',
    title: 'Tensor cores, cp.async & TMA',
    question: 'How did matrix multiply get so much faster?',
    explain: 'Three steps. Tensor cores turn 128 scalar FMAs per thread into two warp-wide mma instructions, so issue bandwidth stops being the limit. cp.async (Ampere) copies global memory straight into shared memory without going through registers, so the next tile can load while the current one is computed. TMA (Hopper) has one thread describe a whole tile and a copy engine move it, instead of 256 threads each generating addresses.',
    takeaway: 'Tensor cores remove the issue-slot bottleneck. Once that\'s gone, memory waits are the limit, and async prefetch hides them. TMA adds a small gain here; its larger value at real tile sizes is freeing whole warps from copy duty, which enables warp specialization.',
    metrics: ['cycles', 'issueUtilization', 'dramUtilization'],
    runs: () => {
      const h = describeGPU(Hopper);
      return [
        { label: 'scalar FMA', gpu: h, kernel: K.gemmTile('scalar') },
        { label: 'tensor cores', gpu: h, kernel: K.gemmTile('tensor') },
        { label: '+ cp.async prefetch', gpu: h, kernel: K.gemmTile('tensor+cp.async') },
        { label: '+ TMA bulk copy', gpu: h, kernel: K.gemmTile('tensor+tma') },
      ];
    },
  },
  {
    id: 'generations',
    title: 'Same kernel, four generations',
    question: 'What did each generation actually buy for a simple GEMM tile?',
    explain: 'Each preset runs the best GEMM variant it supports. Classic has only scalar FMAs, Volta adds tensor cores, Ampere adds cp.async, and Hopper adds TMA plus faster tensor cores.',
    takeaway: 'Most of the gain comes from new hardware features (tensor cores, async copy), not from clock speed or a larger cache.',
    metrics: ['cycles', 'issueUtilization'],
    runs: () => [
      { label: 'Classic · scalar', gpu: describeGPU(Classic), kernel: K.gemmTile('scalar') },
      { label: 'Volta · tensor', gpu: describeGPU(Volta), kernel: K.gemmTile('tensor') },
      { label: 'Ampere · cp.async', gpu: describeGPU(Ampere), kernel: K.gemmTile('tensor+cp.async') },
      { label: 'Hopper · TMA', gpu: describeGPU(Hopper), kernel: K.gemmTile('tensor+tma') },
    ],
  },
  {
    id: 'wavewidth',
    title: 'Warp width: wave32 vs wave64',
    question: 'Is a wider warp better?',
    explain: 'AMD\'s GCN ran 64-thread wavefronts over a 16-lane SIMD in four passes. RDNA moved to native 32-wide waves. Wider waves cost less control logic per thread, but divergence has a coarser granularity: a branch that splits every 32 threads is uniform in a wave32 and divergent in a wave64.',
    takeaway: 'The same branch is free in wave32 and costs half the SIMD efficiency in wave64. That tradeoff is one reason RDNA moved to wave32.',
    metrics: ['cycles', 'simdEfficiency'],
    runs: () => [
      { label: 'wave32', gpu: describeGPU(Wave32), kernel: K.branchEvery32() },
      { label: 'wave64', gpu: describeGPU(Wave64), kernel: K.branchEvery32() },
    ],
  },
];

export type { SimResult };
