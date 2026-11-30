/**
 * experiments.tsx — curated A/B tests, each isolating one idea.
 * A run is (GPU config, kernel). Change exactly one thing per comparison.
 */
import type { GPUConfig } from './core/config';
import { cloneConfig } from './core/config';
import type { Kernel } from './core/isa';
import * as K from './core/kernels';
import { describeGPU } from './dsl/components';
import { Adreno7xx, Ampere, AppleM1, AppleM5, ArcAlchemist, ArcBattlemage, Classic, Future, Hopper, Minimal, VideoCoreVII, Volta, Wave32, Wave64 } from './dsl/presets';
import type { SimResult } from './core/gpu';

export interface Run { label: string; gpu: GPUConfig; kernel: Kernel }
export type Metric = 'cycles' | 'time' | 'coalescingEfficiency' | 'simdEfficiency' | 'l1HitRate' | 'bankConflictCycles' | 'occupancy' | 'dramUtilization' | 'issueUtilization';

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
    explain: 'All lanes in a warp share one instruction stream. On a divergent branch the hardware runs the "then" lanes with the others masked off, then the "else" lanes. With a classic SIMT stack, if the "then" side stalls on memory, the "else" lanes just wait. Independent thread scheduling (Volta+) gives each side its own program counter, so the two sides may interleave and one side\'s memory wait can overlap the other side\'s work. The ITS run here assumes the scheduler always takes that chance, which makes it a best case. Occupancy is kept low here on purpose, so other warps can\'t hide the latency instead.',
    takeaway: 'Divergence halves SIMD efficiency no matter what. The ITS run shows the most that overlapping the two sides\' stalls could recover. Don\'t count on it: on a real RTX 3080 (GA102), both sides of every real branch we timed ran one after the other, exactly as on the SIMT stack (528 cycles per step for one side, 1,057 for both). ITS guarantees forward progress; it doesn\'t promise overlap. Other GPUs and compilers weren\'t tested.',
    metrics: ['cycles', 'simdEfficiency', 'issueUtilization'],
    runs: () => {
      const its = tweak(describeGPU(Volta), 'Volta · ITS', () => {});
      const stack = tweak(its, 'Volta · SIMT stack', (c) => { c.sm.divergence = 'simt-stack'; });
      const opts = { regs: 255 };
      return [
        { label: 'warp-uniform branch', gpu: stack, kernel: K.divergentBranch('warp', opts) },
        { label: 'lane-divergent · SIMT stack', gpu: stack, kernel: K.divergentBranch('lane', opts) },
        { label: 'lane-divergent · ITS (best case)', gpu: its, kernel: K.divergentBranch('lane', opts) },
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
  {
    id: 'subgroups',
    title: 'Intel sub-groups: SIMD16 vs SIMD32',
    question: 'What if the compiler, not the hardware, picks the warp width?',
    explain: 'Intel GPUs run a kernel as a sub-group of 8, 16 or 32 lanes, and the compiler chooses which. On Arc Alchemist a vector engine is 8 lanes wide, so a SIMD16 sub-group takes 2 passes and SIMD32 takes 4. Wider sub-groups mean fewer instructions to issue, but divergence happens at a coarser grain. This branch flips every 16 threads: uniform for SIMD16, divergent for SIMD32. Watch both SIMD efficiency and total cycles.',
    takeaway: 'SIMD32 wastes almost half its lanes on this branch, yet it finishes slightly sooner: the kernel is limited by memory, and SIMD32 issues half as many instructions to keep DRAM busy. Divergence costs ALU time, which only hurts when the ALUs are the bottleneck. That\'s why picking a sub-group width is a per-kernel tuning decision on Intel, not a fixed rule.',
    metrics: ['cycles', 'simdEfficiency', 'issueUtilization'],
    runs: () => {
      const s16 = tweak(describeGPU(ArcAlchemist), 'Arc · SIMD16', () => {});
      const s32 = tweak(s16, 'Arc · SIMD32', (c) => { c.sm.warpSize = 32; });
      const k = K.divergentBranch('warp', { warpSizeHint: 16 });
      return [
        { label: 'SIMD16 sub-group', gpu: s16, kernel: { ...k, name: 'branch flips every 16 threads' } },
        { label: 'SIMD32 sub-group', gpu: s32, kernel: { ...k, name: 'branch flips every 16 threads' } },
      ];
    },
  },
  {
    id: 'videocore',
    title: 'Tiny register files: VideoCore threads',
    question: 'How does a Raspberry Pi GPU hide latency with only 64 registers per lane?',
    explain: 'A VideoCore QPU has one 64-entry register file per lane, shared by its hardware threads. A kernel that needs at most 16 registers can run 4 threads per QPU, 32 registers gives 2 threads, and 64 gives 1. A slice has 4 QPUs, so it holds 4096 registers, 1/16 of an NVIDIA SM. A desktop-sized block of 128 threads × 64 registers simply doesn\'t fit; the real compiler would spill registers to memory instead.',
    takeaway: 'On a small GPU, register pressure decides occupancy even more than on a big one. Halving registers per thread doubles the warps available to hide DRAM latency, which is why Pi GPU code is written to stay under 16 or 32 registers.',
    metrics: ['cycles', 'occupancy', 'dramUtilization'],
    runs: () => {
      const v = describeGPU(VideoCoreVII);
      return [16, 32, 64].map((r) => ({ label: `${r} regs/thread`, gpu: v, kernel: K.latencyBound(r) }));
    },
  },
  {
    id: 'vendors',
    title: 'One kernel, six vendors',
    question: 'How do NVIDIA, AMD, Intel, Apple, Qualcomm and Broadcom designs compare on the same simple kernel?',
    explain: 'A coalesced vectorAdd, sized to 16 registers per thread so it fits everywhere, runs on a Hopper-like SM (32-wide warps), an RDNA-style CU (wave32), an Arc Battlemage Xe-core (16-wide sub-groups), an Apple M5 GPU core (32-wide SIMD-groups), an Adreno 7xx shader processor (wave64) and a VideoCore VII slice (16-wide on a 4-lane ALU). Clock speeds differ a lot (the phone and Pi GPUs run at well under 1 GHz), so compare where the time goes, not only the cycle count.',
    takeaway: 'All six are bandwidth-bound on this kernel. The big designs keep DRAM busy with many warps in flight. The mobile and embedded designs have far less compute, but their memory is just as slow, so they hit the same limit.',
    metrics: ['cycles', 'dramUtilization', 'occupancy', 'issueUtilization'],
    runs: () => {
      const k = K.vectorAdd(1, { regs: 16 });
      return [
        { label: 'NVIDIA · Hopper-like', gpu: describeGPU(Hopper), kernel: k },
        { label: 'AMD · Wave32', gpu: describeGPU(Wave32), kernel: k },
        { label: 'Intel · Arc Battlemage-like', gpu: describeGPU(ArcBattlemage), kernel: k },
        { label: 'Apple · M5-like', gpu: describeGPU(AppleM5), kernel: k },
        { label: 'Qualcomm · Adreno 7xx-like', gpu: describeGPU(Adreno7xx), kernel: k },
        { label: 'Broadcom · VideoCore VII-like', gpu: describeGPU(VideoCoreVII), kernel: k },
      ];
    },
  },
  {
    id: 'mobile-width',
    title: 'Mobile warp width: Apple vs Adreno',
    question: 'Will code tuned on an iPhone diverge on an Android phone?',
    explain: 'Apple GPUs run 32-thread SIMD-groups and Adreno runs 64-thread waves. A branch whose condition flips every 32 threads is uniform on Apple but splits every Adreno wave in half. Make the condition flip every 64 threads instead and it is uniform on both.',
    takeaway: 'Adreno loses almost half its SIMD efficiency on the branch tuned for 32 lanes, then gets it back when the branch is aligned to 64. Portable GPU code shouldn\'t assume a warp width; Metal and Vulkan both let you query it.',
    metrics: ['cycles', 'simdEfficiency'],
    runs: () => {
      const every = (n: number) => ({ ...K.divergentBranch('warp', { warpSizeHint: n }), name: `branch flips every ${n} threads` });
      return [
        { label: 'Apple M5 · flips every 32', gpu: describeGPU(AppleM5), kernel: every(32) },
        { label: 'Adreno 7xx · flips every 32', gpu: describeGPU(Adreno7xx), kernel: every(32) },
        { label: 'Adreno 7xx · flips every 64', gpu: describeGPU(Adreno7xx), kernel: every(64) },
      ];
    },
  },
  {
    id: 'apple-matrix',
    title: 'Apple: ALU matrix math vs Neural Accelerators',
    question: 'What did adding matrix units to every Apple GPU core change?',
    explain: 'Before M5, Metal\'s simdgroup_matrix operations ran on the GPU core\'s ordinary 32-wide ALUs: convenient to write, but the same FMAs underneath. M5 added a Neural Accelerator to every GPU core, which is Apple\'s equivalent of a tensor core. The first two runs isolate the generation; the last two isolate the matrix unit.',
    takeaway: 'Bigger caches and more bandwidth barely move a GEMM that\'s limited by issuing FMAs. The matrix unit roughly halves the time, the same step NVIDIA took with Volta.',
    metrics: ['cycles', 'issueUtilization'],
    runs: () => [
      { label: 'M1 · ALU FMAs', gpu: describeGPU(AppleM1), kernel: K.gemmTile('scalar') },
      { label: 'M5 · ALU FMAs', gpu: describeGPU(AppleM5), kernel: K.gemmTile('scalar') },
      { label: 'M5 · Neural Accelerator', gpu: describeGPU(AppleM5), kernel: K.gemmTile('tensor') },
    ],
  },
  {
    id: 'extremes',
    title: 'Two extremes: minimal vs future',
    question: 'What separates a GPU you could build on a bench from a speculative 2030s design?',
    explain: 'The same coalesced vectorAdd runs on three designs. Minimal is an FPGA with one 16-bit SDRAM chip: one SM, one scheduler, 8-thread warps, 100 MHz. Hopper-like is today\'s high end. Future is a concept with 3D-stacked DRAM, a 1 MB register file per SM and lane compaction. Clocks differ by 20×, so read wall time, not just cycles. A DRAM access is only about 12 cycles on Minimal because its clock is slow, so 8 warps are plenty to hide it.',
    takeaway: 'On a streaming kernel, wall time tracks memory bandwidth (bytes per cycle × clock) almost exactly, and all three designs keep their DRAM busy. Minimal is about 500× slower than Hopper-like, close to the ratio of their bandwidths. More compute wouldn\'t help either of them here; more bandwidth would.',
    metrics: ['time', 'cycles', 'dramUtilization', 'occupancy'],
    runs: () => {
      const k = K.vectorAdd(1, { regs: 16, blockDim: 64 });
      return [
        { label: 'Minimal FPGA GPU', gpu: describeGPU(Minimal), kernel: k },
        { label: 'Hopper-like', gpu: describeGPU(Hopper), kernel: k },
        { label: 'Future concept', gpu: describeGPU(Future), kernel: k },
      ];
    },
  },
  {
    id: 'compaction',
    title: 'Future idea: lane compaction',
    question: 'What if divergence stopped wasting ALU time?',
    explain: 'The Future concept runs 32-thread warps on 8-lane SIMDs, so a full warp takes 4 passes. Today, a diverged path still takes all 4 passes with half its lanes masked off. With lane compaction, a research idea from work on intra-warp compaction, a path only spends passes on its active lanes: 16 active lanes take 2 passes. This kernel does enough math on each side of a lane-divergent branch for the ALUs to matter.',
    takeaway: 'Half the lanes are still idle (active lanes stay near 50%), but idle lanes no longer cost passes, so the same diverged code runs much faster. Compaction needs the SIMD to be narrower than the warp; on a 32-wide SIMD with 32-thread warps there\'s nothing to compact.',
    metrics: ['cycles', 'simdEfficiency', 'issueUtilization'],
    runs: () => {
      const on = tweak(describeGPU(Future), 'Future · compaction', () => {});
      const off = tweak(on, 'Future · no compaction', (c) => { c.sm.compaction = false; });
      const k = { ...K.divergentBranch('lane', { math: 12 }), name: 'lane-divergent, math-heavy' };
      return [
        { label: 'diverged · no compaction', gpu: off, kernel: k },
        { label: 'diverged · lane compaction', gpu: on, kernel: k },
      ];
    },
  },
];

export type { SimResult };
