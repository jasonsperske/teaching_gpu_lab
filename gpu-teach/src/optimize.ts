/**
 * optimize.ts — per-GPU optimization ladders.
 *
 * For a chosen GPU and workload, `steps()` builds a sequence of kernels:
 * a baseline, then one fix at a time. The steps are sized to the GPU's own
 * numbers (warp width, register file, banks, matrix units), so each GPU gets
 * the ladder that makes sense for it. Every step is simulated; nothing here
 * claims a speedup the model doesn't produce.
 */
import type { GPUConfig } from './core/config';
import type { Kernel } from './core/isa';
import * as K from './core/kernels';
import { describeGPU } from './dsl/components';
import { PRESETS } from './dsl/presets';
import type { Metric } from './experiments';

export type PresetName = keyof typeof PRESETS;
export const PRESET_NAMES = Object.keys(PRESETS) as PresetName[];

/** `id` names the kind of step, so code examples can be looked up for it. */
export type StepId =
  | 'aos' | 'soa' | 'lane' | 'per32' | 'perwarp' | 'tile' | 'tile-pad'
  | 'regs-base' | 'regs-trim' | 'gemm-scalar' | 'gemm-mma' | 'gemm-async' | 'gemm-tma';

export interface Step { id: StepId; label: string; change: string; kernel: Kernel }

export interface Workload {
  id: string;
  title: string;
  summary: string;
  metrics: Metric[];
  steps: (cfg: GPUConfig) => Step[];
  /** GPU-specific caveats shown under the results. */
  notes?: (cfg: GPUConfig) => string[];
}

/* ---------- numbers derived from a config ---------- */

/** Largest block (≤ max) that fits in this SM's warp slots, a multiple of 32 threads. */
export function fitBlock(cfg: GPUConfig, max = 256): number {
  const cap = cfg.sm.maxWarps * cfg.sm.warpSize;
  let b = max;
  while (b > 32 && b > cap) b /= 2;
  return b;
}

/** Registers per thread that still let ONE block of `blockDim` fit. */
export function regsToFit(cfg: GPUConfig, blockDim: number): number {
  const threads = Math.ceil(blockDim / cfg.sm.warpSize) * cfg.sm.warpSize;
  return Math.floor(cfg.sm.registers / threads);
}

/** Registers per thread at which every warp slot can be filled (rounded down to a multiple of 8). */
export function fullOccupancyRegs(cfg: GPUConfig): number {
  const r = Math.floor(cfg.sm.registers / (cfg.sm.maxWarps * cfg.sm.warpSize));
  return Math.max(8, r - (r % 8));
}

const passes = (cfg: GPUConfig) => Math.ceil(cfg.sm.warpSize / cfg.sm.simdWidth);

/** Regs per thread for a baseline: a typical `want`, capped so a block fits. */
function baselineRegs(cfg: GPUConfig, blockDim: number, want: number): number {
  return Math.min(want, regsToFit(cfg, blockDim));
}

function fitNote(cfg: GPUConfig, blockDim: number, want: number): string[] {
  const out: string[] = [];
  if (blockDim < 256) out.push(`A 256-thread block needs more warp slots than this GPU has (${cfg.sm.maxWarps} × ${cfg.sm.warpSize} threads), so every step here uses ${blockDim}-thread blocks.`);
  const r = regsToFit(cfg, blockDim);
  if (r < want) out.push(`A ${blockDim}-thread block only fits at ${r} registers per thread or fewer, so the baseline is already squeezed to ${r}. A real compiler would spill the rest to memory.`);
  return out;
}

/* ---------- workloads ---------- */

export const WORKLOADS: Workload[] = [
  {
    id: 'streaming',
    title: 'Streaming memory',
    summary: 'A kernel that reads two arrays and writes a third (c = a + b). It does almost no math, so its speed is set by how well it uses memory bandwidth.',
    metrics: ['cycles', 'coalescingEfficiency', 'dramUtilization', 'occupancy'],
    steps: (cfg) => {
      const b = fitBlock(cfg), r0 = baselineRegs(cfg, b, 32);
      const s = cfg.sm.sectorBytes, w = cfg.sm.warpSize;
      const steps: Step[] = [
        {
          id: 'aos', label: 'Baseline: array of structs',
          change: `Each element is a 16-byte struct and each thread reads one 4-byte field, so neighbouring threads are 16 bytes apart. Only a quarter of every ${s}-byte transaction is data the warp asked for.`,
          kernel: K.vectorAdd(4, { regs: r0, blockDim: b }),
        },
        {
          id: 'soa', label: 'Struct of arrays (coalesced)',
          change: `Store each field in its own array. A warp's ${w} threads now read ${w * 4} contiguous bytes, which fills ${Math.max(1, (w * 4) / s) === 1 ? 'one' : Math.max(1, (w * 4) / s)} transaction${(w * 4) / s > 1 ? 's' : ''} of ${s} bytes with nothing wasted.`,
          kernel: K.vectorAdd(1, { regs: r0, blockDim: b }),
        },
      ];
      return steps;
    },
    notes: (cfg) => [
      ...fitNote(cfg, fitBlock(cfg), 32),
      'Once accesses are coalesced, this kernel keeps DRAM almost fully busy, so trimming registers to fit more warps doesn\'t help here. See Latency hiding for a kernel where it does.',
    ],
  },
  {
    id: 'branchy',
    title: 'Branchy code',
    summary: 'Each thread takes one of two paths, each with a load and some dependent math. When threads in the same warp disagree, the warp has to run both paths with half its lanes switched off.',
    metrics: ['cycles', 'simdEfficiency', 'issueUtilization'],
    steps: (cfg) => {
      const b = fitBlock(cfg), r = baselineRegs(cfg, b, 32), w = cfg.sm.warpSize;
      const steps: Step[] = [{
        id: 'lane', label: 'Baseline: lanes disagree',
        change: 'Even and odd threads take different paths, so every warp diverges and runs both sides.',
        kernel: K.divergentBranch('lane', { regs: r, blockDim: b }),
      }];
      if (w > 32) steps.push({
        id: 'per32', label: 'Uniform per 32 threads',
        change: `The habit from NVIDIA code: arrange the work so each group of 32 threads agrees. A warp here is ${w} threads, so every warp still holds both sides and still diverges.`,
        kernel: { ...K.divergentBranch('warp', { regs: r, blockDim: b, warpSizeHint: 32 }), name: 'uniform per 32' },
      });
      steps.push({
        id: 'perwarp', label: `Uniform per warp (${w} threads)`,
        change: `Group the work so all ${w} threads of a warp take the same side, for example by sorting or binning items by which path they need before launching. Each warp then runs only one side with every lane busy.`,
        kernel: { ...K.divergentBranch('warp', { regs: r, blockDim: b, warpSizeHint: w }), name: `uniform per ${w}` },
      });
      return steps;
    },
    notes: (cfg) => [
      ...fitNote(cfg, fitBlock(cfg), 32),
      ...(cfg.sm.compaction ? ['This GPU has lane compaction: a diverged path only spends SIMD passes on its active lanes, so making branches uniform buys little here.'] : []),
      ...(cfg.sm.divergence === 'its' ? ['This GPU has independent thread scheduling, which the model lets overlap the two sides\' memory stalls. That is a best case: a measured RTX 3080 ran the sides one after the other. Even at best it can\'t fill the lanes that are switched off, so uniform branches remain the real fix.'] : []),
    ],
  },
  {
    id: 'tiles',
    title: 'Shared-memory tiles',
    summary: 'A 32×32 tile is written into shared memory by rows and read back by columns, as in a matrix transpose. The question is how many shared-memory banks each column read hits at once.',
    metrics: ['cycles', 'bankConflictCycles'],
    steps: (cfg) => {
      const b = fitBlock(cfg), r = baselineRegs(cfg, b, 32), nb = cfg.sm.sharedBanks;
      return [
        {
          id: 'tile', label: 'Baseline: tile[32][32]',
          change: `Down a column, consecutive elements are 32 words apart. With ${nb} banks of 4 bytes, 32 is a multiple of ${nb}, so the whole column lands in one bank and its reads take turns.`,
          kernel: K.sharedTranspose(0, { regs: r, blockDim: b }),
        },
        {
          id: 'tile-pad', label: 'Pad: tile[32][33]',
          change: `One unused column makes the row length 33 words. Each row now starts one bank later, so a column is spread over all ${nb} banks. It costs 128 bytes of shared memory per tile.`,
          kernel: K.sharedTranspose(1, { regs: r, blockDim: b }),
        },
      ];
    },
    notes: (cfg) => fitNote(cfg, fitBlock(cfg), 32),
  },
  {
    id: 'latency',
    title: 'Latency hiding',
    summary: 'Each thread loads a value, does a little math on it and stores it. A DRAM round trip takes hundreds of cycles, so the SM needs many warps in flight to have something to issue while others wait. Registers per thread decide how many warps fit.',
    metrics: ['cycles', 'occupancy', 'issueUtilization', 'dramUtilization'],
    steps: (cfg) => {
      const b = fitBlock(cfg, 128), rf = fullOccupancyRegs(cfg);
      let r = baselineRegs(cfg, b, 128);
      const steps: Step[] = [{
        id: 'regs-base', label: `Baseline: ${r} registers/thread`,
        change: 'A register-hungry kernel, e.g. lots of unrolled loop state kept live.',
        kernel: K.latencyBound(r, { blockDim: b }),
      }];
      while (r / 2 >= rf && r / 2 >= 8) {
        r /= 2;
        steps.push({
          id: 'regs-trim', label: `${r} registers/thread`,
          change: r === rf
            ? `At ${r} registers per thread every warp slot can be filled, so this is as far as trimming goes. Any gain left depends on whether DRAM is already saturated.`
            : 'Halving registers per thread roughly doubles the warps that fit. In real code: reuse temporaries, unroll less, or cap registers with a compiler flag. Once DRAM bandwidth is saturated, more warps stop helping.',
          kernel: K.latencyBound(r, { blockDim: b }),
        });
      }
      return steps;
    },
    notes: (cfg) => {
      const b = fitBlock(cfg, 128), r = baselineRegs(cfg, b, 128);
      const out = fitNote(cfg, b, 128);
      if (r <= fullOccupancyRegs(cfg)) out.push(`At ${r} registers per thread this GPU already fills all ${cfg.sm.maxWarps} warp slots (its register file holds ${cfg.sm.registers} registers), so trimming registers won't help.`);
      return out;
    },
  },
  {
    id: 'matrix',
    title: 'Matrix multiply',
    summary: 'One block computes an output tile of a matrix product, staging tiles of A and B through shared memory. The best path depends on which matrix and copy hardware the GPU has.',
    metrics: ['cycles', 'issueUtilization', 'dramUtilization'],
    steps: (cfg) => {
      const steps: Step[] = [{
        id: 'gemm-scalar', label: 'Baseline: scalar FMAs',
        change: 'Every multiply-add is its own instruction: 128 FMAs per thread per tile step. Issue slots, not memory, are the limit.',
        kernel: K.gemmTile('scalar'),
      }];
      if (cfg.sm.tensor) steps.push({
        id: 'gemm-mma', label: 'Matrix unit',
        change: 'The same math as two warp-wide matrix instructions (tensor cores, XMX or Neural Accelerators, depending on vendor). Issue pressure collapses, so memory waits become the limit.',
        kernel: K.gemmTile('tensor'),
      });
      if (cfg.sm.tensor && cfg.sm.asyncCopy) steps.push({
        id: 'gemm-async', label: '+ async copy, double-buffered',
        change: 'Copy the next tile into shared memory while the current one is multiplied, without staging through registers.',
        kernel: K.gemmTile('tensor+cp.async'),
      });
      if (cfg.sm.tensor && cfg.sm.tma) steps.push({
        id: 'gemm-tma', label: '+ TMA bulk copy',
        change: 'One thread describes a whole tile and a copy engine moves it, instead of every thread computing addresses.',
        kernel: K.gemmTile('tensor+tma'),
      });
      return steps;
    },
    notes: (cfg) => {
      const out: string[] = [];
      if (regsToFit(cfg, 256) < 64 || cfg.sm.maxWarps * cfg.sm.warpSize < 256) out.push(`The model's GEMM tile needs 256 threads × 64 registers (${256 * 64} registers). This GPU holds ${cfg.sm.maxWarps * cfg.sm.warpSize} threads and ${cfg.sm.registers} registers per SM, so the tile doesn't fit. Real code for this GPU would use much smaller tiles.`);
      else if (!cfg.sm.tensor) out.push('This GPU has no matrix unit in the model, so the scalar tile is the fastest path here. Real code would still tune tile sizes and use wide vector loads.');
      return out;
    },
  },
];

/* ---------- per-GPU reference ---------- */

export function designNumbers(cfg: GPUConfig): [string, string][] {
  const sm = cfg.sm, p = passes(cfg);
  return [
    ['Warp width', `${sm.warpSize} threads${p > 1 ? ` (${p} passes on a ${sm.simdWidth}-lane SIMD)` : ''}`],
    ['Max threads per SM', `${sm.maxWarps * sm.warpSize}`],
    ['Registers/thread at full occupancy', `≤ ${fullOccupancyRegs(cfg)}`],
    ['Shared memory per SM', `${sm.sharedMemKB} KB, ${sm.sharedBanks} banks`],
    ['Memory transaction', `${sm.sectorBytes} B`],
    ['L1 / L2', `${sm.l1 ? `${sm.l1.kb} KB` : 'none'} / ${cfg.l2.kb >= 1024 ? `${cfg.l2.kb / 1024} MB` : `${cfg.l2.kb} KB`}`],
    ['Matrix unit', sm.tensor ? 'yes' : 'no'],
    ['Async copy / TMA', `${sm.asyncCopy ? 'yes' : 'no'} / ${sm.tma ? 'yes' : 'no'}`],
  ];
}

export type Vendor = 'nvidia' | 'amd' | 'intel' | 'apple' | 'qualcomm' | 'broadcom' | 'concept';

export function vendorOf(p: PresetName): Vendor {
  if (p === 'Minimal' || p === 'Future') return 'concept';
  if (p.startsWith('Wave')) return 'amd';
  if (p.startsWith('Arc')) return 'intel';
  if (p.startsWith('Apple')) return 'apple';
  if (p.startsWith('Adreno')) return 'qualcomm';
  if (p.startsWith('VideoCore')) return 'broadcom';
  return 'nvidia';
}

export const VENDOR_LABEL: Record<Vendor, string> = {
  nvidia: 'NVIDIA', amd: 'AMD', intel: 'Intel Arc', apple: 'Apple silicon', qualcomm: 'Qualcomm Adreno', broadcom: 'Broadcom VideoCore', concept: 'Concept designs',
};

/** Practical advice for real code on each vendor's GPUs, beyond what the model simulates. */
export const VENDOR_TIPS: Record<Vendor, string[]> = {
  nvidia: [
    'Warps are 32 threads on every generation. Make branches agree within each 32 threads, and let neighbouring threads touch neighbouring addresses.',
    'Trade registers for occupancy with __launch_bounds__ or -maxrregcount, and check the result in Nsight Compute\'s occupancy section.',
    'Shared memory has 32 four-byte banks: pad 2-D tiles by one column or use a swizzled layout.',
    'Use tensor cores through WMMA/MMA or a library (cuBLAS, CUTLASS). On Ampere and later, double-buffer tiles with cp.async; on Hopper, use TMA and warp specialization.',
  ],
  amd: [
    'GCN runs 64-wide wavefronts over 16-lane SIMDs. RDNA prefers wave32 but can still run wave64. Read warpSize in HIP instead of hard-coding 32.',
    'Make branches agree within a whole wavefront: 64 threads on GCN, 32 or 64 on RDNA depending on how the kernel is compiled.',
    'LDS (shared memory) has 32 banks; pad tiles as you would in CUDA.',
    'VGPR use sets occupancy in coarse steps. Check it in the compiler\'s resource-usage output or in Radeon GPU Profiler / ROCm Compute Profiler.',
  ],
  intel: [
    'Pick the sub-group size per kernel, with [[intel::reqd_sub_group_size(N)]] in SYCL or intel_reqd_sub_group_size in OpenCL. 16 is a good default; 32 suits straight-line math, narrower sizes suit branchy code.',
    'Large-GRF mode doubles registers per thread and halves the threads per vector engine. Use it for register-heavy kernels that would otherwise spill.',
    'SLM (shared local memory) comes out of the same per-Xe-core storage as L1, so a big SLM allocation shrinks the cache.',
    'Reach XMX through joint_matrix in SYCL or through oneMKL / oneDNN, and profile with Intel VTune Profiler.',
  ],
  apple: [
    'SIMD-groups are 32 threads. Read threads_per_simdgroup in Metal instead of assuming it.',
    'Threadgroup memory is capped at 32 KB per threadgroup, so keep shared tiles small.',
    'Use half where precision allows: it cuts register and bandwidth pressure, which lets more SIMD-groups stay resident.',
    'Memory is unified with the CPU. Use shared-storage buffers instead of copying, and profile with the Metal debugger and GPU counters in Xcode.',
    'Use simdgroup_matrix, or Metal Performance Shaders / MLX, for matrix math. On M5-class GPUs, Metal 4\'s tensor APIs run on the per-core Neural Accelerators.',
  ],
  qualcomm: [
    'Waves are 64 threads at full precision and 128 at half precision. Make branches agree within a whole wave, not within 32 threads.',
    'Prefer FP16 (half, or mediump in shaders): Adreno runs half precision faster, and it fits twice the threads in the register file.',
    'Local memory is small; keep work-group tiles well under 32 KB.',
    'DRAM bandwidth and power are shared with the CPU. Fuse passes so data makes fewer round trips, and profile with Snapdragon Profiler.',
  ],
  broadcom: [
    'A QPU runs 16 threads on a 4-lane ALU, taking 4 cycles per instruction, so wasted lanes are expensive.',
    'The compiler runs 4, 2 or 1 threads per QPU depending on register pressure. Staying at or under about 16 registers per thread keeps 4 threads per QPU for latency hiding.',
    'Keep workgroups small (64–128 invocations). Large desktop-style blocks may not fit at all.',
    'On VideoCore VI/VII (Pi 4/5) compute goes through Mesa\'s v3dv Vulkan driver, and shared memory is backed by ordinary memory, so it doesn\'t give desktop-style speedups. VideoCore IV has no standard compute API; community tools program its QPUs directly.',
  ],
  // Concept presets carry their own notes in PRESET_TIPS; this is only a fallback.
  concept: ['A concept design, not a product. Its numbers show a direction, not a datasheet.'],
};

/** Concept presets get their own notes instead of vendor tips. */
export const PRESET_TIPS: Partial<Record<PresetName, { title: string; tips: string[] }>> = {
  Minimal: {
    title: 'How you could build it',
    tips: [
      'Logic: one mid-range FPGA. DSP slices become the FMA lanes (4 here), and block RAM holds the 8 KB register file, 8 KB of shared memory and a 16 KB cache.',
      'Memory: one 16-bit SDR SDRAM chip at 100 MHz, about 200 MB/s. A burst is 16 bytes, which sets the coalescing granularity.',
      'Control: one round-robin scheduler and a reconvergence stack are about the least logic that can run SIMT code with branches. A host microcontroller loads kernels and launches blocks.',
      'Starting points: open designs such as Vortex (a RISC-V GPGPU) and tiny-gpu show the same structure in RTL.',
      'Tuning: 64-thread blocks, at most 32 registers per thread, and coalesce to 16-byte bursts. At 100 MHz, DRAM latency is only ~12 cycles, so a few warps hide it; bandwidth is the wall.',
    ],
  },
  Future: {
    title: 'What\'s new, and what it changes',
    tips: [
      'Lane compaction (new in the model): 32-thread warps run on 8-lane SIMDs, and a diverged path only spends passes on its active lanes. Divergence leaves lanes idle but stops wasting time. See the Lane compaction experiment.',
      '3D-stacked DRAM on the logic die: 4× the bandwidth per SM of the Hopper-like preset, at lower latency. Streaming kernels scale with it; you still need enough warps in flight to cover the latency.',
      'A 1 MB register file and 128 warp slots per SM: register pressure rarely limits occupancy, so heavier per-thread state is affordable.',
      'Fast matrix units plus TMA: once math is cheap, data movement dominates GEMM. Keep tiles resident in the 512 KB shared memory and overlap copies with math.',
      'Still not modeled: dynamic register allocation, chiplets, and cluster-wide shared memory. The How it works tab sketches where each would plug in.',
    ],
  },
};

/** Resolve one step for the worker. */
export function optimizeRun(preset: PresetName, workload: string, index: number): { gpu: GPUConfig; kernel: Kernel } {
  const gpu = describeGPU(PRESETS[preset]);
  const w = WORKLOADS.find((x) => x.id === workload)!;
  return { gpu, kernel: w.steps(gpu)[index].kernel };
}
