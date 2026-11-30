/**
 * config.ts — the plain-data description of a GPU.
 *
 * The React components in src/dsl build one of these; the simulator only ever
 * sees this object. Every field is a knob you can turn to see a tradeoff.
 */

export type SchedulerPolicyId = 'lrr' | 'gto';
export type DivergenceModelId = 'simt-stack' | 'its';

export interface CacheConfig {
  kb: number;
  lineBytes: number;
  ways: number;
  /** hit latency in cycles */
  latency: number;
  /** bandwidth of the port in bytes/cycle (L2 only) */
  bytesPerCycle?: number;
}

export interface SMConfig {
  /** threads per warp: 32 on NVIDIA, 32 or 64 ("wave64") on AMD, 8/16/32 sub-groups on Intel, 16 on Broadcom VideoCore, 32 on Apple, 64 on Qualcomm Adreno */
  warpSize: number;
  /** lanes the ALU executes per cycle; warpSize/simdWidth cycles per instruction */
  simdWidth: number;
  maxWarps: number;
  maxBlocks: number;
  /** 32-bit registers in the register file */
  registers: number;
  /** warp schedulers ("sub-partitions"); each can issue one instruction per cycle */
  schedulers: number;
  policy: SchedulerPolicyId;
  divergence: DivergenceModelId;
  /**
   * Lane compaction (a research idea, not in shipping GPUs): a diverged path
   * takes ceil(activeLanes / simdWidth) passes instead of warpSize / simdWidth,
   * so idle lanes stop costing time. Only matters when simdWidth < warpSize.
   */
  compaction: boolean;
  sharedMemKB: number;
  sharedBanks: number;
  sharedLatency: number;
  /** memory transaction granularity of the load/store unit */
  sectorBytes: number;
  l1: CacheConfig | null;
  tensor: { mmaCycles: number } | null;
  asyncCopy: boolean;
  tma: boolean;
  aluLatency: number;
  sfuLatency: number;
  /** passes an integer `alu` op takes per fma pass: 1 = full rate, 2 = half rate */
  intPasses: number;
  /** passes an `sfu` op takes per fma pass: 4 = quarter rate */
  sfuPasses: number;
  /** cycles from the last warp's arrival at a barrier until release: base + perWarp × warps in the block */
  barrier: { base: number; perWarp: number };
}

export interface GPUConfig {
  name: string;
  clockGHz: number;
  smCount: number;
  sm: SMConfig;
  l2: CacheConfig;
  dram: { latency: number; bytesPerCycle: number };
}

export const DEFAULT_CONFIG: GPUConfig = {
  name: 'Default GPU',
  clockGHz: 1.5,
  smCount: 4,
  sm: {
    warpSize: 32,
    simdWidth: 32,
    maxWarps: 48,
    maxBlocks: 16,
    registers: 65536,
    schedulers: 4,
    policy: 'gto',
    divergence: 'simt-stack',
    compaction: false,
    sharedMemKB: 48,
    sharedBanks: 32,
    sharedLatency: 24,
    sectorBytes: 32,
    l1: { kb: 32, lineBytes: 128, ways: 4, latency: 30 },
    tensor: null,
    asyncCopy: false,
    tma: false,
    aluLatency: 4,
    sfuLatency: 20,
    intPasses: 1,
    sfuPasses: 4,
    barrier: { base: 0, perWarp: 0 },
  },
  l2: { kb: 512, lineBytes: 128, ways: 16, latency: 200, bytesPerCycle: 128 },
  dram: { latency: 400, bytesPerCycle: 32 },
};

export function cloneConfig(c: GPUConfig): GPUConfig {
  return {
    ...c,
    sm: { ...c.sm, l1: c.sm.l1 ? { ...c.sm.l1 } : null, tensor: c.sm.tensor ? { ...c.sm.tensor } : null, barrier: { ...c.sm.barrier } },
    l2: { ...c.l2 },
    dram: { ...c.dram },
  };
}
