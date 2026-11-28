/**
 * occupancy.ts — how many blocks fit on one SM at once?
 *
 * Four resources are carved up per block: warp slots, block slots, registers,
 * and shared memory. Whichever runs out first sets the occupancy. More
 * resident warps = more candidates to switch to while others wait on memory.
 */
import type { GPUConfig } from './config';
import type { Kernel } from './isa';

export type OccupancyLimiter = 'warps' | 'blocks' | 'registers' | 'sharedMemory';

export interface Occupancy {
  warpsPerBlock: number;
  blocksPerSM: number;
  residentWarps: number;
  /** residentWarps / maxWarps */
  fraction: number;
  limiter: OccupancyLimiter;
  limits: Record<OccupancyLimiter, number>;
}

export function occupancy(cfg: GPUConfig, k: Kernel): Occupancy {
  const sm = cfg.sm;
  const warpsPerBlock = Math.ceil(k.blockDim / sm.warpSize);
  const limits: Record<OccupancyLimiter, number> = {
    warps: Math.floor(sm.maxWarps / warpsPerBlock),
    blocks: sm.maxBlocks,
    registers: Math.floor(sm.registers / (k.regsPerThread * warpsPerBlock * sm.warpSize)),
    sharedMemory: k.smemPerBlock > 0 ? Math.floor((sm.sharedMemKB * 1024) / k.smemPerBlock) : Infinity,
  };
  let limiter: OccupancyLimiter = 'warps';
  for (const key of Object.keys(limits) as OccupancyLimiter[]) if (limits[key] < limits[limiter]) limiter = key;
  const blocksPerSM = Math.max(0, limits[limiter]);
  const residentWarps = blocksPerSM * warpsPerBlock;
  return { warpsPerBlock, blocksPerSM, residentWarps, fraction: residentWarps / sm.maxWarps, limiter, limits };
}
