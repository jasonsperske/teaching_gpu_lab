import type { Kernel } from './core/isa';
import * as K from './core/kernels';

export interface KernelEntry { id: string; label: string; make: () => Kernel }

/** Kernels available in the playground. */
export const KERNELS: KernelEntry[] = [
  { id: 'vadd', label: 'vectorAdd (coalesced)', make: () => K.vectorAdd(1) },
  { id: 'vadd32', label: 'vectorAdd (stride 32)', make: () => K.vectorAdd(32) },
  { id: 'div', label: 'lane-divergent branch', make: () => K.divergentBranch('lane') },
  { id: 'div32', label: 'branch flips every 32 threads', make: () => K.branchEvery32() },
  { id: 'tr0', label: 'shared transpose (unpadded)', make: () => K.sharedTranspose(0) },
  { id: 'tr1', label: 'shared transpose (padded)', make: () => K.sharedTranspose(1) },
  { id: 'lat', label: 'latency-bound, 128 regs', make: () => K.latencyBound(128) },
  // Low-register variants that fit small GPUs such as Broadcom VideoCore.
  { id: 'vadd-r16', label: 'vectorAdd (coalesced, 16 regs)', make: () => K.vectorAdd(1, { regs: 16 }) },
  { id: 'div-r16', label: 'lane-divergent branch, 16 regs', make: () => K.divergentBranch('lane', { regs: 16 }) },
  { id: 'lat16', label: 'latency-bound, 16 regs', make: () => K.latencyBound(16) },
  { id: 'cache', label: 'per-warp cache reuse', make: () => K.cacheSensitive() },
  { id: 'gemm-s', label: 'GEMM tile · scalar', make: () => K.gemmTile('scalar') },
  { id: 'gemm-t', label: 'GEMM tile · tensor', make: () => K.gemmTile('tensor') },
  { id: 'gemm-a', label: 'GEMM tile · tensor + cp.async', make: () => K.gemmTile('tensor+cp.async') },
  { id: 'gemm-m', label: 'GEMM tile · tensor + TMA', make: () => K.gemmTile('tensor+tma') },
];
