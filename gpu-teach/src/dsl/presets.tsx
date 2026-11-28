/**
 * presets.tsx — GPUs "in the spirit of" real generations.
 *
 * The numbers are illustrative, not datasheet values, and every preset is
 * scaled down to a handful of SMs so the simulator runs instantly. What's
 * faithful is the *shape* of each design: which features exist and which way
 * each knob moved over time.
 */
import { AsyncCopy, Coalescer, Divergence, DRAM, GPU, L1, L2, SharedMemory, SM, TensorCores, WarpSchedulers } from './components';

/** ~2010: 128-byte transactions, SIMT stack, round-robin issue, small L1. */
export const Classic = (
  <GPU name="Classic" era="Fermi-era (2010)" sms={4} clockGHz={1.2}>
    <SM maxWarps={48} maxBlocks={8} registers={32768}>
      <WarpSchedulers count={2} policy="lrr" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={128} />
      <SharedMemory kb={48} />
      <L1 kb={16} ways={4} latency={40} />
    </SM>
    <L2 kb={256} latency={260} bytesPerCycle={64} />
    <DRAM bytesPerCycle={16} latency={450} />
  </GPU>
);

/** ~2017: 4 sub-partitions, 32 B sectors, independent thread scheduling, first tensor cores. */
export const Volta = (
  <GPU name="Volta-like" era="Volta-era (2017)" sms={4} clockGHz={1.4}>
    <SM maxWarps={64} maxBlocks={32} registers={65536}>
      <WarpSchedulers count={4} policy="gto" />
      <Divergence model="its" />
      <Coalescer sectorBytes={32} />
      <SharedMemory kb={96} />
      <L1 kb={32} ways={4} latency={28} />
      <TensorCores mmaCycles={16} />
    </SM>
    <L2 kb={1024} latency={200} bytesPerCycle={128} />
    <DRAM bytesPerCycle={32} latency={400} />
  </GPU>
);

/** ~2020: cp.async (copy global→shared without registers), bigger L1/L2. */
export const Ampere = (
  <GPU name="Ampere-like" era="Ampere-era (2020)" sms={4} clockGHz={1.4}>
    <SM maxWarps={64} maxBlocks={32} registers={65536}>
      <WarpSchedulers count={4} policy="gto" />
      <Divergence model="its" />
      <Coalescer sectorBytes={32} />
      <SharedMemory kb={164} />
      <L1 kb={64} ways={4} latency={28} />
      <TensorCores mmaCycles={8} />
      <AsyncCopy />
    </SM>
    <L2 kb={4096} latency={200} bytesPerCycle={128} />
    <DRAM bytesPerCycle={40} latency={400} />
  </GPU>
);

/** ~2022+: TMA bulk tensor copies, faster tensor cores, more bandwidth. */
export const Hopper = (
  <GPU name="Hopper-like" era="Hopper-era (2022+)" sms={4} clockGHz={1.7}>
    <SM maxWarps={64} maxBlocks={32} registers={65536}>
      <WarpSchedulers count={4} policy="gto" />
      <Divergence model="its" />
      <Coalescer sectorBytes={32} />
      <SharedMemory kb={228} />
      <L1 kb={64} ways={4} latency={28} />
      <TensorCores mmaCycles={4} />
      <AsyncCopy tma />
    </SM>
    <L2 kb={8192} latency={220} bytesPerCycle={192} />
    <DRAM bytesPerCycle={64} latency={420} />
  </GPU>
);

/** AMD GCN-style: 64-wide wavefronts executed over a 16-lane SIMD (4 passes). */
export const Wave64 = (
  <GPU name="Wave64" era="GCN-style wavefronts" sms={4} clockGHz={1.4}>
    <SM warpSize={64} simdWidth={16} maxWarps={40} maxBlocks={32} registers={65536}>
      <WarpSchedulers count={4} policy="lrr" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={64} />
      <L1 kb={16} ways={4} latency={40} />
    </SM>
    <L2 kb={1024} latency={220} bytesPerCycle={128} />
    <DRAM bytesPerCycle={32} latency={400} />
  </GPU>
);

/** RDNA-style: native 32-wide waves on a 32-lane SIMD. */
export const Wave32 = (
  <GPU name="Wave32" era="RDNA-style waves" sms={4} clockGHz={1.4}>
    <SM warpSize={32} simdWidth={32} maxWarps={64} maxBlocks={32} registers={65536}>
      <WarpSchedulers count={4} policy="lrr" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={64} />
      <L1 kb={16} ways={4} latency={40} />
    </SM>
    <L2 kb={1024} latency={220} bytesPerCycle={128} />
    <DRAM bytesPerCycle={32} latency={400} />
  </GPU>
);

export const PRESETS = { Classic, Volta, Ampere, Hopper, Wave64, Wave32 };
