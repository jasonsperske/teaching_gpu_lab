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

/*
 * Intel Arc. An Xe-core plays the role of an SM: its vector engines (XVEs)
 * each issue for their own hardware threads, so each XVE is one "scheduler"
 * here. Kernels are compiled to a sub-group (Intel's word for a warp) of
 * 8, 16 or 32 lanes; 16 is the common choice and is what we model. Intel
 * uses per-channel execution masks with structured if/else/endif, which
 * behaves like a SIMT stack, and an age-based thread arbiter (≈ GTO).
 * XMX matrix engines are Intel's tensor cores.
 */

/** Xe-HPG (Arc A-series, 2022): 16 XVEs × SIMD8, so a 16-lane sub-group takes 2 passes. */
export const ArcAlchemist = (
  <GPU name="Arc Alchemist-like" era="Intel Xe-HPG (2022)" sms={4} clockGHz={2.1}>
    <SM warpSize={16} simdWidth={8} maxWarps={128} maxBlocks={32} registers={131072}>
      <WarpSchedulers count={16} policy="gto" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={128} banks={16} />
      <L1 kb={64} lineBytes={64} ways={4} latency={32} />
      <TensorCores mmaCycles={8} />
    </SM>
    <L2 kb={16384} lineBytes={64} latency={240} bytesPerCycle={128} />
    <DRAM bytesPerCycle={32} latency={450} />
  </GPU>
);

/** Xe2-HPG (Arc B-series, 2024): 8 wider XVEs × native SIMD16, so a sub-group issues in 1 pass. */
export const ArcBattlemage = (
  <GPU name="Arc Battlemage-like" era="Intel Xe2-HPG (2024)" sms={4} clockGHz={2.6}>
    <SM warpSize={16} simdWidth={16} maxWarps={64} maxBlocks={32} registers={131072}>
      <WarpSchedulers count={8} policy="gto" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={128} banks={16} />
      <L1 kb={128} lineBytes={64} ways={4} latency={30} />
      <TensorCores mmaCycles={4} />
    </SM>
    <L2 kb={16384} lineBytes={64} latency={220} bytesPerCycle={160} />
    <DRAM bytesPerCycle={40} latency={420} />
  </GPU>
);

/*
 * Broadcom VideoCore (Raspberry Pi). A "slice" of 4 QPUs plays the role of
 * an SM, and each QPU is one scheduler. A QPU is 16-wide SIMD built from a
 * 4-lane physical ALU, so every instruction takes 4 passes. Each QPU has one
 * 64-entry register file per lane, split between its hardware threads
 * (1, 2 or 4 of them), so the register file is tiny: 4 QPUs × 64 × 16 lanes
 * = 4096 registers per slice. That's why big desktop-style blocks often don't
 * fit, and the real compiler spills to memory instead. There's no ITS, no
 * tensor unit and no async copy. DRAM is LPDDR shared with the CPU.
 */

/** VideoCore IV (Pi 1–3, 2012): 2 threads per QPU, VPM as a small scratchpad, L2 but no L1 data cache. */
export const VideoCoreIV = (
  <GPU name="VideoCore IV-like" era="Broadcom VideoCore IV (2012)" sms={3} clockGHz={0.4}>
    <SM warpSize={16} simdWidth={4} maxWarps={8} maxBlocks={4} registers={4096}>
      <WarpSchedulers count={4} policy="lrr" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={12} banks={16} latency={40} />
    </SM>
    <L2 kb={128} lineBytes={64} latency={60} bytesPerCycle={32} />
    <DRAM bytesPerCycle={8} latency={120} />
  </GPU>
);

/**
 * VideoCore VII (Pi 5, 2023; VideoCore VI in the Pi 4 is the same design with
 * 2 slices): up to 4 threads per QPU and a TMU cache per slice. Compute
 * shared memory has no dedicated SRAM; the driver backs it with ordinary
 * memory through the TMU, so its latency is close to an L2 hit.
 */
export const VideoCoreVII = (
  <GPU name="VideoCore VII-like" era="Broadcom VideoCore VII (2023)" sms={3} clockGHz={0.8}>
    <SM warpSize={16} simdWidth={4} maxWarps={16} maxBlocks={8} registers={4096}>
      <WarpSchedulers count={4} policy="lrr" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={16} banks={16} latency={90} />
      <L1 kb={16} lineBytes={64} ways={4} latency={24} />
    </SM>
    <L2 kb={256} lineBytes={64} latency={90} bytesPerCycle={32} />
    <DRAM bytesPerCycle={16} latency={150} />
  </GPU>
);

export const PRESETS = { Classic, Volta, Ampere, Hopper, Wave64, Wave32, ArcAlchemist, ArcBattlemage, VideoCoreIV, VideoCoreVII };
