/**
 * presets.tsx — GPUs "in the spirit of" real generations.
 *
 * Except for RTX3080, the numbers are illustrative, not datasheet values. Every preset is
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

/**
 * The one MEASURED preset: an RTX 3080 12 GB (GA102), from the microbenchmarks
 * in ground-truth/. `npm run validate` checks it against the recorded results.
 *  - 4 of the card's 70 SMs, with 4/70 of its DRAM and L2 bandwidth (868 and
 *    2571 GB/s at 1.8 GHz). L2 capacity is the full 6 MB.
 *  - divergence is 'simt-stack' because that is how this card TIMES: both
 *    sides of a divergent branch ran one after the other in every real-branch
 *    test. The hardware itself supports independent thread scheduling.
 *  - mmaCycles is 32: m16n8k16 FP16 with FP32 accumulate (FP16 accumulate: 16).
 *  - L1 and shared memory share 128 KB; L1 was flat up to 96 KB with none used.
 *  - DRAM latency is on top of L2 latency: 236 + 291 = 527 cycles in total.
 */
export const RTX3080 = (
  <GPU name="RTX 3080 (measured)" era="Ampere GA102 (2020), measured" sms={4} clockGHz={1.8}>
    <SM maxWarps={48} maxBlocks={16} registers={65536} aluLatency={4} sfuLatency={17} intPasses={2} sfuPasses={8} barrier={{ base: 22, perWarp: 1.75 }}>
      <WarpSchedulers count={4} policy="gto" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={32} />
      <SharedMemory kb={99} latency={23} />
      <L1 kb={96} ways={4} latency={33} />
      <TensorCores mmaCycles={32} />
      <AsyncCopy />
    </SM>
    <L2 kb={6144} latency={236} bytesPerCycle={82} />
    <DRAM bytesPerCycle={28} latency={291} />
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

/*
 * Apple silicon. A GPU core plays the role of an SM: 4 schedulers, each
 * driving a 32-wide SIMD, executing 32-thread SIMD-groups. Divergence uses a
 * per-thread execution mask managed by the compiler (SIMT-stack-like).
 * Threadgroup memory is capped at 32 KB per threadgroup by Metal. Memory is
 * unified LPDDR shared with the CPU, with a system-level cache behind the L2
 * that isn't modeled. M3+ "Dynamic Caching" (registers allocated at run time)
 * isn't modeled either; see the How it works tab.
 */

/** M1-era (2020): simdgroup_matrix runs on the ordinary ALUs, so there are no tensor cores. */
export const AppleM1 = (
  <GPU name="Apple M1-like" era="Apple silicon, M1 (2020)" sms={4} clockGHz={1.3}>
    <SM warpSize={32} simdWidth={32} maxWarps={96} maxBlocks={24} registers={65536}>
      <WarpSchedulers count={4} policy="gto" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={32} banks={32} />
      <L1 kb={8} lineBytes={128} ways={4} latency={36} />
    </SM>
    <L2 kb={1024} latency={220} bytesPerCycle={96} />
    <DRAM bytesPerCycle={24} latency={450} />
  </GPU>
);

/** M5-era (2025): a Neural Accelerator (matrix unit) in every GPU core, bigger caches, more bandwidth. */
export const AppleM5 = (
  <GPU name="Apple M5-like" era="Apple silicon, M5 (2025)" sms={4} clockGHz={1.6}>
    <SM warpSize={32} simdWidth={32} maxWarps={96} maxBlocks={24} registers={65536}>
      <WarpSchedulers count={4} policy="gto" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={32} banks={32} />
      <L1 kb={16} lineBytes={128} ways={4} latency={32} />
      <TensorCores mmaCycles={8} />
    </SM>
    <L2 kb={4096} latency={200} bytesPerCycle={128} />
    <DRAM bytesPerCycle={40} latency={420} />
  </GPU>
);

/*
 * Qualcomm Adreno (Snapdragon). A shader processor (SP) plays the role of an
 * SM. Adreno runs 64-thread waves for full-precision code (128 for
 * half precision, which the model doesn't distinguish), so divergence has
 * wave64 granularity like AMD GCN. Each SP has local memory (LM) for compute
 * and a small L1; UCHE is the shared L2. The large on-chip GMEM is for
 * tile-based rendering and isn't used by compute, so it isn't modeled.
 */

/** Adreno 6xx (Snapdragon 845–888, 2018–2021). */
export const Adreno6xx = (
  <GPU name="Adreno 6xx-like" era="Qualcomm Adreno 6xx (2018)" sms={2} clockGHz={0.6}>
    <SM warpSize={64} simdWidth={64} maxWarps={16} maxBlocks={8} registers={32768}>
      <WarpSchedulers count={2} policy="lrr" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={32} banks={32} />
      <L1 kb={16} lineBytes={64} ways={4} latency={40} />
    </SM>
    <L2 kb={256} lineBytes={64} latency={150} bytesPerCycle={64} />
    <DRAM bytesPerCycle={32} latency={400} />
  </GPU>
);

/** Adreno 7xx (Snapdragon 8 Gen 1–3, 2021–2023): more SPs, bigger register file and caches. */
export const Adreno7xx = (
  <GPU name="Adreno 7xx-like" era="Qualcomm Adreno 7xx (2022)" sms={4} clockGHz={0.9}>
    <SM warpSize={64} simdWidth={64} maxWarps={32} maxBlocks={16} registers={65536}>
      <WarpSchedulers count={2} policy="lrr" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={64} />
      <SharedMemory kb={32} banks={32} />
      <L1 kb={32} lineBytes={64} ways={4} latency={36} />
    </SM>
    <L2 kb={1024} lineBytes={64} latency={150} bytesPerCycle={96} />
    <DRAM bytesPerCycle={40} latency={400} />
  </GPU>
);

/*
 * Two concept designs at the extremes. Neither is a real product.
 */

/**
 * Minimal: about the smallest thing that still runs SIMT code, built from
 * off-the-shelf parts. An FPGA provides the logic: a few DSP slices are the
 * FMA lanes, and block RAM holds the register file, shared memory and a small
 * cache. One 16-bit SDR SDRAM chip at 100 MHz is global memory (~2 bytes per
 * cycle, 16-byte bursts). One round-robin scheduler and a reconvergence stack
 * are the least control logic that still handles branches. Open designs such
 * as Vortex (RISC-V GPGPU) and tiny-gpu show what this looks like in RTL.
 * Because the clock is slow, a DRAM access is only ~12 cycles, so a handful
 * of warps hides it; bandwidth is the wall.
 */
export const Minimal = (
  <GPU name="Minimal FPGA GPU" era="Concept: off-the-shelf parts" sms={1} clockGHz={0.1}>
    <SM warpSize={8} simdWidth={4} maxWarps={8} maxBlocks={2} registers={2048} sfuLatency={32}>
      <WarpSchedulers count={1} policy="lrr" />
      <Divergence model="simt-stack" />
      <Coalescer sectorBytes={16} />
      <SharedMemory kb={8} banks={4} latency={2} />
    </SM>
    <L2 kb={16} lineBytes={32} ways={2} latency={3} bytesPerCycle={8} />
    <DRAM bytesPerCycle={2} latency={12} />
  </GPU>
);

/**
 * Future: a speculative design that pushes on today's limits.
 *  - Lane compaction (new mechanism): warps are 32 wide but execute on
 *    8-lane SIMDs, and a diverged path only spends passes on its active
 *    lanes, so divergence stops wasting ALU time.
 *  - 3D-stacked DRAM on the logic die: far more bandwidth per SM and lower
 *    latency than HBM beside the die.
 *  - 1 MB register file and 128 warp slots per SM, so register pressure
 *    rarely limits occupancy.
 *  - Large unified L1/shared memory, a big L2, fast matrix units and TMA.
 */
export const Future = (
  <GPU name="Future concept" era="Concept: 2030s speculation" sms={4} clockGHz={2.0}>
    <SM warpSize={32} simdWidth={8} maxWarps={128} maxBlocks={64} registers={262144}>
      <WarpSchedulers count={16} policy="gto" />
      <Divergence model="its" compaction />
      <Coalescer sectorBytes={32} />
      <SharedMemory kb={512} banks={64} />
      <L1 kb={256} ways={8} latency={20} />
      <TensorCores mmaCycles={2} />
      <AsyncCopy tma />
    </SM>
    <L2 kb={65536} latency={180} bytesPerCycle={512} />
    <DRAM bytesPerCycle={256} latency={250} />
  </GPU>
);

export const PRESETS = { Minimal, Classic, Volta, Ampere, RTX3080, Hopper, Wave64, Wave32, ArcAlchemist, ArcBattlemage, VideoCoreIV, VideoCoreVII, AppleM1, AppleM5, Adreno6xx, Adreno7xx, Future };
