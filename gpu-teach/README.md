# GPU Teaching Lab

A cycle-level GPU timing model. Hardware is described in **JSX**, kernels and core logic are plain **TypeScript**, and every design choice is a small swappable object, so you can compare generations side by side.

```bash
npm install
npm run dev      # interactive lab
npm run smoke    # run every experiment in Node and print a table
npm run validate # compare the RTX3080 preset with measurements of a real card
npm run build    # single-file dist/index.html (deployable to any static host)
```

## Layout

```
src/core/            ← the simulator (no React)
  isa.ts             tiny ISA + compile(): structured if/loop → flat program with reconvergence pcs
  ops.ts             the opcode table: one OpcodeDef per instruction with ALL its timing logic
  config.ts          GPUConfig: every knob, as plain data
  divergence.ts      SIMT stack vs independent thread scheduling (one method differs)
  scheduler.ts       loose round robin vs greedy-then-oldest
  memory.ts          coalescing, sectored LRU caches, bank conflicts, bandwidth channels
  occupancy.ts       registers / smem / warp / block limits
  sm.ts              per-cycle issue logic, scoreboard, functional units, stall accounting
  gpu.ts             block dispatch, main loop, fast-forward, results
  kernels.ts         kernels that each isolate one idea
src/dsl/
  components.tsx     <GPU> <SM> <WarpSchedulers> <Divergence> <Coalescer> <SharedMemory>
                     <L1> <TensorCores> <AsyncCopy> <L2> <DRAM>, plus describeGPU()
  presets.tsx        NVIDIA: Classic (Fermi-era), Volta-, Ampere-, Hopper-like,
                     RTX3080 (measured; see ../ground-truth)
                     AMD: Wave64 (GCN), Wave32 (RDNA)
                     Intel: Arc Alchemist-, Battlemage-like
                     Broadcom: VideoCore IV-, VideoCore VII-like
                     Apple: M1-, M5-like
                     Qualcomm: Adreno 6xx-, Adreno 7xx-like
                     Concepts: Minimal FPGA GPU, Future concept (with lane compaction)
src/experiments.tsx  curated A/B comparisons
src/optimize.ts      per-GPU optimization ladders, design numbers and vendor tips (Optimize tab)
src/codeExamples.ts  each ladder step in OpenCL C, CUDA C++, Numba/Triton and rust-gpu
src/ui/              lab UI; simulations run in a Web Worker
```

## Vendor mapping

The model uses NVIDIA vocabulary (SM, warp, shared memory), but each concept maps onto the other vendors' hardware:

| Model | NVIDIA | AMD | Intel Arc | Apple | Qualcomm Adreno | Broadcom VideoCore |
| --- | --- | --- | --- | --- | --- | --- |
| SM | SM | CU / WGP | Xe-core | GPU core | shader processor (SP) | slice (4 QPUs) |
| scheduler | SM sub-partition | SIMD | vector engine (XVE) | SIMD scheduler | wave scheduler | QPU |
| warp | warp (32) | wavefront (32/64) | sub-group (8/16/32) | SIMD-group (32) | wave (64, or 128 for half precision) | 16-wide QPU thread |
| `simdWidth` | 32 | 16 (GCN) / 32 (RDNA) | 8 (Xe-HPG) / 16 (Xe2) | 32 | 64 | 4 |
| shared memory | shared memory | LDS | SLM | threadgroup memory (32 KB) | local memory (LM) | VPM (IV) / emulated in memory (VII) |
| L2 | L2 | L2 | L2 | L2 (+ system-level cache, not modeled) | UCHE | L2 |
| tensor cores | tensor cores | (not modeled) | XMX | Neural Accelerators (M5+) | — | — |

VideoCore has only 4096 registers per slice, so most desktop-sized kernels don't fit; the real compiler would spill registers. The kernel list includes 16-register variants that fit.

## Concept designs

Two presets are deliberately not real products:

- **Minimal FPGA GPU**: about the smallest design that still runs SIMT code, buildable from off-the-shelf parts. It's an FPGA (DSP slices as 4 FMA lanes, block RAM for registers, shared memory and cache) plus one 16-bit SDRAM chip at 100 MHz. It has 8-thread warps, one round-robin scheduler and a reconvergence stack. Open designs such as Vortex and tiny-gpu have the same shape.
- **Future concept**: a speculative design aimed at today's limits. It has 3D-stacked DRAM, a 1 MB register file and 128 warp slots per SM, large unified L1/shared memory, fast matrix units with TMA, and **lane compaction**. Compaction is a mechanism added to the simulator for this preset: with `<Divergence compaction />`, a diverged path takes `ceil(activeLanes / simdWidth)` passes instead of `warpSize / simdWidth`.

## Defining hardware

```tsx
const MyGPU = (
  <GPU name="My GPU" sms={4}>
    <SM maxWarps={64} registers={65536}>
      <WarpSchedulers count={4} policy="gto" />
      <Divergence model="its" />
      <Coalescer sectorBytes={32} />
      <SharedMemory kb={228} />
      <L1 kb={64} />
      <TensorCores mmaCycles={4} />
      <AsyncCopy tma />
    </SM>
    <L2 kb={8192} />
    <DRAM bytesPerCycle={64} />
  </GPU>
);

simulate(describeGPU(MyGPU), gemmTile('tensor+tma'));
```

Leave a component out and the hardware doesn't have it. Rendering `<GPU>` draws an architecture card.

## Op codes

Every instruction is one entry in `src/core/ops.ts`:

```ts
export const FMA: OpcodeDef<'fma'> = {
  op: 'fma', group: 'Arithmetic', unit: 'alu',
  execute(s, env) {
    env.occupy('alu', env.passes);
    env.setReg(s.dst, env.cycle + env.cfg.sm.aluLatency + env.passes - 1, false);
  },
};
```

The SM checks the scoreboard and the unit, then calls `execute`, which only touches the machine through `OpEnv`. Code between `// #region` markers (in ops, sm, memory, divergence, isa) is bundled with `?raw` and shown verbatim in the lab's **Op codes** tab. That tab also runs a one-warp probe kernel per opcode through `simulate(..., { trace })` and draws the per-instruction trace. Probes and patterns live in `src/opcodeDocs.ts`.

To add an opcode: add a `Stmt` variant in `isa.ts`, an `OpcodeDef` in `ops.ts` wrapped in a region, and an entry in `opcodeDocs.ts`.

## Adding a design alternative

- **New scheduling policy:** add an object with `order(warps, last)` to `scheduler.ts` (for example two-level or cache-conscious scheduling).
- **New divergence scheme:** add an object with `issuable(paths)` to `divergence.ts`.
- **New instruction / unit:** see *Op codes* above.
- **New experiment:** append to `EXPERIMENTS`. Change one variable per comparison.
- **New optimization workload:** append to `WORKLOADS` in `src/optimize.ts`. `steps(cfg)` returns a baseline and then one fix per step, sized from the GPU's config. Give each step a `StepId` and add its snippets to `CODE` in `src/codeExamples.ts`; TypeScript requires all four languages for every step.

## What the model leaves out

It doesn't compute data values, and it uses one scoreboard per path, no instruction cache, no write-back L2, no DRAM row buffers, and no NoC. Preset numbers are illustrative, not from datasheets, except RTX3080, which is measured (`../ground-truth`). The **How it works** tab lists leading-edge features (clusters/DSMEM, warp specialization, tensor memory, FP4, dual issue, dynamic caching, chiplets) and where each one would plug in.

## License

MIT, see [../LICENSE](../LICENSE).
