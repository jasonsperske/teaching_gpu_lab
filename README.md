# GPU Teaching Lab

An interactive, in-browser lab for learning how GPUs actually spend their cycles.

GPU Teaching Lab is a **cycle-level GPU timing model** written in TypeScript, with a React UI on top. You pick a kernel and a piece of hardware (or describe your own hardware in JSX), and it simulates warp by warp and cycle by cycle where the time goes: stalls, divergence, uncoalesced memory, bank conflicts, occupancy limits, cache misses, and so on.

It ships with hardware presets in the spirit of **NVIDIA** (Fermi through Hopper), **AMD** (GCN wave64 and RDNA wave32), **Intel Arc** (Alchemist and Battlemage), **Apple silicon** (M1 and M5), **Qualcomm Adreno** (6xx and 7xx) and **Broadcom VideoCore** (the Raspberry Pi GPUs). Two concept designs bracket them: a **minimal GPU** you could build from an FPGA and an SDRAM chip, and a speculative **future GPU** with features aimed at today's limits.

It's meant for students, instructors, and anyone who has read "coalesce your loads" or "avoid divergence" and wants to *see* why it matters. Every design choice is a small, swappable object, so you can change one thing and compare two hardware generations side by side.

> Everything runs in your browser. There's no server: simulations run in a Web Worker, and the whole app builds to one static `index.html`.

## Using the lab

Open the hosted version (see [Deploying to GitHub Pages](#deploying-to-github-pages)) or run it locally (below). The UI has five tabs:

| Tab | What it's for |
| --- | --- |
| **Experiments** | Curated A/B comparisons that each isolate one idea: memory coalescing, branch divergence, shared-memory bank conflicts, occupancy & latency hiding, warp scheduling & caches, tensor cores / cp.async / TMA, the same kernel on four generations, wave32 vs wave64, Intel sub-group widths, VideoCore's tiny register file, one kernel across six vendors, Apple vs Adreno warp width, Apple's Neural Accelerators, the minimal-vs-future extremes, and lane compaction. |
| **Optimize** | Pick any GPU and a workload (streaming memory, branchy code, shared-memory tiles, latency hiding, matrix multiply). The lab builds an optimization ladder sized to that GPU, simulates each step, and lists the GPU's key numbers and vendor-specific tuning tips. Every step shows what the code looks like in C (OpenCL C), C++ (CUDA), Python (Numba / Triton) and Rust (rust-gpu). |
| **Playground** | Change the hardware knobs (schedulers, divergence model, caches, warp width, and more) and the kernel parameters yourself, then watch the results update. |
| **Op codes** | Every instruction in the model's ISA, with its actual timing code and a per-instruction trace from a one-warp probe kernel. |
| **How it works** | An architecture overview, what the model leaves out, and where leading-edge features (clusters/DSMEM, warp specialization, FP4, chiplets, …) would plug in. |

A good way in: start with **Experiments → Memory coalescing**, read the explanation, compare the two result columns, then open **Playground** and try to reproduce the effect yourself. When you want to know how to tune for a particular GPU, open **Optimize**.

### Suggested classroom use

- **Lecture demo:** project an experiment and walk through why the cycle counts differ.
- **Lab assignment:** ask students to predict the result of a Playground configuration before running it, then explain any gap.
- **Extension project:** have students add a scheduling policy, divergence scheme, or opcode (see [`gpu-teach/README.md`](gpu-teach/README.md)) and design an experiment that shows its effect.

## Running locally

Requires [Node.js](https://nodejs.org/) 20 or newer.

```bash
cd gpu-teach
npm install
npm run dev      # start the interactive lab at http://localhost:5173
npm run smoke    # run every experiment in Node and print a results table
npm run build    # produce a single self-contained dist/index.html
```

You can open `gpu-teach/dist/index.html` straight from disk, or copy it to any static host. All asset paths are relative, so it works at a domain root or under a sub-path.

## Deploying to GitHub Pages

The repository includes a workflow (`.github/workflows/deploy.yml`) that builds the lab, runs the smoke test, and publishes it to GitHub Pages.

1. Push this repository to GitHub.
2. In the repository, go to **Settings → Pages** and set **Source** to **GitHub Actions**.
3. Push to `main`, or run the workflow manually from the **Actions** tab.

The site is published at `https://<your-user>.github.io/<your-repo>/`.

To host it anywhere else (Netlify, Cloudflare Pages, S3, a university web directory, …), run `npm run build` and upload `gpu-teach/dist/`.

## Customizing and extending

The simulator core (`gpu-teach/src/core/`) has no React dependency. Hardware is described with JSX components such as `<GPU>`, `<SM>`, `<L1>`, and `<TensorCores>`, and a component you leave out is hardware the GPU doesn't have. See [`gpu-teach/README.md`](gpu-teach/README.md) for the source layout, the hardware DSL, how opcodes are defined, and how to add new policies, instructions, and experiments.

## Limitations

This is a teaching model, not a validated simulator. It doesn't compute data values. It uses one scoreboard per path and has no instruction cache, write-back L2, DRAM row buffers, or network-on-chip. Preset numbers are illustrative, not taken from vendor datasheets, except for **RTX 3080 (measured)**, which is calibrated to microbenchmarks of a real card. See [`ground-truth/`](ground-truth/README.md) for the measurements, what matches, and what still doesn't.

## License

[MIT](LICENSE) © 2026 Jason Sperske
