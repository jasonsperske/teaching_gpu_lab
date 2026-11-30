# Ground truth

Microbenchmarks that measure the constants the simulator models, plus recorded results from real cards.

```bash
nvcc -O3 -arch=sm_86 bench.cu -o bench && ./bench > results/rtx3080.json   # needs an NVIDIA GPU with 8 GB+ free
cd ../gpu-teach && npm run validate                                        # no GPU needed; also runs in `npm run smoke`
```

`bench.cu` times single blocks with `clock64()` (SM cycles), so it needs no profiler permissions. Results here: RTX 3080 12 GB (GA102, 70 SMs), nvcc 12.4, driver 580, with the desktop running on the same card.

## Divergence

With real branches, both sides ran one after the other: dependent loads on alternating lanes took 2.0x one side, for L2 hits (247 to 494 cycles/step) and cold DRAM (528 to 1057), and memory against math was also serial. That matches the model's SIMT stack, not its ITS mode, so ITS in the lab is a best case. This doesn't show the hardware can't interleave: only GA102 and nvcc 12.4 were tested. Small if/else bodies are if-converted to predicated code, which is a different case.

## Known gaps

`npm run validate` prints these as `GAP`; the model doesn't fix them:

- A conflict-free shared load takes about 2 cycles (16-lane LSU); the model assumes 1.
- Each extra bank conflict adds 2 cycles of latency; the model adds 1.
- Stride 32 is slower than the model says (no DRAM row buffers or TLB).

## Caveats

- Throughput is measured with 4 warps (one per scheduler). At higher warp counts FMA throughput read lower (about 2.4-2.7/cycle at 32 warps); the cause isn't known.
- Boost clock varied between runs (1.80 and 2.03 GHz), so bandwidth is compared in GB/s. Cycle counts repeated to about 1%.
- The integer rate makes `alu` ops hold the scheduler's ALU for 2 passes. Real hardware may issue FMAs alongside; mixed code wasn't measured.
- Tensor-core numbers are for m16n8k16 FP16. FP32 accumulate (32 cycles) is what the preset uses; FP16 accumulate is 16.
- L1 and shared memory share 128 KB, but the preset gives them fixed sizes (96 and 99 KB).
- Not measured: GTO vs LRR, cp.async, Volta, A100, Hopper, or any other vendor. Those presets keep the old barrier, SFU and integer costs (defaults in `config.ts`).
