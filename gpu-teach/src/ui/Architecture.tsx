import { PRESETS } from '../dsl/presets';

const KERNEL_SNIPPET = `// A kernel is TypeScript: addresses and branch conditions are
// functions of each thread's coordinates.
export function vectorAdd(stride = 1): Kernel {
  const n = 64 * 256;
  const idx = (t) => ((t.gtid + t.i * n) * stride) * 4;
  return {
    name: 'vectorAdd', gridDim: 64, blockDim: 256,
    regsPerThread: 32, smemPerBlock: 0,
    body: [I.loop(4, [
      I.ld('a', (t) => A + idx(t)),
      I.ld('b', (t) => B + idx(t)),
      I.fma('c', 'a', 'b'),
      I.st((t) => C + idx(t), ['c']),
    ])],
  };
}`;

const DIVERGENCE_SNIPPET = `// The ONLY difference between pre-Volta and Volta+ divergence:
export const SIMT_STACK = {
  issuable: (paths) => [newest(paths.filter(notParked))],
};
export const INDEPENDENT_THREAD_SCHEDULING = {
  issuable: (paths) => paths.filter(notParked),
};`;

const FRONTIER: [string, string][] = [
  ['Thread block clusters & distributed shared memory', 'Hopper lets blocks in a cluster read each other\'s shared memory. To model it, add a cluster level above the block and route ld.shared to a remote SM with extra latency.'],
  ['Warp specialization', 'Producer warps only issue TMA copies and consumer warps only run mma, handing tiles off through mbarriers. You can write this today with the `if (t.warp === 0)` pattern. The next step is per-stage barriers instead of block-wide `bar`.'],
  ['Tensor memory & 2-SM MMA', 'Blackwell-generation tensor cores keep accumulators in dedicated tensor memory instead of registers, and can pair SMs on one MMA. To model it, take accumulators out of the register count and add a pairing rule to the tensor unit.'],
  ['Low-precision formats (FP8/FP6/FP4)', 'Narrower formats raise mma throughput and shrink tile bytes. In this model that means scaling mmaCycles and tile sizes by element width.'],
  ['Dual issue / VOPD', 'RDNA 3 can issue two independent ALU ops per cycle from one wave. To model it, let a scheduler issue a second instruction when it has no dependency on the first.'],
  ['Dynamic register & cache allocation', 'Apple\'s Dynamic Caching and similar ideas allocate registers on demand instead of at launch, which changes the occupancy calculation from static to runtime.'],
  ['Chiplets & NUMA memory', 'MI300-class parts split L2/last-level cache across dies. You would add several MemorySystems with a cross-die latency penalty.'],
];

export function Architecture() {
  return (
    <article className="exp">
      <h2>How the model works</h2>
      <p>The simulator is a cycle-level timing model. On every cycle, every warp scheduler on every SM tries to issue one instruction from one warp. It can't issue if the operands aren't ready (the scoreboard), if the functional unit is busy, or if the warp is waiting at a barrier. Memory instructions turn 32 lane addresses into sectors, look them up in L1 and L2, and queue at a bandwidth-limited DRAM pipe. The model never computes data values, only timing.</p>

      <h3>Hardware is JSX</h3>
      <p>Each preset below is a <code>&lt;GPU&gt;</code> element rendered as-is. <code>describeGPU()</code> walks the same tree to build the simulator's config. If a component is missing, so is the hardware: no <code>&lt;TensorCores/&gt;</code> means no tensor cores.</p>
      <div className="arch-grid">
        {Object.entries(PRESETS).map(([k, el]) => <div key={k}>{el}</div>)}
      </div>

      <h3>Kernels are TypeScript</h3>
      <pre className="code">{KERNEL_SNIPPET}</pre>

      <h3>Design choices are small swappable objects</h3>
      <p>Divergence models and warp-scheduling policies are plain objects with one method each, so the difference between hardware generations fits on one screen:</p>
      <pre className="code">{DIVERGENCE_SNIPPET}</pre>

      <h3>Modelled here</h3>
      <ul>
        <li>Warp scheduling (round robin, greedy-then-oldest) across multiple schedulers per SM</li>
        <li>Divergence via SIMT reconvergence stack vs independent thread scheduling</li>
        <li>Warp width (8–64) and SIMD width (multi-pass execution)</li>
        <li>Lane compaction (speculative, used by the Future concept): diverged paths only spend SIMD passes on active lanes</li>
        <li>Coalescing into 16–128 B transactions; sectored set-associative L1 and L2</li>
        <li>Bandwidth-limited L2 and DRAM, which is where memory-bound behaviour comes from</li>
        <li>Shared-memory banks, broadcast, and multi-phase wide accesses</li>
        <li>Occupancy from registers, shared memory, warp and block slots</li>
        <li>Tensor cores, cp.async, TMA bulk copies, and staged async waits</li>
      </ul>

      <h3>The leading edge, and how you'd add it</h3>
      <div className="frontier">
        {FRONTIER.map(([t, d]) => <div key={t}><strong>{t}</strong><p>{d}</p></div>)}
      </div>
      <p className="muted small">Preset numbers are illustrative and scaled down to a few SMs, except RTX 3080, which is scaled down but measured on a real card. The model keeps the shape of each design (which features exist, which way each knob moved) but not datasheet accuracy.</p>
    </article>
  );
}
