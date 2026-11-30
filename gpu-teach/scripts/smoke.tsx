import { EXPERIMENTS } from '../src/experiments';
import { simulate } from '../src/core/gpu';
import { describeGPU } from '../src/dsl/components';
import { PRESETS } from '../src/dsl/presets';
import { PRESET_NAMES, WORKLOADS } from '../src/optimize';
import { validate } from './groundTruth';

for (const e of EXPERIMENTS) {
  console.log(`\n== ${e.title}`);
  for (const r of e.runs()) {
    const t0 = performance.now();
    try {
      const s = simulate(r.gpu, r.kernel);
      const pct = (x: number | null) => (x === null ? '  -  ' : (x * 100).toFixed(0).padStart(4) + '%');
      console.log(
        r.label.padEnd(30), String(s.cycles).padStart(8), 'cyc',
        'issue', pct(s.issueUtilization), 'simd', pct(s.simdEfficiency), 'coal', pct(s.coalescingEfficiency),
        'L1', pct(s.l1HitRate), 'dram', pct(s.dramUtilization), 'occ', pct(s.occupancy.fraction),
        'bank', s.bankConflictCycles, `(${(performance.now() - t0).toFixed(0)}ms)`,
        JSON.stringify(Object.fromEntries(Object.entries(s.stalls).map(([k, v]) => [k[0], v]))),
      );
    } catch (err) { console.log(r.label.padEnd(30), 'ERR', (err as Error).message); }
  }
}

// Optimize tab: every ladder must build for every preset (simulating them all is slow).
let ladders = 0;
for (const p of PRESET_NAMES) for (const w of WORKLOADS) {
  const cfg = describeGPU(PRESETS[p]);
  if (!w.steps(cfg).length) throw new Error(`empty ladder: ${p} / ${w.id}`);
  w.notes?.(cfg); ladders++;
}
console.log(`\n== Optimize: ${ladders} ladders built`);

// The measured preset must keep matching the recorded hardware results.
if (!validate()) throw new Error('RTX3080 preset no longer matches ground-truth/results/rtx3080.json');
