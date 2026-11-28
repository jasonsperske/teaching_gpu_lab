import { EXPERIMENTS } from '../src/experiments';
import { simulate } from '../src/core/gpu';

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
