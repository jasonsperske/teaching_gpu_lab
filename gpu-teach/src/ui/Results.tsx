import type { SimResult } from '../core/gpu';
import { STALL_ORDER, type StallReason } from '../core/sm';
import type { Metric } from '../experiments';

export type Slot = SimResult | Error | null;

const pct = (x: number | null) => (x === null ? '—' : `${Math.round(x * 100)}%`);
const kcyc = (n: number) => (n >= 10000 ? `${(n / 1000).toFixed(n >= 100000 ? 0 : 1)}k` : String(n));

export const METRIC_LABEL: Record<Metric, string> = {
  cycles: 'Cycles',
  time: 'Wall time',
  coalescingEfficiency: 'Bytes used / moved',
  simdEfficiency: 'Active lanes',
  l1HitRate: 'L1 hit rate',
  bankConflictCycles: 'Bank-conflict cycles',
  occupancy: 'Resident warps / SM',
  dramUtilization: 'DRAM bandwidth used',
  issueUtilization: 'Issue slots used',
};

export function formatMetric(m: Metric, r: SimResult): string {
  switch (m) {
    case 'cycles': return kcyc(r.cycles);
    case 'time': return r.microseconds >= 1000 ? `${(r.microseconds / 1000).toFixed(1)} ms` : `${r.microseconds.toFixed(1)} µs`;
    case 'coalescingEfficiency': return pct(r.coalescingEfficiency);
    case 'simdEfficiency': return pct(r.simdEfficiency);
    case 'l1HitRate': return pct(r.l1HitRate);
    case 'bankConflictCycles': return kcyc(r.bankConflictCycles);
    case 'occupancy': return `${r.occupancy.residentWarps} (${r.occupancy.limiter === 'sharedMemory' ? 'smem' : r.occupancy.limiter})`;
    case 'dramUtilization': return pct(r.dramUtilization);
    case 'issueUtilization': return pct(r.issueUtilization);
  }
}

export const STALL_LABEL: Record<StallReason | 'issued', string> = {
  issued: 'issuing',
  memory: 'waiting on memory',
  async: 'waiting on async copy',
  dependency: 'waiting on ALU result',
  pipe: 'unit busy',
  barrier: 'at barrier',
  idle: 'no warps',
};

/** Bars compare cycles by default, or wall time (`by="time"`) when clocks differ. */
export function TimeBars({ labels, results, by = 'cycles' }: { labels: string[]; results: Slot[]; by?: 'cycles' | 'time' }) {
  const val = (r: SimResult) => (by === 'time' ? r.microseconds : r.cycles);
  const ok = results.filter((r): r is SimResult => !!r && !(r instanceof Error));
  const max = Math.max(Number.MIN_VALUE, ...ok.map(val));
  const base = results[0] && !(results[0] instanceof Error) ? val(results[0] as SimResult) : null;
  return (
    <div className="bars">
      {labels.map((l, i) => {
        const r = results[i];
        return (
          <div className="bar-row" key={i}>
            <div className="bar-label">{l}</div>
            <div className="bar-track">
              {r === null && <div className="bar-pending">simulating…</div>}
              {r instanceof Error && <div className="bar-error">{r.message}</div>}
              {r && !(r instanceof Error) && (
                <>
                  <div className="bar-fill" style={{ width: `${Math.max(1.5, (val(r) / max) * 100)}%` }} />
                  <span className="bar-value">
                    {by === 'time' ? formatMetric('time', r) : `${kcyc(r.cycles)} cyc`}
                    {base && i > 0 && <em> · {base / val(r) >= 1 ? `${(base / val(r)).toFixed(1)}× faster` : `${(val(r) / base).toFixed(1)}× slower`}</em>}
                  </span>
                </>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function MetricTable({ labels, results, metrics }: { labels: string[]; results: Slot[]; metrics: Metric[] }) {
  const ms = metrics.filter((m) => m !== 'cycles');
  if (!ms.length) return null;
  return (
    <div className="table-wrap">
      <table>
        <thead><tr><th /> {ms.map((m) => <th key={m}>{METRIC_LABEL[m]}</th>)}</tr></thead>
        <tbody>
          {labels.map((l, i) => {
            const r = results[i];
            return (
              <tr key={i}>
                <td>{l}</td>
                {ms.map((m) => <td key={m} className="num">{r && !(r instanceof Error) ? formatMetric(m, r) : ''}</td>)}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const SEGMENTS: (StallReason | 'issued')[] = ['issued', ...STALL_ORDER];

export function StallBars({ labels, results }: { labels: string[]; results: Slot[] }) {
  const ok = results.some((r) => r && !(r instanceof Error));
  if (!ok) return null;
  return (
    <div className="stalls">
      <div className="section-label">Where the issue slots went</div>
      {labels.map((l, i) => {
        const r = results[i];
        if (!r || r instanceof Error) return null;
        const vals: Record<string, number> = { issued: r.issued, ...r.stalls };
        const total = SEGMENTS.reduce((a, k) => a + vals[k], 0) || 1;
        return (
          <div className="stall-row" key={i}>
            <div className="bar-label">{l}</div>
            <div className="stack">
              {SEGMENTS.map((k) => vals[k] / total > 0.004 && (
                <div key={k} className={`seg seg-${k}`} style={{ width: `${(vals[k] / total) * 100}%` }} title={`${STALL_LABEL[k]}: ${pct(vals[k] / total)}`} />
              ))}
            </div>
          </div>
        );
      })}
      <div className="legend">
        {SEGMENTS.map((k) => <span key={k}><i className={`seg-${k}`} />{STALL_LABEL[k]}</span>)}
      </div>
    </div>
  );
}

export function Timelines({ labels, results }: { labels: string[]; results: Slot[] }) {
  const ok = results.some((r) => r && !(r instanceof Error));
  if (!ok) return null;
  const done = results.filter((r): r is SimResult => !!r && !(r instanceof Error));
  const max = Math.max(1, ...done.map((r) => r.cycles));
  const peak = Math.max(0.05, ...done.flatMap((r) => r.timeline));
  return (
    <div className="timelines">
      <div className="section-label">Issue activity over time (same time scale)</div>
      {labels.map((l, i) => {
        const r = results[i];
        if (!r || r instanceof Error) return null;
        const w = (r.cycles / max) * 100, n = r.timeline.length;
        const d = r.timeline.map((v, j) => `${j ? 'L' : 'M'}${((j + 0.5) / n) * w},${30 - (v / peak) * 28}`).join(' ');
        return (
          <div className="tl-row" key={i}>
            <div className="bar-label">{l}</div>
            <svg viewBox="0 0 100 30" preserveAspectRatio="none" className="tl">
              <path d={`${d} L${w},30 L0,30 Z`} className="tl-area" />
              <path d={d} className="tl-line" vectorEffect="non-scaling-stroke" />
            </svg>
          </div>
        );
      })}
    </div>
  );
}
