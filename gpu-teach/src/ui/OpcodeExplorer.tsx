import { useMemo, useState } from 'react';
import { describeGPU } from '../dsl/components';
import { PRESETS } from '../dsl/presets';
import { simulate, type SimResult } from '../core/gpu';
import { bankConflicts, coalesce } from '../core/memory';
import type { GPUConfig } from '../core/config';
import type { TraceEvent } from '../core/sm';
import { OPCODE_DOCS, laneCtx, type OpcodeDoc } from '../opcodeDocs';
import { highlight, region } from './source';

type PresetName = keyof typeof PRESETS;
const PRESET_NAMES = Object.keys(PRESETS) as PresetName[];
const HUES = ['#3a6fc4', '#2f8f5b', '#d98a2b', '#8a5cc2', '#c45a86', '#2aa1a8', '#9c7a2a', '#5a7d8c'];

export function OpcodeExplorer() {
  const [id, setId] = useState('ld.global');
  const doc = OPCODE_DOCS.find((d) => d.id === id)!;
  const groups = [...new Set(OPCODE_DOCS.map((d) => d.group))];
  return (
    <article className="exp">
      <h2>Op codes</h2>
      <p>Pick an instruction to see the TypeScript that times it, then run it on a single warp and watch the cycle-by-cycle trace. The code shown is pulled from the simulator source, so it is exactly what runs.</p>
      <div className="op-groups">
        {groups.map((g) => (
          <div key={g} className="op-group">
            <span className="op-group-name">{g}</span>
            {OPCODE_DOCS.filter((d) => d.group === g).map((d) => (
              <button key={d.id} className={'op-btn' + (d.id === id ? ' on' : '')} onClick={() => setId(d.id)}>{d.title}</button>
            ))}
          </div>
        ))}
      </div>
      <OpcodePage key={doc.id} doc={doc} />
    </article>
  );
}

function OpcodePage({ doc }: { doc: OpcodeDoc }) {
  const [preset, setPreset] = useState<PresetName>('Hopper');
  const [pattern, setPattern] = useState(doc.patterns[0].id);
  const [divergence, setDivergence] = useState<'simt-stack' | 'its'>('simt-stack');

  const cfg: GPUConfig = useMemo(() => {
    const c = describeGPU(PRESETS[preset]);
    if (doc.divergenceToggle) c.sm.divergence = divergence;
    return c;
  }, [preset, divergence, doc]);

  const run = useMemo(() => {
    const trace: TraceEvent[] = [];
    try {
      const result = simulate(cfg, doc.probe(pattern, cfg.sm.warpSize), { trace });
      return { trace, result, error: null as string | null };
    } catch (e) {
      return { trace, result: null, error: (e as Error).message };
    }
  }, [cfg, doc, pattern]);

  const pat = doc.patterns.find((p) => p.id === pattern)!;
  return (
    <section className="op-page">
      <div className="op-head">
        <code className="op-name">{doc.title}</code>
        <span className="chip on">{doc.group}</span>
        <span className="chip on">unit: {doc.unit}</span>
        {doc.requires && <span className="chip on">needs {doc.requires === 'tensor' ? 'tensor cores' : doc.requires}</span>}
      </div>
      <p>{doc.summary}</p>

      <div className="section-label">Try it on one warp</div>
      <div className="knobs">
        <label className="knob"><span>GPU</span>
          <select value={preset} onChange={(e) => setPreset(e.target.value as PresetName)}>
            {PRESET_NAMES.map((n) => <option key={n} value={n}>{describeGPU(PRESETS[n]).name}</option>)}
          </select>
        </label>
        <label className="knob"><span>Pattern</span>
          <select value={pattern} onChange={(e) => setPattern(e.target.value)}>
            {doc.patterns.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
          </select>
        </label>
        {doc.divergenceToggle && (
          <label className="knob"><span>Divergence model</span>
            <select value={divergence} onChange={(e) => setDivergence(e.target.value as 'simt-stack' | 'its')}>
              <option value="simt-stack">SIMT stack (pre-Volta)</option>
              <option value="its">Independent thread scheduling</option>
            </select>
          </label>
        )}
      </div>
      <p className="hint">{pat.hint}</p>

      {doc.viz === 'coalesce' && doc.vizFn && <CoalesceViz doc={doc} pattern={pattern} cfg={cfg} />}
      {doc.viz === 'banks' && doc.vizFn && <BankViz doc={doc} pattern={pattern} cfg={cfg} />}
      {doc.viz === 'branch' && doc.vizFn && <BranchViz doc={doc} pattern={pattern} cfg={cfg} />}

      {run.error ? <div className="bar-error op-error">✕ {run.error}. Pick a GPU that has it.</div>
        : <Trace trace={run.trace} result={run.result!} />}

      <div className="section-label">The logic</div>
      {doc.code.map((c, i) => (
        <details key={c.file + c.region} open={i < 2} className="code-block">
          <summary>{c.caption}</summary>
          <pre className="code">{highlight(region(c.file, c.region)).map(([t, k], j) => (k ? <span key={j} className={k}>{t}</span> : t))}</pre>
        </details>
      ))}
    </section>
  );
}

interface Row { first: TraceEvent; last: TraceEvent; count: number }

/** Collapse runs of the same instruction from the same warp into one row. */
function groupTrace(trace: TraceEvent[]): Row[] {
  const rows: Row[] = [];
  for (const e of trace) {
    const r = rows[rows.length - 1];
    if (r && r.first.text.replace(/\d+/g, '#') === e.text.replace(/\d+/g, '#') && r.first.warp === e.warp && e.lanes.length === r.first.lanes.length) {
      r.last = e; r.count++;
    } else rows.push({ first: e, last: e, count: 1 });
  }
  return rows;
}

const cyc = (n: number) => Math.ceil(n);

function Trace({ trace, result }: { trace: TraceEvent[]; result: SimResult }) {
  const end = Math.max(result.cycles, ...trace.map((e) => Math.max(e.busyUntil, e.readyAt ?? 0)));
  const x = (c: number) => `${(c / end) * 100}%`;
  const stalls = Object.entries(result.stalls).filter(([k, v]) => v > 0 && k !== 'idle');
  const multiWarp = new Set(trace.map((e) => e.warp)).size > 1;
  return (
    <div className="trace">
      <div className="trace-sum">
        <strong>{result.cycles} cycles</strong> for {trace.length} instructions
        {stalls.length > 0 && <> · scheduler cycles stalled on {stalls.map(([k, v]) => `${k} ${v}`).join(', ')}</>}
      </div>
      <div className="trace-legend">
        <span><i className="tl-issue" />issue</span><span><i className="tl-busy" />unit busy</span><span><i className="tl-wait" />waiting for result</span>
      </div>
      {groupTrace(trace).map(({ first: e, last, count }, i) => (
        <div className="trace-row" key={i}>
          <div className="trace-text">
            <span className="trace-cyc">@{e.cycle}{count > 1 ? `–${last.cycle}` : ''}</span>
            {multiWarp && <span className="trace-warp">w{e.warp}</span>}
            <code>{count > 1 ? e.text.replace(/\d+/g, '#') : e.text}</code>
            {count > 1 && <span className="trace-count">×{count}</span>}
            <span className="trace-lanes">{e.lanes.length} lanes</span>
          </div>
          <div className="trace-track">
            {last.readyAt !== undefined && last.readyAt > last.busyUntil && (
              <span className="tl-wait" style={{ left: x(last.busyUntil), width: x(last.readyAt - last.busyUntil) }} />
            )}
            <span className="tl-busy" style={{ left: x(e.cycle), width: `max(3px, ${x(last.busyUntil - e.cycle)})` }} />
            <span className="tl-issue" style={{ left: x(e.cycle) }} />
          </div>
          {count === 1 && (Object.keys(e.notes).length > 0 || e.readyAt !== undefined) && (
            <div className="trace-notes">
              {e.readyAt !== undefined && <span>result @{cyc(e.readyAt)} (+{cyc(e.readyAt - e.cycle)})</span>}
              {e.busyUntil - e.cycle > 1 && <span>{e.unit} busy {cyc(e.busyUntil - e.cycle)} cyc</span>}
              {Object.entries(e.notes).filter(([k]) => k !== 'paths' || (e.notes.paths as number) > 1).map(([k, v]) => <span key={k}>{k}: {typeof v === 'number' ? cyc(v) : v}</span>)}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}

function lanesOf(cfg: GPUConfig) { return Array.from({ length: cfg.sm.warpSize }, (_, l) => l); }

function CoalesceViz({ doc, pattern, cfg }: { doc: OpcodeDoc; pattern: string; cfg: GPUConfig }) {
  const { fn, bytes } = doc.vizFn!(pattern);
  const sb = cfg.sm.sectorBytes;
  const lanes = lanesOf(cfg);
  const addrs = lanes.map((l) => fn(laneCtx(l)));
  const { sectors } = coalesce(addrs, bytes, sb, cfg.sm.l1?.lineBytes ?? 128);
  const sorted = [...sectors].sort((a, b) => a - b);
  const idx = new Map(sorted.map((s, i) => [s, i]));
  const used = addrs.length * bytes, moved = sectors.length * sb;
  return (
    <div className="viz">
      <div className="viz-title">Lane addresses → {sb}-byte sectors</div>
      <div className="lanes">
        {lanes.map((l) => {
          const s = Math.floor(addrs[l] / sb) * sb;
          return <span key={l} className="lane" style={{ background: HUES[idx.get(s)! % HUES.length] }} title={`lane ${l}: 0x${addrs[l].toString(16)}`}>{l}</span>;
        })}
      </div>
      <div className="sectors">
        {sorted.slice(0, 40).map((s, i) => <span key={s} className="sector" style={{ borderColor: HUES[i % HUES.length] }}>0x{s.toString(16)}</span>)}
        {sorted.length > 40 && <span className="muted small">+{sorted.length - 40} more</span>}
      </div>
      <div className="viz-sum">{sectors.length} sector{sectors.length > 1 ? 's' : ''} × {sb} B = <strong>{moved} B moved</strong> for {used} B used · {Math.round((Math.min(used, moved) / moved) * 100)}% efficient</div>
    </div>
  );
}

function BankViz({ doc, pattern, cfg }: { doc: OpcodeDoc; pattern: string; cfg: GPUConfig }) {
  const { fn, bytes } = doc.vizFn!(pattern);
  const banks = cfg.sm.sharedBanks;
  const lanes = lanesOf(cfg);
  const addrs = lanes.map((l) => fn(laneCtx(l)));
  const wordsPerLane = Math.max(1, bytes / 4);
  const lanesPerPhase = Math.max(1, Math.floor(banks / wordsPerLane));
  const phase = lanes.slice(0, lanesPerPhase);
  const cols: { word: number; lanes: number[] }[][] = Array.from({ length: banks }, () => []);
  for (const l of phase) {
    for (let w = 0; w < wordsPerLane; w++) {
      const word = Math.floor(addrs[l] / 4) + w;
      const col = cols[word % banks];
      const cell = col.find((c) => c.word === word);
      if (cell) { if (!cell.lanes.includes(l)) cell.lanes.push(l); } else col.push({ word, lanes: [l] });
    }
  }
  const { cycles, ideal } = bankConflicts(addrs, banks, bytes);
  const depth = Math.max(...cols.map((c) => c.length));
  return (
    <div className="viz">
      <div className="viz-title">Banks{ideal > 1 ? ` (phase 1 of ${ideal}: lanes 0–${lanesPerPhase - 1})` : ''}. Each row is one cycle.</div>
      <div className={'banks' + (depth > 8 ? ' deep' : '')} style={{ gridTemplateColumns: `repeat(${banks}, minmax(0, 1fr))` }}>
        {cols.map((col, b) => (
          <div key={b} className="bank">
            {Array.from({ length: depth }, (_, r) => {
              const c = col[r];
              return <span key={r} className={'bank-cell' + (c ? (r > 0 ? ' conflict' : ' hit') : '')} title={c ? `bank ${b}, word ${c.word}: lanes ${c.lanes.join(', ')}` : ''}>{c ? (c.lanes.length > 1 ? '×' + c.lanes.length : c.lanes[0]) : ''}</span>;
            })}
            <span className="bank-label">{b % 4 === 0 ? b : ''}</span>
          </div>
        ))}
      </div>
      <div className="viz-sum"><strong>{cycles} cycle{cycles > 1 ? 's' : ''}</strong> (conflict-free would be {ideal}){cycles > ideal ? ` · ${cycles / ideal}-way conflict` : ''}. A cell showing ×N is a broadcast.</div>
    </div>
  );
}

function BranchViz({ doc, pattern, cfg }: { doc: OpcodeDoc; pattern: string; cfg: GPUConfig }) {
  const { fn } = doc.vizFn!(pattern);
  const lanes = lanesOf(cfg);
  const taken = lanes.map((l) => fn(laneCtx(l)) === 1);
  const nT = taken.filter(Boolean).length;
  return (
    <div className="viz">
      <div className="viz-title">Which lanes take the branch</div>
      <div className="lanes">
        {lanes.map((l) => <span key={l} className="lane" style={{ background: taken[l] ? 'var(--c-issued)' : 'var(--c-pipe)' }}>{l}</span>)}
      </div>
      <div className="viz-sum">
        {nT} take "then", {lanes.length - nT} take "else". {nT && nT < lanes.length
          ? cfg.sm.divergence === 'its'
            ? 'Independent thread scheduling can interleave the two paths, so both loads are in flight at once. This is a best case: a measured RTX 3080 ran the paths one after the other.'
            : 'The SIMT stack runs "then" to completion, masked, before starting "else". Both load latencies are paid one after the other.'
          : 'No divergence: the warp stays together.'}
      </div>
    </div>
  );
}
