import { useEffect, useMemo, useState } from 'react';
import { describeGPU } from '../dsl/components';
import { PRESETS } from '../dsl/presets';
import {
  designNumbers, PRESET_NAMES, PRESET_TIPS, vendorOf, VENDOR_LABEL, VENDOR_TIPS, WORKLOADS, type PresetName, type Vendor,
} from '../optimize';
import { CODE, LANGS, type CodeCtx, type Lang } from '../codeExamples';
import type { GPUConfig } from '../core/config';
import type { Step } from '../optimize';
import { cancel, runSim } from './simClient';
import { MetricTable, StallBars, TimeBars, type Slot } from './Results';

const LANG_KEY = 'gpu-lab:code-lang';
function loadLang(): Lang {
  try { const v = localStorage.getItem(LANG_KEY); if (v && LANGS.some((l) => l.id === v)) return v as Lang; } catch { /* storage unavailable */ }
  return 'cpp';
}
function saveLang(l: Lang) { try { localStorage.setItem(LANG_KEY, l); } catch { /* storage unavailable */ } }

/** Values a step's code snippet needs, taken from the step's kernel and the GPU. */
function codeCtx(cfg: GPUConfig, step: Step): CodeCtx {
  const { warpSize, registers, maxWarps, maxBlocks } = cfg.sm;
  const regs = step.kernel.regsPerThread, blockDim = step.kernel.blockDim;
  const threads = Math.ceil(blockDim / warpSize) * warpSize;
  const minBlocks = Math.max(1, Math.min(maxBlocks, Math.floor(registers / (regs * threads)), Math.floor((maxWarps * warpSize) / threads)));
  return { gpu: cfg.name, warp: warpSize, regs, blockDim, minBlocks };
}

const VENDORS: Vendor[] = ['nvidia', 'amd', 'intel', 'apple', 'qualcomm', 'broadcom', 'concept'];

/**
 * Optimize: pick a GPU and a workload, and see an optimization ladder sized
 * to that GPU. Each rung is simulated, so speedups are model output.
 */
export function OptimizeView() {
  const [preset, setPreset] = useState<PresetName>('Hopper');
  const [workloadId, setWorkloadId] = useState(WORKLOADS[0].id);
  const cfg = useMemo(() => describeGPU(PRESETS[preset]), [preset]);
  const workload = WORKLOADS.find((w) => w.id === workloadId)!;
  const steps = useMemo(() => workload.steps(cfg), [workload, cfg]);
  const labels = steps.map((s, i) => `${i + 1}. ${s.label}`);
  const notes = workload.notes?.(cfg) ?? [];
  const vendor = vendorOf(preset);
  const tips = PRESET_TIPS[preset] ?? { title: `${VENDOR_LABEL[vendor]} tips for real code`, tips: VENDOR_TIPS[vendor] };
  const [results, setResults] = useState<Slot[]>([]);
  const [lang, setLang] = useState<Lang>(loadLang);
  const langInfo = LANGS.find((l) => l.id === lang)!;
  const pickLang = (l: Lang) => { setLang(l); saveLang(l); };

  useEffect(() => {
    let alive = true;
    setResults(steps.map(() => null));
    (async () => {
      for (let i = 0; i < steps.length; i++) {
        let r: Slot;
        try { r = await runSim({ kind: 'optimize', preset, workload: workloadId, index: i }); } catch (e) { r = e as Error; }
        if (!alive) return;
        setResults((prev) => prev.map((x, j) => (j === i ? r : x)));
      }
    })();
    return () => { alive = false; cancel(); };
  }, [preset, workloadId, steps]);

  return (
    <article className="exp">
      <h2>Optimize for a GPU</h2>
      <p>Pick a GPU and a workload. The lab builds a ladder of fixes sized to that GPU's warp width, register file, shared-memory banks and matrix hardware, then simulates every step. The same fix can matter a lot on one GPU and not at all on another.</p>

      <div className="opt-pick">
        <label className="knob">
          <span>GPU</span>
          <select value={preset} onChange={(e) => setPreset(e.target.value as PresetName)}>
            {VENDORS.map((v) => (
              <optgroup key={v} label={VENDOR_LABEL[v]}>
                {PRESET_NAMES.filter((p) => vendorOf(p) === v).map((p) => (
                  <option key={p} value={p}>{describeGPU(PRESETS[p]).name}</option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      </div>

      <div className="opt-ref">
        <div>
          <div className="section-label">Numbers to design around</div>
          <div className="table-wrap">
            <table>
              <tbody>
                {designNumbers(cfg).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v}</td></tr>)}
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <div className="section-label">{tips.title}</div>
          <ul className="opt-tips">{tips.tips.map((t) => <li key={t}>{t}</li>)}</ul>
        </div>
      </div>

      <div className="section-label">Workload</div>
      <nav className="pills">
        {WORKLOADS.map((w, i) => (
          <button key={w.id} className={w.id === workloadId ? 'on' : ''} onClick={() => setWorkloadId(w.id)}>
            <span className="n">{i + 1}</span>{w.title}
          </button>
        ))}
      </nav>

      <h3>{workload.title} on {cfg.name}</h3>
      <p>{workload.summary}</p>
      <div className="opt-lang">
        <span className="muted small">Code in</span>
        <div className="seg" role="group" aria-label="Code language">
          {LANGS.map((l) => (
            <button key={l.id} className={l.id === lang ? 'on' : ''} aria-pressed={l.id === lang} onClick={() => pickLang(l.id)}>{l.label}</button>
          ))}
        </div>
        <span className="muted small">{langInfo.dialect}. {langInfo.runsOn}</span>
      </div>
      <ol className="opt-steps">
        {steps.map((s) => (
          <li key={s.label}>
            <div>
              <strong>{s.label}</strong>{s.change}
              <details className="opt-code">
                <summary>{langInfo.label} code</summary>
                <pre className="code">{CODE[s.id][lang](codeCtx(cfg, s))}</pre>
              </details>
            </div>
          </li>
        ))}
      </ol>

      <TimeBars labels={labels} results={results} />
      <MetricTable labels={labels} results={results} metrics={workload.metrics} />
      {notes.length > 0 && <div className="opt-notes">{notes.map((n) => <p key={n}>{n}</p>)}</div>}
      <StallBars labels={labels} results={results} />
    </article>
  );
}
