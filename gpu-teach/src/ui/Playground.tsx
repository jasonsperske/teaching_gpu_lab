import { useState } from 'react';
import { cloneConfig, type GPUConfig } from '../core/config';
import { describeGPU } from '../dsl/components';
import { PRESETS } from '../dsl/presets';
import { KERNELS } from '../kernelLibrary';
import { runSim } from './simClient';
import { MetricTable, StallBars, TimeBars, type Slot } from './Results';
import { toJSX } from './toJSX';

type PresetName = keyof typeof PRESETS;

function Select<T extends string | number>({ label, value, options, onChange }: { label: string; value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return (
    <label className="knob">
      <span>{label}</span>
      <select value={String(value)} onChange={(e) => onChange(options.find(([v]) => String(v) === e.target.value)![0])}>
        {options.map(([v, l]) => <option key={String(v)} value={String(v)}>{l}</option>)}
      </select>
    </label>
  );
}
function Toggle({ label, value, onChange }: { label: string; value: boolean; onChange: (v: boolean) => void }) {
  return <label className="knob toggle"><span>{label}</span><input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} /></label>;
}
const nums = (xs: number[], unit = ''): [number, string][] => xs.map((x) => [x, `${x}${unit}`]);

export function Playground() {
  const [preset, setPreset] = useState<PresetName>('Volta');
  const [cfg, setCfg] = useState<GPUConfig>(() => ({ ...describeGPU(PRESETS.Volta), name: 'My GPU' }));
  const [kernel, setKernel] = useState('div');
  const [results, setResults] = useState<Slot[]>([]);
  const [busy, setBusy] = useState(false);

  const edit = (fn: (c: GPUConfig) => void) => setCfg((c) => { const n = cloneConfig(c); fn(n); return n; });
  const sm = cfg.sm;

  const run = async () => {
    setBusy(true);
    const base = describeGPU(PRESETS[preset]);
    setResults([null, null]);
    const one = (c: GPUConfig) => runSim({ kind: 'custom', config: c, kernel }).catch((e: Error) => e);
    const a = await one(base);
    setResults([a, null]);
    const b = await one(cfg);
    setResults([a, b]);
    setBusy(false);
  };

  return (
    <article className="exp">
      <h2>Playground</h2>
      <p>Start from a preset, change the hardware, and compare your GPU against the original on any kernel. The JSX that describes your GPU updates as you go.</p>

      <div className="knobs">
        <Select label="Start from" value={preset} options={Object.keys(PRESETS).map((k) => [k as PresetName, k])}
          onChange={(p) => { setPreset(p); setCfg({ ...describeGPU(PRESETS[p]), name: 'My GPU' }); setResults([]); }} />
        <Select label="Kernel" value={kernel} options={KERNELS.map((k) => [k.id, k.label])} onChange={setKernel} />
      </div>

      <details open>
        <summary>SM core</summary>
        <div className="knobs">
          <Select label="SMs" value={cfg.smCount} options={nums([1, 2, 3, 4, 8])} onChange={(v) => edit((c) => { c.smCount = v; })} />
          <Select label="Warp size" value={sm.warpSize} options={nums([8, 16, 32, 64])} onChange={(v) => edit((c) => { c.sm.warpSize = v; c.sm.simdWidth = Math.min(c.sm.simdWidth, v); })} />
          <Select label="SIMD lanes" value={sm.simdWidth} options={nums([1, 2, 4, 8, 16, 32, 64].filter((x) => x <= sm.warpSize))} onChange={(v) => edit((c) => { c.sm.simdWidth = v; })} />
          <Select label="Schedulers / SM" value={sm.schedulers} options={nums([1, 2, 4, 8, 16])} onChange={(v) => edit((c) => { c.sm.schedulers = v; })} />
          <Select label="Policy" value={sm.policy} options={[['lrr', 'Round robin'], ['gto', 'Greedy-then-oldest']]} onChange={(v) => edit((c) => { c.sm.policy = v; })} />
          <Toggle label="Lane compaction" value={sm.compaction} onChange={(v) => edit((c) => { c.sm.compaction = v; })} />
          <Select label="Divergence" value={sm.divergence} options={[['simt-stack', 'SIMT stack'], ['its', 'Independent threads']]} onChange={(v) => edit((c) => { c.sm.divergence = v; })} />
          <Select label="Max warps / SM" value={sm.maxWarps} options={nums([8, 16, 32, 48, 64, 96, 128])} onChange={(v) => edit((c) => { c.sm.maxWarps = v; })} />
          <Select label="Register file" value={sm.registers} options={[[2048, '8 KB'], [4096, '16 KB'], [16384, '64 KB'], [32768, '128 KB'], [65536, '256 KB'], [131072, '512 KB'], [262144, '1 MB']]} onChange={(v) => edit((c) => { c.sm.registers = v; })} />
        </div>
      </details>

      <details open>
        <summary>Memory</summary>
        <div className="knobs">
          <Select label="Transaction size" value={sm.sectorBytes} options={nums([16, 32, 64, 128], ' B')} onChange={(v) => edit((c) => { c.sm.sectorBytes = v; })} />
          <Select label="L1" value={sm.l1?.kb ?? 0} options={[[0, 'none'], ...nums([8, 16, 32, 64, 96, 128, 256], ' KB')]} onChange={(v) => edit((c) => { c.sm.l1 = v ? { ...(c.sm.l1 ?? { lineBytes: 128, ways: 4, latency: 30 }), kb: v } : null; })} />
          <Select label="Shared memory" value={sm.sharedMemKB} options={nums([4, 12, 16, 32, 48, 64, 96, 99, 128, 164, 228, 512], ' KB')} onChange={(v) => edit((c) => { c.sm.sharedMemKB = v; })} />
          <Select label="Shared banks" value={sm.sharedBanks} options={nums([4, 16, 32, 64])} onChange={(v) => edit((c) => { c.sm.sharedBanks = v; })} />
          <Select label="L2" value={cfg.l2.kb} options={[[16, '16 KB'], [128, '128 KB'], [256, '256 KB'], [1024, '1 MB'], [4096, '4 MB'], [6144, '6 MB'], [8192, '8 MB'], [16384, '16 MB'], [65536, '64 MB']]} onChange={(v) => edit((c) => { c.l2.kb = v; })} />
          <Select label="DRAM bandwidth" value={cfg.dram.bytesPerCycle} options={nums([2, 8, 16, 24, 28, 32, 40, 64, 128, 256], ' B/cyc')} onChange={(v) => edit((c) => { c.dram.bytesPerCycle = v; })} />
          <Select label="DRAM latency" value={cfg.dram.latency} options={nums([12, 120, 150, 200, 250, 291, 400, 420, 450, 600, 800], ' cyc')} onChange={(v) => edit((c) => { c.dram.latency = v; })} />
        </div>
      </details>

      <details open>
        <summary>Accelerators</summary>
        <div className="knobs">
          <Toggle label="Tensor cores" value={!!sm.tensor} onChange={(v) => edit((c) => { c.sm.tensor = v ? { mmaCycles: 8 } : null; })} />
          {sm.tensor && <Select label="mma latency" value={sm.tensor.mmaCycles} options={nums([2, 4, 8, 16, 32], ' cyc')} onChange={(v) => edit((c) => { c.sm.tensor = { mmaCycles: v }; })} />}
          <Toggle label="cp.async" value={sm.asyncCopy} onChange={(v) => edit((c) => { c.sm.asyncCopy = v; if (!v) c.sm.tma = false; })} />
          <Toggle label="TMA" value={sm.tma} onChange={(v) => edit((c) => { c.sm.tma = v; if (v) c.sm.asyncCopy = true; })} />
        </div>
      </details>

      <button className="run" onClick={run} disabled={busy}>{busy ? 'Simulating…' : `Run: ${preset} vs My GPU`}</button>
      {results.length > 0 && (
        <>
          <TimeBars labels={[preset, 'My GPU']} results={results} />
          <MetricTable labels={[preset, 'My GPU']} results={results} metrics={['issueUtilization', 'simdEfficiency', 'coalescingEfficiency', 'l1HitRate', 'dramUtilization', 'occupancy']} />
          <StallBars labels={[preset, 'My GPU']} results={results} />
        </>
      )}

      <div className="section-label">Your GPU as JSX</div>
      <pre className="code">{toJSX(cfg)}</pre>
    </article>
  );
}
