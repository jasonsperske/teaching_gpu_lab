/// <reference lib="webworker" />
import { simulate } from './core/gpu';
import type { GPUConfig } from './core/config';
import { EXPERIMENTS } from './experiments';
import { KERNELS } from './kernelLibrary';
import { optimizeRun, type PresetName } from './optimize';

export type SimRequest =
  | { kind: 'experiment'; id: string; index: number }
  | { kind: 'custom'; config: GPUConfig; kernel: string }
  | { kind: 'optimize'; preset: PresetName; workload: string; index: number };

self.onmessage = (e: MessageEvent<{ id: number; req: SimRequest }>) => {
  const { id, req } = e.data;
  try {
    let result;
    if (req.kind === 'experiment') {
      const run = EXPERIMENTS.find((x) => x.id === req.id)!.runs()[req.index];
      result = simulate(run.gpu, run.kernel);
    } else if (req.kind === 'optimize') {
      const run = optimizeRun(req.preset, req.workload, req.index);
      result = simulate(run.gpu, run.kernel);
    } else {
      result = simulate(req.config, KERNELS.find((k) => k.id === req.kernel)!.make());
    }
    (self as unknown as Worker).postMessage({ id, ok: true, result });
  } catch (err) {
    (self as unknown as Worker).postMessage({ id, ok: false, error: (err as Error).message });
  }
};
