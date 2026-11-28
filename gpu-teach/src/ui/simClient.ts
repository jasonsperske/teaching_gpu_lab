import SimWorker from '../sim.worker?worker&inline';
import type { SimRequest } from '../sim.worker';
import type { SimResult } from '../core/gpu';

/**
 * Runs simulations off the main thread. cancel() throws away queued work
 * when the user moves on, so a stale long-running simulation never delays
 * the view they're looking at.
 */
type Pending = { resolve: (r: SimResult) => void; reject: (e: Error) => void };
let worker: Worker | null = null;
const pending = new Map<number, Pending>();
let nextId = 1;

function get(): Worker {
  if (!worker) {
    worker = new SimWorker();
    worker.onerror = (e) => console.error('sim worker error', e.message);
    worker.onmessage = (e) => {
      const p = pending.get(e.data.id);
      if (!p) return;
      pending.delete(e.data.id);
      if (e.data.ok) p.resolve(e.data.result); else p.reject(new Error(e.data.error));
    };
  }
  return worker;
}

export function cancel() {
  if (!pending.size) return;
  worker?.terminate();
  worker = null;
  for (const p of pending.values()) p.reject(new Error('cancelled'));
  pending.clear();
}

export function runSim(req: SimRequest): Promise<SimResult> {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    get().postMessage({ id, req });
  });
}
