/**
 * scheduler.ts — each cycle, a warp scheduler picks ONE ready warp to issue.
 *
 * GPUs hide latency by having many warps resident and switching between them
 * for free. *Which* ready warp gets picked matters:
 *
 *  - Loose round robin (LRR): rotate fairly. Every warp makes progress
 *    together — so every warp's working set competes for the L1 at once.
 *  - Greedy-then-oldest (GTO): keep issuing from the same warp until it
 *    stalls, then fall back to the oldest ready warp. Fewer warps are "hot"
 *    at a time, which is kinder to caches. (Rogers et al., MICRO 2012.)
 *
 * Policies only *order* the candidates; the SM takes the first one that can
 * actually issue.
 */
export interface SchedulableWarp { done: boolean }

export interface WarpSchedulerPolicy {
  id: string;
  label: string;
  summary: string;
  /** `warps` is in age order (oldest first). */
  order<W extends SchedulableWarp>(warps: W[], last: W | null): W[];
}

export const LOOSE_ROUND_ROBIN: WarpSchedulerPolicy = {
  id: 'lrr',
  label: 'Loose round robin',
  summary: 'Rotate through ready warps; fair, but spreads cache pressure.',
  order(warps, last) {
    const i = last ? warps.indexOf(last) : -1;
    return [...warps.slice(i + 1), ...warps.slice(0, i + 1)];
  },
};

export const GREEDY_THEN_OLDEST: WarpSchedulerPolicy = {
  id: 'gto',
  label: 'Greedy-then-oldest',
  summary: 'Stick with one warp until it stalls, then pick the oldest.',
  order(warps, last) {
    if (last && !last.done && warps.includes(last)) return [last, ...warps.filter((w) => w !== last)];
    return warps;
  },
};

export const SCHEDULER_POLICIES = { lrr: LOOSE_ROUND_ROBIN, gto: GREEDY_THEN_OLDEST };
