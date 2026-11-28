/**
 * memory.ts — coalescing, caches, shared-memory banks, and bandwidth.
 *
 * Big idea: a warp issues ONE memory instruction for 32 threads. What it
 * costs depends on how many distinct memory *sectors* those 32 addresses
 * touch (coalescing), whether those sectors are cached, and how busy the
 * DRAM pipe already is.
 */
import type { CacheConfig, GPUConfig } from './config';

// #region coalesce
/** Group lane addresses into the distinct sectors (and cache lines) they touch. */
export function coalesce(addrs: number[], bytes: number, sectorBytes: number, lineBytes: number) {
  const sectors = new Set<number>();
  const lines = new Set<number>();
  for (const a of addrs) {
    for (let s = Math.floor(a / sectorBytes) * sectorBytes; s < a + bytes; s += sectorBytes) {
      sectors.add(s);
      lines.add(Math.floor(s / lineBytes));
    }
  }
  return { sectors: [...sectors], lines: lines.size };
}
// #endregion

// #region bankConflicts
/**
 * Shared memory is split into banks (usually 32 × 4 bytes). Each bank serves
 * one 4-byte word per cycle. Lanes hitting the *same word* get a broadcast;
 * lanes hitting *different words in the same bank* serialize.
 *
 * Wide accesses (8 or 16 bytes per lane) are split into phases that each
 * cover at most `banks` words, the way hardware does.
 * Returns { cycles, ideal }: ideal is the conflict-free number of phases.
 */
export function bankConflicts(addrs: number[], banks: number, bytes = 4): { cycles: number; ideal: number } {
  const wordsPerLane = Math.max(1, Math.ceil(bytes / 4));
  const lanesPerPhase = Math.max(1, Math.floor(banks / wordsPerLane));
  let cycles = 0, ideal = 0;
  for (let p = 0; p < addrs.length; p += lanesPerPhase) {
    const perBank = new Map<number, Set<number>>();
    let worst = 1;
    for (const a of addrs.slice(p, p + lanesPerPhase)) {
      for (let w = 0; w < wordsPerLane; w++) {
        const word = Math.floor(a / 4) + w;
        const bank = word % banks;
        let s = perBank.get(bank);
        if (!s) perBank.set(bank, (s = new Set()));
        s.add(word);
        if (s.size > worst) worst = s.size;
      }
    }
    cycles += worst;
    ideal++;
  }
  return { cycles, ideal };
}
// #endregion

interface Line { tag: number; sectors: number; lru: number }

/** A set-associative, sectored, LRU cache. Allocates on miss. */
export class Cache {
  hits = 0;
  misses = 0;
  private sets: Line[][];
  private tick = 0;
  private readonly nSets: number;

  constructor(readonly cfg: CacheConfig, readonly sectorBytes: number) {
    const lines = Math.max(cfg.ways, Math.floor((cfg.kb * 1024) / cfg.lineBytes));
    this.nSets = Math.max(1, Math.floor(lines / cfg.ways));
    this.sets = Array.from({ length: this.nSets }, () => []);
  }

  // #region cache
  /** Look up the sector containing `addr`. Returns true on a hit. */
  access(addr: number): boolean {
    const { lineBytes, ways } = this.cfg;
    const line = Math.floor(addr / lineBytes);
    const bit = 1 << Math.floor((addr % lineBytes) / this.sectorBytes);
    const set = this.sets[line % this.nSets];
    const tag = Math.floor(line / this.nSets);
    this.tick++;
    const hit = set.find((l) => l.tag === tag);
    if (hit) {
      hit.lru = this.tick;
      if (hit.sectors & bit) { this.hits++; return true; }
      hit.sectors |= bit;
      this.misses++;
      return false;
    }
    this.misses++;
    if (set.length >= ways) {
      let v = 0;
      for (let i = 1; i < set.length; i++) if (set[i].lru < set[v].lru) v = i;
      set.splice(v, 1);
    }
    set.push({ tag, sectors: bit, lru: this.tick });
    return false;
  }
  // #endregion

  get hitRate() { const n = this.hits + this.misses; return n ? this.hits / n : 0; }
}

// #region channel
/**
 * A bandwidth-limited pipe. Requests queue behind each other: once the pipe is
 * saturated, latency grows — this is how "memory-bound" emerges.
 */
export class Channel {
  bytes = 0;
  /** the cycle at which the pipe has drained everything queued so far */
  nextFree = 0;
  constructor(readonly bytesPerCycle: number, readonly latency: number) {}
  request(cycle: number, bytes: number): number {
    const start = Math.max(cycle, this.nextFree);
    this.nextFree = start + bytes / this.bytesPerCycle;
    this.bytes += bytes;
    return start + this.latency;
  }
}
// #endregion

/** Everything below the SMs: a shared L2 and DRAM. */
export class MemorySystem {
  readonly l2: Cache;
  readonly l2Port: Channel;
  readonly dram: Channel;
  constructor(readonly cfg: GPUConfig) {
    const sb = cfg.sm.sectorBytes;
    this.l2 = new Cache(cfg.l2, sb);
    this.l2Port = new Channel(cfg.l2.bytesPerCycle ?? 128, cfg.l2.latency);
    this.dram = new Channel(cfg.dram.bytesPerCycle, cfg.dram.latency);
  }

  /** which level served the most recent load (for traces) */
  lastLevel: 'L1' | 'L2' | 'DRAM' = 'DRAM';

  // #region load
  /** Returns the cycle at which the sector arrives. Pass l1=null to bypass L1. */
  load(cycle: number, sector: number, l1: Cache | null): number {
    if (l1 && l1.access(sector)) { this.lastLevel = 'L1'; return cycle + l1.cfg.latency; }
    const sb = this.cfg.sm.sectorBytes;
    const atL2 = this.l2Port.request(cycle, sb);
    if (this.l2.access(sector)) { this.lastLevel = 'L2'; return atL2; }
    this.lastLevel = 'DRAM';
    return this.dram.request(cycle, sb) + this.cfg.l2.latency;
  }
  // #endregion

  // #region store
  /** Stores write through to L2 (and DRAM on an L2 miss). Fire-and-forget. */
  store(cycle: number, sector: number) {
    const sb = this.cfg.sm.sectorBytes;
    this.l2Port.request(cycle, sb);
    if (!this.l2.access(sector)) this.dram.request(cycle, sb);
  }
  // #endregion
}
