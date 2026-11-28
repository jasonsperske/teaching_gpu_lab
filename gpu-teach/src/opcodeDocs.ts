/**
 * opcodeDocs.ts — for each opcode: where its logic lives in the source, and
 * a tiny single-warp "probe" kernel that exercises it so you can watch the
 * real simulator time it.
 */
import { I, type Feature, type Kernel, type LaneFn, type Stmt, type ThreadCtx } from './core/isa';
import { OPCODES, type OpName } from './core/ops';

export type SourceFile = 'ops' | 'sm' | 'memory' | 'divergence' | 'isa';
export interface CodeRef { file: SourceFile; region: string; caption: string }
export interface Pattern { id: string; label: string; hint: string }
export type Viz = 'coalesce' | 'banks' | 'branch' | 'none';

export interface OpcodeDoc {
  id: string;
  title: string;
  group: string;
  summary: string;
  unit: string;
  requires?: Feature;
  code: CodeRef[];
  patterns: Pattern[];
  viz: Viz;
  /** per-lane address (or predicate as 0/1) for the visualization */
  vizFn?: (pattern: string) => { fn: LaneFn<number>; bytes: number };
  probe: (pattern: string, warpSize: number) => Kernel;
  /** override for the divergence model toggle on the branch page */
  divergenceToggle?: boolean;
}

const ctx = (lane: number): ThreadCtx => ({ tid: lane, lane, warp: 0, block: 0, blockDim: 32, gridDim: 1, gtid: lane, i: 0, loops: [] });
export const laneCtx = ctx;

/** 200 independent FMAs spread over 8 accumulators: enough to keep the ALU busy. */
const work = (n = 200): Stmt[] => Array.from({ length: n }, (_, i) => I.fma(`acc${i % 8}`, `acc${i % 8}`));

const oneWarp = (name: string, warpSize: number, body: Stmt[], extra: Partial<Kernel> = {}): Kernel =>
  ({ name, gridDim: 1, blockDim: warpSize, regsPerThread: 32, smemPerBlock: 8192, body, ...extra });

const fromTable = (op: OpName) => ({ summary: OPCODES[op].summary, unit: OPCODES[op].unit, group: OPCODES[op].group, requires: OPCODES[op].requires });

const GLOBAL_PATTERNS: Pattern[] = [
  { id: 'coalesced', label: 'Coalesced: a[lane]', hint: 'Neighbouring lanes read neighbouring words, so 32 lanes × 4 B fit in 4 sectors.' },
  { id: 'misaligned', label: 'Misaligned: a[lane + 3]', hint: 'Same pattern shifted by 12 bytes, so it straddles one extra sector.' },
  { id: 'stride2', label: 'Stride 2: a[2·lane]', hint: 'Every other word: twice the sectors for the same useful bytes.' },
  { id: 'stride32', label: 'Stride 32: a[32·lane]', hint: 'Every lane in its own 128-byte line: 32 sectors to deliver 128 useful bytes.' },
  { id: 'broadcast', label: 'Broadcast: a[0]', hint: 'Every lane reads the same word: one sector.' },
  { id: 'random', label: 'Random gather', hint: 'Scattered indices, like a hash table lookup.' },
];
const globalAddr = (p: string): LaneFn<number> => {
  switch (p) {
    case 'misaligned': return (t) => 4 * t.lane + 12;
    case 'stride2': return (t) => 8 * t.lane;
    case 'stride32': return (t) => 128 * t.lane;
    case 'broadcast': return () => 0;
    case 'random': return (t) => ((t.lane * 2654435761) % 4096) * 4;
    default: return (t) => 4 * t.lane;
  }
};

const SHARED_PATTERNS: Pattern[] = [
  { id: 'linear', label: 'Linear: s[lane]', hint: 'One word per bank, so it takes a single cycle.' },
  { id: 'stride2', label: 'Stride 2: s[2·lane]', hint: 'Lanes 0 and 16 both land in bank 0: 2-way conflict.' },
  { id: 'column', label: 'Column of [32][32]', hint: 'Reading a column: every lane hits bank 0, a 32-way conflict.' },
  { id: 'padded', label: 'Column of [32][33]', hint: 'One padding word per row skews each row into the next bank, so there are no conflicts.' },
  { id: 'broadcast', label: 'Broadcast: s[0]', hint: 'Same word for every lane: broadcast, so it takes one cycle.' },
  { id: 'vec16', label: '16-byte vector: s4[lane]', hint: 'Each lane reads 4 words. Hardware splits the warp into 4 conflict-free phases.' },
];
const sharedAddr = (p: string): { fn: LaneFn<number>; bytes: number } => {
  switch (p) {
    case 'stride2': return { fn: (t) => 8 * t.lane, bytes: 4 };
    case 'column': return { fn: (t) => 32 * 4 * t.lane, bytes: 4 };
    case 'padded': return { fn: (t) => 33 * 4 * t.lane, bytes: 4 };
    case 'broadcast': return { fn: () => 0, bytes: 4 };
    case 'vec16': return { fn: (t) => 16 * t.lane, bytes: 16 };
    default: return { fn: (t) => 4 * t.lane, bytes: 4 };
  }
};

const BRANCH_PATTERNS: Pattern[] = [
  { id: 'uniform', label: 'Uniform: if (true)', hint: 'Every lane agrees, so there is no split.' },
  { id: 'half', label: 'Half: if (lane < 16)', hint: 'Two contiguous groups of 16.' },
  { id: 'odd', label: 'Alternating: if (lane % 2 == 0)', hint: 'Every other lane, the classic worst case for a naive loop.' },
  { id: 'one', label: 'One lane: if (lane == 0)', hint: 'One thread does extra work; the other 31 wait (on a SIMT stack).' },
];
const branchPred = (p: string): LaneFn<boolean> => {
  switch (p) {
    case 'uniform': return () => true;
    case 'odd': return (t) => t.lane % 2 === 0;
    case 'one': return (t) => t.lane === 0;
    default: return (t) => t.lane < 16;
  }
};

const ISSUE = { file: 'sm', region: 'check', caption: 'sm.ts · the issue rules every instruction goes through' } as const;

export const OPCODE_DOCS: OpcodeDoc[] = [
  {
    id: 'fma', title: 'fma', ...fromTable('fma'),
    code: [{ file: 'ops', region: 'fma', caption: 'ops.ts · FMA' }, ISSUE],
    patterns: [
      { id: 'chain', label: 'Dependent chain', hint: 'Each fma needs the previous result, so the warp stalls for the full latency every time.' },
      { id: 'independent', label: 'Independent', hint: 'No dependencies: one issues per cycle and the latency overlaps.' },
    ],
    viz: 'none',
    probe: (p, ws) => oneWarp('fma probe', ws, p === 'chain'
      ? [I.fma('a', 'x'), I.fma('b', 'a'), I.fma('c', 'b'), I.fma('d', 'c')]
      : [I.fma('a', 'x'), I.fma('b', 'x'), I.fma('c', 'x'), I.fma('d', 'x')]),
  },
  {
    id: 'alu', title: 'alu', ...fromTable('alu'),
    code: [{ file: 'ops', region: 'alu', caption: 'ops.ts · ALU' }, ISSUE],
    patterns: [
      { id: 'chain', label: 'Dependent chain', hint: 'i = i + 1 four times: latency-bound.' },
      { id: 'independent', label: 'Independent', hint: 'Four unrelated adds: throughput-bound.' },
    ],
    viz: 'none',
    probe: (p, ws) => oneWarp('alu probe', ws, p === 'chain'
      ? [I.alu('a', 'x'), I.alu('b', 'a'), I.alu('c', 'b'), I.alu('d', 'c')]
      : [I.alu('a', 'x'), I.alu('b', 'x'), I.alu('c', 'x'), I.alu('d', 'x')]),
  },
  {
    id: 'sfu', title: 'sfu', ...fromTable('sfu'),
    code: [{ file: 'ops', region: 'sfu', caption: 'ops.ts · SFU' }, ISSUE],
    patterns: [
      { id: 'sfu', label: 'Four sfu ops', hint: 'Back to back, so each waits for the narrow SFU to free up.' },
      { id: 'mixed', label: 'sfu + fma interleaved', hint: 'FMAs slip in on the ALU while the SFU is busy: different units run in parallel.' },
    ],
    viz: 'none',
    probe: (p, ws) => oneWarp('sfu probe', ws, p === 'mixed'
      ? [I.sfu('a', 'x'), I.fma('b', 'x'), I.sfu('c', 'x'), I.fma('d', 'x'), I.sfu('e', 'x')]
      : [I.sfu('a', 'x'), I.sfu('b', 'x'), I.sfu('c', 'x'), I.sfu('d', 'x')]),
  },
  {
    id: 'mma', title: 'mma', ...fromTable('mma'),
    code: [{ file: 'ops', region: 'mma', caption: 'ops.ts · MMA' }, ISSUE],
    patterns: [
      { id: 'independent', label: 'Independent tiles', hint: 'Three separate accumulators: back-to-back on the tensor core.' },
      { id: 'accumulate', label: 'Accumulate into one', hint: 'c += a·b three times: each waits for the previous result.' },
    ],
    viz: 'none',
    probe: (p, ws) => oneWarp('mma probe', ws, p === 'accumulate'
      ? [I.mma('c', 'c', 'a', 'b'), I.mma('c', 'c', 'a', 'b'), I.mma('c', 'c', 'a', 'b')]
      : [I.mma('c0', 'a', 'b'), I.mma('c1', 'a', 'b'), I.mma('c2', 'a', 'b')]),
  },
  {
    id: 'ld.global', title: 'ld.global', ...fromTable('ld.global'),
    code: [
      { file: 'ops', region: 'ld.global', caption: 'ops.ts · LD_GLOBAL' },
      { file: 'memory', region: 'coalesce', caption: 'memory.ts · coalesce()' },
      { file: 'memory', region: 'load', caption: 'memory.ts · MemorySystem.load()' },
      { file: 'memory', region: 'cache', caption: 'memory.ts · Cache.access()' },
      { file: 'memory', region: 'channel', caption: 'memory.ts · Channel (bandwidth queue)' },
    ],
    patterns: GLOBAL_PATTERNS, viz: 'coalesce',
    vizFn: (p) => ({ fn: globalAddr(p), bytes: 4 }),
    probe: (p, ws) => oneWarp('ld.global probe', ws, [
      I.ld('a', globalAddr(p)), I.alu('x', 'a'),
      I.ld('b', globalAddr(p)), I.alu('y', 'b'),
    ]),
  },
  {
    id: 'st.global', title: 'st.global', ...fromTable('st.global'),
    code: [
      { file: 'ops', region: 'st.global', caption: 'ops.ts · ST_GLOBAL' },
      { file: 'memory', region: 'coalesce', caption: 'memory.ts · coalesce()' },
      { file: 'memory', region: 'store', caption: 'memory.ts · MemorySystem.store()' },
    ],
    patterns: GLOBAL_PATTERNS, viz: 'coalesce',
    vizFn: (p) => ({ fn: globalAddr(p), bytes: 4 }),
    probe: (p, ws) => oneWarp('st.global probe', ws, [I.st(globalAddr(p), ['v']), I.st(globalAddr(p), ['v']), I.alu('z', 'v')]),
  },
  {
    id: 'ld.shared', title: 'ld.shared', ...fromTable('ld.shared'),
    code: [
      { file: 'ops', region: 'ld.shared', caption: 'ops.ts · LD_SHARED' },
      { file: 'memory', region: 'bankConflicts', caption: 'memory.ts · bankConflicts()' },
    ],
    patterns: SHARED_PATTERNS, viz: 'banks', vizFn: sharedAddr,
    probe: (p, ws) => { const a = sharedAddr(p); return oneWarp('ld.shared probe', ws, [I.lds('a', a.fn, a.bytes), I.alu('x', 'a'), I.lds('b', a.fn, a.bytes)]); },
  },
  {
    id: 'st.shared', title: 'st.shared', ...fromTable('st.shared'),
    code: [
      { file: 'ops', region: 'st.shared', caption: 'ops.ts · ST_SHARED' },
      { file: 'memory', region: 'bankConflicts', caption: 'memory.ts · bankConflicts()' },
    ],
    patterns: SHARED_PATTERNS, viz: 'banks', vizFn: sharedAddr,
    probe: (p, ws) => { const a = sharedAddr(p); return oneWarp('st.shared probe', ws, [I.sts(a.fn, ['v'], a.bytes), I.sts(a.fn, ['v'], a.bytes), I.alu('z', 'v')]); },
  },
  {
    id: 'cp.async', title: 'cp.async', ...fromTable('cp.async'),
    code: [
      { file: 'ops', region: 'cp.async', caption: 'ops.ts · CP_ASYNC' },
      { file: 'ops', region: 'async.wait', caption: 'ops.ts · ASYNC_WAIT' },
      { file: 'memory', region: 'load', caption: 'memory.ts · MemorySystem.load() (called with l1 = null)' },
    ],
    patterns: [
      { id: 'overlap', label: 'cp.async, 200 FMAs, wait', hint: 'The copy is in flight while the warp runs 200 FMAs, so most of the work is free.' },
      { id: 'sync', label: 'ld + st.shared, then 200 FMAs', hint: 'The old way: the store needs the loaded register, so the warp sits idle for the whole DRAM trip before doing any work.' },
    ],
    viz: 'coalesce', vizFn: () => ({ fn: (t) => 16 * t.lane, bytes: 16 }),
    probe: (p, ws) => oneWarp('cp.async probe', ws, p === 'sync'
      ? [I.ld('g', (t) => 16 * t.lane, 16), I.sts((t) => 16 * t.lane, ['g'], 16), ...work(), I.lds('s', (t) => 16 * t.lane, 16)]
      : [I.cpAsync((t) => 16 * t.lane, 16, 0), ...work(), I.wait(0), I.lds('s', (t) => 16 * t.lane, 16)]),
  },
  {
    id: 'tma.load', title: 'tma.load', ...fromTable('tma.load'),
    code: [
      { file: 'ops', region: 'tma.load', caption: 'ops.ts · TMA_LOAD' },
      { file: 'ops', region: 'async.wait', caption: 'ops.ts · ASYNC_WAIT' },
    ],
    patterns: [
      { id: 'tma', label: 'One 4 KB tile via TMA', hint: 'A single instruction for the whole tile; the LSU is free after one cycle.' },
      { id: 'cpasync', label: 'Same tile via cp.async', hint: 'The same 4 KB copied by the threads themselves: 8 instructions, each generating 32 addresses. Compare the LSU time.' },
    ],
    viz: 'none',
    probe: (p, ws) => oneWarp('tma probe', ws, p === 'cpasync'
      ? [...Array.from({ length: 4096 / (16 * ws) }, (_, i) => I.cpAsync((t) => i * 16 * ws + 16 * t.lane, 16, 0)), I.fma('a', 'x'), I.wait(0)]
      : [I.tma(() => 0, 4096, 0), I.fma('a', 'x'), I.wait(0)]),
  },
  {
    id: 'async.wait', title: 'async.wait', ...fromTable('async.wait'),
    code: [{ file: 'ops', region: 'async.wait', caption: 'ops.ts · ASYNC_WAIT' }, ISSUE],
    patterns: [
      { id: 'immediate', label: 'Wait right away', hint: 'Nothing to hide behind: the full DRAM latency shows up as an async stall.' },
      { id: 'work', label: 'Do 200 FMAs first', hint: '200 instructions of independent work, and the total barely moves: they ran during the copy.' },
    ],
    viz: 'none',
    probe: (p, ws) => oneWarp('async.wait probe', ws, [
      I.cpAsync((t) => 16 * t.lane, 16, 0),
      ...(p === 'work' ? work() : []),
      I.wait(0), I.lds('s', (t) => 16 * t.lane, 16),
    ]),
  },
  {
    id: 'bar', title: 'bar', ...fromTable('bar'),
    code: [
      { file: 'ops', region: 'bar', caption: 'ops.ts · BAR' },
      { file: 'sm', region: 'barrier', caption: 'sm.ts · arrive() / release' },
    ],
    patterns: [
      { id: 'unequal', label: 'Unequal work per warp', hint: 'Warp k does k dependent FMAs first; everyone waits for the slowest.' },
      { id: 'equal', label: 'Equal work', hint: 'All warps arrive together and nobody waits.' },
    ],
    viz: 'none',
    probe: (p, ws) => ({
      name: 'bar probe', gridDim: 1, blockDim: 4 * ws, regsPerThread: 32, smemPerBlock: 0,
      body: [
        ...(p === 'unequal'
          ? [1, 2, 3].map((k) => I.if((t) => t.warp >= k, [I.fma('a', 'a'), I.fma('a', 'a'), I.fma('a', 'a')]))
          : [I.fma('a', 'a'), I.fma('a', 'a')]),
        I.bar(), I.alu('z', 'a'),
      ],
    }),
  },
  {
    id: 'branch', title: 'branch · jump · exit', group: 'Control flow', unit: 'alu',
    summary: 'An if/else compiles to a branch with an explicit reconvergence point. Every active lane evaluates the condition. If they disagree, the warp\'s path splits in two and the divergence model decides how the halves are scheduled. jump moves a path\'s pc; exit retires it.',
    code: [
      { file: 'sm', region: 'branch', caption: 'sm.ts · executing a branch' },
      { file: 'divergence', region: 'splitPath', caption: 'divergence.ts · splitPath()' },
      { file: 'divergence', region: 'reconcile', caption: 'divergence.ts · reconcile(): merging at the reconvergence point' },
      { file: 'divergence', region: 'models', caption: 'divergence.ts · the two divergence models' },
      { file: 'isa', region: 'compile', caption: 'isa.ts · compile(): if/else → branch + jump' },
    ],
    patterns: BRANCH_PATTERNS, viz: 'branch', divergenceToggle: true,
    vizFn: (p) => ({ fn: (t) => (branchPred(p)(t) ? 1 : 0), bytes: 4 }),
    probe: (p, ws) => oneWarp('branch probe', ws, [
      I.if(branchPred(p), [I.ld('a', (t) => 4 * t.lane), I.fma('b', 'a')], [I.ld('c', (t) => 4096 + 4 * t.lane), I.fma('d', 'c')]),
      I.alu('e', 'b', 'd'),
    ]),
  },
];

export { ctx as probeCtx };
