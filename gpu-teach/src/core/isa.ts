/**
 * isa.ts — the tiny instruction set our teaching GPU understands.
 *
 * A kernel is written as a tree of statements (with `if` and `loop`), the way
 * you'd think about it in CUDA. `compile()` flattens it into a list of
 * instructions with explicit branch targets and *reconvergence points*, which
 * is what real SIMT hardware sees.
 *
 * This is a *timing* model, not a functional one: we never compute data
 * values. Instead, every memory instruction carries a function from a thread's
 * coordinates to an address, and every branch carries a function from thread
 * coordinates to true/false. That is all the information needed to model
 * coalescing, bank conflicts, caching, and divergence.
 */

/** Everything a single thread knows about "who am I". */
export interface ThreadCtx {
  /** thread index inside its block (threadIdx.x) */
  tid: number;
  /** lane inside its warp (0..warpSize-1) */
  lane: number;
  /** warp index inside its block */
  warp: number;
  /** block index (blockIdx.x) */
  block: number;
  blockDim: number;
  gridDim: number;
  /** global thread id = block * blockDim + tid */
  gtid: number;
  /** index of the innermost enclosing `loop` (0 if none) */
  i: number;
  /** indices of all enclosing loops, outermost first */
  loops: number[];
}

export type LaneFn<T> = (t: ThreadCtx) => T;
/** Registers are just names; they exist so the scoreboard can track dependencies. */
export type Reg = string;

export type Stmt =
  /** integer / simple FP op, fully pipelined */
  | { op: 'alu'; dst?: Reg; src?: Reg[] }
  /** fused multiply-add on the FP32 pipe */
  | { op: 'fma'; dst?: Reg; src?: Reg[] }
  /** special-function unit: sin, exp, rsqrt… (quarter rate, long latency) */
  | { op: 'sfu'; dst?: Reg; src?: Reg[] }
  | { op: 'ld.global'; dst: Reg; addr: LaneFn<number>; bytes?: number }
  | { op: 'st.global'; src?: Reg[]; addr: LaneFn<number>; bytes?: number }
  | { op: 'ld.shared'; dst: Reg; addr: LaneFn<number>; bytes?: number }
  | { op: 'st.shared'; src?: Reg[]; addr: LaneFn<number>; bytes?: number }
  /** Ampere-style per-thread async copy global→shared (no register staging) */
  | { op: 'cp.async'; addr: LaneFn<number>; bytes?: number; stage: number }
  /** Hopper-style Tensor Memory Accelerator: one instruction moves a whole tile */
  | { op: 'tma.load'; addr: LaneFn<number>; bytes: number; stage: number }
  /** wait until every async copy tagged `stage` has landed in shared memory */
  | { op: 'async.wait'; stage: number }
  /** warp-wide matrix multiply-accumulate on a tensor core (m16n8k16) */
  | { op: 'mma'; dst: Reg; src?: Reg[] }
  /** __syncthreads(): every warp in the block must arrive before any proceeds */
  | { op: 'bar' }
  | { op: 'if'; pred: LaneFn<boolean>; then: Stmt[]; else?: Stmt[] }
  /** loops are unrolled at compile time; `t.i` gives the iteration */
  | { op: 'loop'; count: number; body: Stmt[] };

export type OpStmt = Exclude<Stmt, { op: 'if' } | { op: 'loop' }>;

export type Instr =
  | { kind: 'op'; stmt: OpStmt; loops: number[] }
  | { kind: 'branch'; pred: LaneFn<boolean>; loops: number[]; elsePc: number; reconvPc: number }
  | { kind: 'jump'; target: number }
  | { kind: 'exit' };

type Branch = Extract<Instr, { kind: 'branch' }>;
type Jump = Extract<Instr, { kind: 'jump' }>;

// #region compile
/**
 * Flatten structured code into a program.
 *
 *   if (p) { A } else { B }      →   pc0: branch p, else=pc2', reconv=pc3
 *                                      …A…
 *                                      jump reconv
 *                                pc2': …B…
 *                                pc3:  (reconvergence point)
 */
export function compile(body: Stmt[]): Instr[] {
  const out: Instr[] = [];
  const emit = (stmts: Stmt[], loops: number[]) => {
    for (const s of stmts) {
      if (s.op === 'loop') {
        for (let i = 0; i < s.count; i++) emit(s.body, [...loops, i]);
      } else if (s.op === 'if') {
        const br: Branch = { kind: 'branch', pred: s.pred, loops, elsePc: -1, reconvPc: -1 };
        out.push(br);
        emit(s.then, loops);
        if (s.else && s.else.length) {
          const j: Jump = { kind: 'jump', target: -1 };
          out.push(j);
          br.elsePc = out.length;
          emit(s.else, loops);
          j.target = out.length;
        } else {
          br.elsePc = out.length;
        }
        br.reconvPc = out.length;
      } else {
        out.push({ kind: 'op', stmt: s, loops });
      }
    }
  };
  emit(body, []);
  out.push({ kind: 'exit' });
  return out;
}
// #endregion

/** Small builder helpers so kernels read like assembly. */
export const I = {
  alu: (dst?: Reg, ...src: Reg[]): Stmt => ({ op: 'alu', dst, src }),
  fma: (dst?: Reg, ...src: Reg[]): Stmt => ({ op: 'fma', dst, src }),
  sfu: (dst?: Reg, ...src: Reg[]): Stmt => ({ op: 'sfu', dst, src }),
  ld: (dst: Reg, addr: LaneFn<number>, bytes = 4): Stmt => ({ op: 'ld.global', dst, addr, bytes }),
  st: (addr: LaneFn<number>, src: Reg[] = [], bytes = 4): Stmt => ({ op: 'st.global', addr, src, bytes }),
  lds: (dst: Reg, addr: LaneFn<number>, bytes = 4): Stmt => ({ op: 'ld.shared', dst, addr, bytes }),
  sts: (addr: LaneFn<number>, src: Reg[] = [], bytes = 4): Stmt => ({ op: 'st.shared', addr, src, bytes }),
  cpAsync: (addr: LaneFn<number>, bytes: number, stage: number): Stmt => ({ op: 'cp.async', addr, bytes, stage }),
  tma: (addr: LaneFn<number>, bytes: number, stage: number): Stmt => ({ op: 'tma.load', addr, bytes, stage }),
  wait: (stage: number): Stmt => ({ op: 'async.wait', stage }),
  mma: (dst: Reg, ...src: Reg[]): Stmt => ({ op: 'mma', dst, src }),
  bar: (): Stmt => ({ op: 'bar' }),
  if: (pred: LaneFn<boolean>, then: Stmt[], els?: Stmt[]): Stmt => ({ op: 'if', pred, then, else: els }),
  loop: (count: number, body: Stmt[]): Stmt => ({ op: 'loop', count, body }),
};

export type Feature = 'tensor' | 'asyncCopy' | 'tma';

export interface Kernel {
  name: string;
  gridDim: number;
  blockDim: number;
  /** registers each thread needs — drives occupancy */
  regsPerThread: number;
  /** shared memory each block needs, in bytes — drives occupancy */
  smemPerBlock: number;
  body: Stmt[];
  requires?: Feature[];
}
