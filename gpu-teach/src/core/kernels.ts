/**
 * kernels.ts — small kernels, each built to isolate one GPU idea.
 *
 * Kernels are plain TypeScript functions returning a `Kernel`, so ordinary JS
 * loops and parameters become a "meta-language" for generating variants.
 */
import { I, type Kernel, type Stmt } from './isa';

const MB = 1 << 20;
/** Separate 64 MB regions for each array so they never alias. */
const A = 0 * 64 * MB, B = 1 * 64 * MB, C = 2 * 64 * MB;

/** Streaming c[i] = a[i] + b[i], with an optional stride between threads. */
export function vectorAdd(stride = 1, opts: { blocks?: number; regs?: number; blockDim?: number } = {}): Kernel {
  const blockDim = opts.blockDim ?? 256, blocks = opts.blocks ?? (64 * 256) / blockDim, n = blocks * blockDim;
  const idx = (t: { gtid: number; i: number }) => ((t.gtid + t.i * n) * stride) * 4;
  return {
    name: stride === 1 ? 'vectorAdd (coalesced)' : `vectorAdd (stride ${stride})`,
    gridDim: blocks, blockDim, regsPerThread: opts.regs ?? 32, smemPerBlock: 0,
    body: [I.loop(4, [
      I.ld('a', (t) => A + idx(t)),
      I.ld('b', (t) => B + idx(t)),
      I.fma('c', 'a', 'b'),
      I.st((t) => C + idx(t), ['c']),
    ])],
  };
}

/**
 * Each side of a branch loads a value then does dependent math on it.
 *  - 'none':  no branch at all (baseline work = one side)
 *  - 'warp':  the condition is the same for every lane in a warp
 *  - 'lane':  even and odd lanes disagree → every warp diverges
 */
export function divergentBranch(kind: 'none' | 'warp' | 'lane', opts: { regs?: number; warpSizeHint?: number; blockDim?: number; math?: number } = {}): Kernel {
  const blockDim = opts.blockDim ?? 256, blocks = (48 * 256) / blockDim;
  const side = (base: number, op: 'fma' | 'sfu'): Stmt[] => [
    I.ld('x', (t) => base + (t.gtid + t.i * blocks * blockDim) * 4),
    I[op]('y', 'x'), ...Array.from({ length: (opts.math ?? 3) - 1 }, () => I[op]('y', 'y')),
    I.alu('acc', 'acc', 'y'),
  ];
  const pred = kind === 'warp'
    ? (t: { tid: number }) => Math.floor(t.tid / (opts.warpSizeHint ?? 32)) % 2 === 0
    : (t: { lane: number }) => t.lane % 2 === 0;
  return {
    name: { none: 'no branch', warp: 'warp-uniform branch', lane: 'lane-divergent branch' }[kind],
    gridDim: blocks, blockDim, regsPerThread: opts.regs ?? 32, smemPerBlock: 0,
    body: [I.loop(6, kind === 'none' ? side(A, 'fma') : [I.if(pred, side(A, 'fma'), side(B, 'sfu'))]),
      I.st((t) => C + t.gtid * 4, ['acc'])],
  };
}

/**
 * Wave width demo: the branch flips every 32 threads. On a 32-wide warp that
 * is uniform; on a 64-wide wavefront it diverges.
 */
export function branchEvery32(): Kernel {
  const k = divergentBranch('warp', { warpSizeHint: 32 });
  return { ...k, name: 'branch flips every 32 threads' };
}

/**
 * Matrix transpose through shared memory. Write a 32×32 tile by rows, read it
 * by columns. Without padding, a column lives in ONE bank → 32-way conflict.
 * Thread tid owns column tid % 32 of rows tid / 32 + rows·i, so the access
 * pattern is the same whatever the warp width.
 */
export function sharedTranspose(pad: 0 | 1, opts: { regs?: number; blockDim?: number } = {}): Kernel {
  const W = 32 + pad;
  const blockDim = opts.blockDim ?? 256, blocks = (64 * 256) / blockDim;
  const rows = blockDim / 32, passes = 32 / rows;
  const row = (t: { tid: number; i: number }) => Math.floor(t.tid / 32) + rows * t.i;
  return {
    name: pad ? 'transpose (padded tile)' : 'transpose (unpadded tile)',
    gridDim: blocks, blockDim, regsPerThread: opts.regs ?? 32, smemPerBlock: 32 * W * 4,
    body: [
      I.ld('v', (t) => A + t.gtid * 4),
      I.loop(passes, [
        I.sts((t) => (row(t) * W + (t.tid % 32)) * 4, ['v']),
        I.bar(),
        I.lds('w', (t) => ((t.tid % 32) * W + row(t)) * 4),
        I.alu('v', 'v', 'w'),
        I.bar(),
      ]),
      I.st((t) => C + t.gtid * 4, ['v']),
    ],
  };
}

/** A memory-latency-bound kernel whose register use you control. */
export function latencyBound(regsPerThread: number, opts: { blockDim?: number } = {}): Kernel {
  const blockDim = opts.blockDim ?? 128, blocks = (96 * 128) / blockDim;
  return {
    name: `${regsPerThread} regs/thread`,
    gridDim: blocks, blockDim, regsPerThread, smemPerBlock: 0,
    body: [I.loop(6, [
      I.ld('x', (t) => A + (t.gtid + t.i * blocks * blockDim) * 4),
      I.fma('y', 'x'), I.fma('y', 'y'),
      I.st((t) => C + (t.gtid + t.i * blocks * blockDim) * 4, ['y']),
    ])],
  };
}

/**
 * Every warp re-reads its own small private buffer many times. One warp's
 * buffer fits in L1 easily; ALL warps' buffers together do not. Whether the
 * cache helps depends on how many warps the scheduler keeps "hot" at once.
 */
export function cacheSensitive(): Kernel {
  const blockDim = 128, blocks = 48, linesPerWarp = 4, passes = 6;
  const body: Stmt[] = [];
  const regs: string[] = [];
  for (let i = 0; i < linesPerWarp * passes; i++) {
    const r = `r${i}`; regs.push(r);
    const line = i % linesPerWarp;
    body.push(I.ld(r, (t) => A + ((t.block * 4 + t.warp) * linesPerWarp + line) * 128 + t.lane * 4));
  }
  body.push(I.alu('acc', ...regs));
  body.push(I.st((t) => C + t.gtid * 4, ['acc']));
  return { name: 'per-warp reuse', gridDim: blocks, blockDim, regsPerThread: 40, smemPerBlock: 0, body };
}

export type GemmVariant = 'scalar' | 'tensor' | 'tensor+cp.async' | 'tensor+tma';

/**
 * One block computes an output tile while marching over K. Each k-step:
 * stage an A and B tile into shared memory, then do the math.
 *  - scalar: 128 FMAs per thread per k-step
 *  - tensor: the same math as 2 mma instructions per warp
 *  - +cp.async: copies bypass registers and the NEXT tile is prefetched
 *    while the current one is being multiplied (double buffering)
 *  - +tma: one thread issues one bulk copy per tile
 */
export function gemmTile(variant: GemmVariant): Kernel {
  const blockDim = 256, blocks = 32, kSteps = 8, tileBytes = 2048;
  // Blocks form a 4×8 grid of output tiles: blocks in the same row share A
  // tiles and blocks in the same column share B tiles, so L2 sees reuse.
  const tileA = (b: number, k: number) => A + ((b % 4) * kSteps + k) * tileBytes;
  const tileB = (b: number, k: number) => B + (Math.floor(b / 4) * kSteps + k) * tileBytes;
  const isAsync = variant === 'tensor+cp.async' || variant === 'tensor+tma';

  const stage = (k: number): Stmt[] => {
    if (variant === 'tensor+tma') {
      return [I.if((t) => t.warp === 0, [
        I.tma((t) => tileA(t.block, k), tileBytes, k),
        I.tma((t) => tileB(t.block, k), tileBytes, k),
      ])];
    }
    if (variant === 'tensor+cp.async') {
      return [
        I.cpAsync((t) => tileA(t.block, k) + t.tid * 8, 8, k),
        I.cpAsync((t) => tileB(t.block, k) + t.tid * 8, 8, k),
      ];
    }
    return [
      I.ld('ga', (t) => tileA(t.block, k) + t.tid * 8, 8),
      I.ld('gb', (t) => tileB(t.block, k) + t.tid * 8, 8),
      I.sts((t) => t.tid * 8, ['ga'], 8),
      I.sts((t) => tileBytes + t.tid * 8, ['gb'], 8),
    ];
  };

  const compute = (): Stmt[] => {
    const frag: Stmt[] = [
      I.lds('fa', (t) => t.lane * 16, 16),
      I.lds('fb', (t) => tileBytes + t.lane * 16, 16),
    ];
    if (variant === 'scalar') {
      const fmas: Stmt[] = [];
      for (let j = 0; j < 128; j++) fmas.push(I.fma(`acc${j % 8}`, `acc${j % 8}`, 'fa', 'fb'));
      return [...frag, ...fmas];
    }
    return [...frag, I.mma('c0', 'c0', 'fa', 'fb'), I.mma('c1', 'c1', 'fa', 'fb')];
  };

  const body: Stmt[] = [];
  if (isAsync) body.push(...stage(0));
  for (let k = 0; k < kSteps; k++) {
    if (isAsync) {
      if (k + 1 < kSteps) body.push(...stage(k + 1));
      body.push(I.bar(), I.wait(k));
    } else {
      body.push(...stage(k), I.bar());
    }
    body.push(...compute(), I.bar());
  }
  body.push(I.st((t) => C + t.gtid * 4, ['c0']));

  return {
    name: variant,
    gridDim: blocks, blockDim, regsPerThread: variant === 'scalar' ? 64 : 48,
    smemPerBlock: (isAsync ? 2 : 1) * 2 * tileBytes,
    body,
    requires: variant === 'scalar' ? [] : variant === 'tensor' ? ['tensor'] : variant === 'tensor+tma' ? ['tensor', 'tma'] : ['tensor', 'asyncCopy'],
  };
}
