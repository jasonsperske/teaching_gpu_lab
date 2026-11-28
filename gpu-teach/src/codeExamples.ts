/**
 * codeExamples.ts — what each Optimize step looks like in real GPU code.
 *
 * C, C++, Python and Rust don't run on GPUs by themselves, so each uses its
 * most common GPU dialect: OpenCL C, CUDA C++, Numba (plus Triton for matrix
 * math) and rust-gpu (Rust compiled to SPIR-V for Vulkan). Snippets focus on
 * the lines a step changes. Where a dialect has no way to express a step, the
 * snippet says so instead of inventing an API.
 */
import type { StepId } from './optimize';

export type Lang = 'c' | 'cpp' | 'python' | 'rust';

export const LANGS: { id: Lang; label: string; dialect: string; runsOn: string }[] = [
  { id: 'c', label: 'C', dialect: 'OpenCL C', runsOn: 'Runs on OpenCL drivers from NVIDIA, AMD, Intel and Qualcomm (Apple has deprecated OpenCL).' },
  { id: 'cpp', label: 'C++', dialect: 'CUDA C++', runsOn: 'Runs on NVIDIA; the same code ports almost line for line to AMD with HIP.' },
  { id: 'python', label: 'Python', dialect: 'Numba CUDA, Triton for matrix math', runsOn: 'Numba runs on NVIDIA; Triton also targets AMD.' },
  { id: 'rust', label: 'Rust', dialect: 'rust-gpu (SPIR-V compute shaders)', runsOn: 'Runs on any Vulkan GPU, including Apple via MoltenVK and Raspberry Pi 4/5 via Mesa\'s v3dv.' },
];

/** GPU-specific values substituted into snippets. */
export interface CodeCtx {
  gpu: string;
  warp: number;
  regs: number;
  blockDim: number;
  /** blocks per SM the register budget allows at `regs` */
  minBlocks: number;
}

type Snippet = (c: CodeCtx) => string;

const RUST_HEADER = `use spirv_std::glam::UVec3;
use spirv_std::spirv;`;

export const CODE: Record<StepId, Record<Lang, Snippet>> = {
  /* ---------------- Streaming memory ---------------- */
  aos: {
    c: () => `typedef struct { float x, y, z, w; } Particle;  // 16 bytes

__kernel void add_x(__global const Particle *p, __global const Particle *q,
                    __global float *out) {
    size_t i = get_global_id(0);
    // Neighbouring work-items are 16 bytes apart, so 3/4 of every
    // memory transaction carries fields nobody asked for.
    out[i] = p[i].x + q[i].x;
}`,
    cpp: () => `struct Particle { float x, y, z, w; };  // 16 bytes

__global__ void add_x(const Particle* p, const Particle* q, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // 16-byte stride between threads: 3/4 of each 32-byte sector is wasted.
    if (i < n) out[i] = p[i].x + q[i].x;
}`,
    python: () => `import numpy as np
from numba import cuda

particle = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("w", "f4")])  # 16 bytes

@cuda.jit
def add_x(p, q, out):
    i = cuda.grid(1)
    if i < out.size:
        # 16-byte stride between threads: most of each transaction is wasted.
        out[i] = p[i]["x"] + q[i]["x"]`,
    rust: () => `${RUST_HEADER}
use spirv_std::glam::Vec4;

// Each element is a 16-byte Vec4, but only .x is used.
#[spirv(compute(threads(256)))]
pub fn add_x(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] p: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] q: &[Vec4],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
) {
    let i = id.x as usize;
    out[i] = p[i].x + q[i].x;
}`,
  },
  soa: {
    c: () => `// Struct of arrays: each field lives in its own array.
__kernel void add_x(__global const float *px, __global const float *qx,
                    __global float *out) {
    size_t i = get_global_id(0);
    out[i] = px[i] + qx[i];  // neighbours read neighbouring floats
}`,
    cpp: () => `// Struct of arrays: px[i], py[i], ... instead of p[i].x, p[i].y, ...
__global__ void add_x(const float* __restrict__ px, const float* __restrict__ qx,
                      float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = px[i] + qx[i];  // a warp reads one contiguous run
}`,
    python: () => `from numba import cuda

# Struct of arrays: px, py, ... are separate float32 arrays.
@cuda.jit
def add_x(px, qx, out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = px[i] + qx[i]  # neighbours read neighbouring floats`,
    rust: () => `${RUST_HEADER}

// Struct of arrays: one storage buffer per field.
#[spirv(compute(threads(256)))]
pub fn add_x(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] px: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] qx: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
) {
    let i = id.x as usize;
    out[i] = px[i] + qx[i];
}`,
  },

  /* ---------------- Branchy code ---------------- */
  lane: {
    c: () => `// path_a and path_b stand for any two different computations.
__kernel void shade(__global const float *in, __global float *out) {
    size_t i = get_global_id(0);
    float x = in[i], y;
    // Even and odd work-items disagree, so every sub-group runs both paths
    // with half its lanes switched off each time.
    if (i % 2 == 0) y = path_a(x);
    else            y = path_b(x);
    out[i] = y;
}`,
    cpp: () => `// path_a and path_b stand for any two different computations.
__global__ void shade(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i];
    // Even and odd lanes disagree: every warp runs both paths.
    out[i] = (i % 2 == 0) ? path_a(x) : path_b(x);
}`,
    python: () => `from numba import cuda

@cuda.jit
def shade(inp, out):
    i = cuda.grid(1)
    if i < out.size:
        x = inp[i]
        # Even and odd lanes disagree: every warp runs both paths.
        if i % 2 == 0:
            out[i] = path_a(x)  # path_a / path_b: @cuda.jit(device=True) functions
        else:
            out[i] = path_b(x)`,
    rust: () => `${RUST_HEADER}

#[spirv(compute(threads(256)))]
pub fn shade(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
) {
    let i = id.x as usize;
    // Even and odd invocations disagree: every subgroup runs both paths.
    out[i] = if i % 2 == 0 { path_a(input[i]) } else { path_b(input[i]) };
}`,
  },
  per32: {
    c: (c) => `// Work sorted so each run of 32 items takes the same path.
// That matches NVIDIA's 32-wide warps, but a sub-group here is ${c.warp} wide,
// so each sub-group still contains both paths.
if ((i / 32) % 2 == 0) y = path_a(x);
else                   y = path_b(x);`,
    cpp: (c) => `// Hard-coding 32 is a common habit from NVIDIA code.
// On a ${c.warp}-wide GPU every warp still holds both paths.
out[i] = ((i / 32) % 2 == 0) ? path_a(x) : path_b(x);`,
    python: (c) => `# Hard-coding 32 matches NVIDIA warps, but this GPU's warps are ${c.warp} wide.
if (i // 32) % 2 == 0:
    out[i] = path_a(x)
else:
    out[i] = path_b(x)`,
    rust: (c) => `// Hard-coding 32 matches NVIDIA warps; this GPU's subgroups are ${c.warp} wide.
out[i] = if (i / 32) % 2 == 0 { path_a(input[i]) } else { path_b(input[i]) };`,
  },
  perwarp: {
    c: (c) => `// Needs sub-group support (OpenCL 3.0 __opencl_c_subgroups or cl_khr_subgroups).
// Before launching, sort or bin the items so consecutive ones take the same
// path; then make the split land on sub-group boundaries.
uint w = get_max_sub_group_size();      // ${c.warp} on ${c.gpu}
if ((i / w) % 2 == 0) y = path_a(x);
else                  y = path_b(x);`,
    cpp: (c) => `// Sort or bin the items first so each warp gets work for one path,
// and use the warpSize built-in instead of a literal 32.
// (warpSize is ${c.warp} on ${c.gpu}; HIP's warpSize is 32 or 64 on AMD.)
out[i] = ((i / warpSize) % 2 == 0) ? path_a(x) : path_b(x);`,
    python: (c) => `# Sort or bin the items first, then split on warp boundaries.
w = cuda.warpsize                       # ${c.warp} on ${c.gpu}
if (i // w) % 2 == 0:
    out[i] = path_a(x)
else:
    out[i] = path_b(x)`,
    rust: (c) => `${RUST_HEADER}

#[spirv(compute(threads(256)))]
pub fn shade(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(subgroup_size)] w: u32,     // ${c.warp} on ${c.gpu}
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
) {
    let i = id.x as usize;
    // Items are sorted by path beforehand; split on subgroup boundaries.
    out[i] = if (i / w as usize) % 2 == 0 { path_a(input[i]) } else { path_b(input[i]) };
}`,
  },

  /* ---------------- Shared-memory tiles ---------------- */
  tile: {
    c: () => `#define T 32
// Launch with a local size of (32, 8): each work-item moves 4 elements.
__kernel void transpose(__global const float *in, __global float *out, int n) {
    __local float tile[T][T];            // a column sits entirely in one bank
    int lx = get_local_id(0), ly = get_local_id(1);
    int x = get_group_id(0) * T + lx, y = get_group_id(1) * T + ly;
    for (int j = 0; j < T; j += 8) tile[ly + j][lx] = in[(y + j) * n + x];
    barrier(CLK_LOCAL_MEM_FENCE);
    x = get_group_id(1) * T + lx; y = get_group_id(0) * T + ly;
    for (int j = 0; j < T; j += 8) out[(y + j) * n + x] = tile[lx][ly + j];  // column read
}`,
    cpp: () => `constexpr int T = 32;
// Launch with blockDim = (32, 8): each thread moves 4 elements.
__global__ void transpose(const float* in, float* out, int n) {
    __shared__ float tile[T][T];          // a column sits entirely in one bank
    int x = blockIdx.x * T + threadIdx.x, y = blockIdx.y * T + threadIdx.y;
    for (int j = 0; j < T; j += blockDim.y)
        tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * n + x];
    __syncthreads();
    x = blockIdx.y * T + threadIdx.x; y = blockIdx.x * T + threadIdx.y;
    for (int j = 0; j < T; j += blockDim.y)
        out[(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];  // column read
}`,
    python: () => `from numba import cuda, float32

T = 32

# Launch with blockdim (32, 8): each thread moves 4 elements.
@cuda.jit
def transpose(inp, out):
    tile = cuda.shared.array((T, T), float32)  # a column sits in one bank
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    x, y = cuda.blockIdx.x * T + tx, cuda.blockIdx.y * T + ty
    for j in range(0, T, cuda.blockDim.y):
        tile[ty + j, tx] = inp[y + j, x]
    cuda.syncthreads()
    x, y = cuda.blockIdx.y * T + tx, cuda.blockIdx.x * T + ty
    for j in range(0, T, cuda.blockDim.y):
        out[y + j, x] = tile[tx, ty + j]  # column read`,
    rust: () => `${RUST_HEADER}
use spirv_std::arch::workgroup_memory_barrier_with_group_sync;

const T: usize = 32;

#[spirv(compute(threads(32, 8)))]
pub fn transpose(
    #[spirv(local_invocation_id)] l: UVec3,
    #[spirv(workgroup_id)] g: UVec3,
    #[spirv(push_constant)] n: &u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
    #[spirv(workgroup)] tile: &mut [[f32; T]; T],  // a column sits in one bank
) {
    let (n, lx, ly) = (*n as usize, l.x as usize, l.y as usize);
    let (x, y) = (g.x as usize * T + lx, g.y as usize * T + ly);
    for j in (0..T).step_by(8) { tile[ly + j][lx] = input[(y + j) * n + x]; }
    unsafe { workgroup_memory_barrier_with_group_sync() };
    let (x, y) = (g.y as usize * T + lx, g.x as usize * T + ly);
    for j in (0..T).step_by(8) { out[(y + j) * n + x] = tile[lx][ly + j]; }  // column read
}`,
  },
  'tile-pad': {
    c: () => `// The only change: one extra column, so each row starts one bank later
// and a column read spreads across every bank.
__local float tile[T][T + 1];`,
    cpp: () => `// The only change: one extra column, so each row starts one bank later
// and a column read spreads across every bank.
__shared__ float tile[T][T + 1];`,
    python: () => `# The only change: one extra column, so each row starts one bank later
# and a column read spreads across every bank.
tile = cuda.shared.array((T, T + 1), float32)`,
    rust: () => `// The only change: one extra column, so each row starts one bank later
// and a column read spreads across every bank.
#[spirv(workgroup)] tile: &mut [[f32; T + 1]; T],`,
  },

  /* ---------------- Latency hiding ---------------- */
  'regs-base': {
    c: (c) => `// A fully unrolled loop keeps many values live at once, so the compiler
// assigns ~${c.regs} registers per work-item and few sub-groups fit.
__kernel void scale(__global const float *in, __global float *out) {
    size_t i = get_global_id(0), n = get_global_size(0);
    float v[16];
    #pragma unroll
    for (int k = 0; k < 16; k++) v[k] = in[i + k * n];   // all 16 loads live
    #pragma unroll
    for (int k = 0; k < 16; k++) out[i + k * n] = v[k] * 2.0f + 1.0f;
}`,
    cpp: (c) => `// A fully unrolled loop keeps many values live at once, so the compiler
// uses ~${c.regs} registers per thread. Check with: nvcc -Xptxas -v
__global__ void scale(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = in[i + k * n];   // all 16 loads live
    #pragma unroll
    for (int k = 0; k < 16; ++k) out[i + k * n] = v[k] * 2.0f + 1.0f;
}`,
    python: (c) => `from numba import cuda, float32

# Holding many values at once costs registers (~${c.regs} per thread here).
# Inspect usage with: scale.get_regs_per_thread()
@cuda.jit
def scale(inp, out, n):
    i = cuda.grid(1)
    v = cuda.local.array(16, dtype=float32)
    for k in range(16):
        v[k] = inp[i + k * n]
    for k in range(16):
        out[i + k * n] = v[k] * 2.0 + 1.0`,
    rust: (c) => `${RUST_HEADER}

// Many values live at once: the compiler needs ~${c.regs} registers per invocation.
#[spirv(compute(threads(${c.blockDim})))]
pub fn scale(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(num_workgroups)] groups: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32],
) {
    let (i, n) = (id.x as usize, (groups.x * ${c.blockDim}) as usize);
    let mut v = [0.0f32; 16];
    for k in 0..16 { v[k] = input[i + k * n]; }
    for k in 0..16 { out[i + k * n] = v[k] * 2.0 + 1.0; }
}`,
  },
  'regs-trim': {
    c: (c) => `// OpenCL C has no portable register cap. Shrink live state instead:
// process one value at a time so only a few registers stay live.
__attribute__((reqd_work_group_size(${c.blockDim}, 1, 1)))
__kernel void scale(__global const float *in, __global float *out) {
    size_t i = get_global_id(0), n = get_global_size(0);
    for (int k = 0; k < 16; k++)                 // target: ~${c.regs} registers
        out[i + k * n] = in[i + k * n] * 2.0f + 1.0f;
}
// Vendors add their own controls on top (for example Intel's GRF-mode options).`,
    cpp: (c) => `// Ask for at least ${c.minBlocks} blocks of ${c.blockDim} threads per SM. To meet it the
// compiler caps registers at ~${c.regs} per thread (spilling if it must).
__global__ void __launch_bounds__(${c.blockDim}, ${c.minBlocks})
scale(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    #pragma unroll 4                               // less unrolling, fewer live values
    for (int k = 0; k < 16; ++k) out[i + k * n] = in[i + k * n] * 2.0f + 1.0f;
}
// Or cap every kernel in the file: nvcc -maxrregcount=${c.regs}`,
    python: (c) => `from numba import cuda

# Cap registers per thread; the compiler spills to local memory if needed.
@cuda.jit(max_registers=${c.regs})
def scale(inp, out, n):
    i = cuda.grid(1)
    for k in range(16):                         # one value live at a time
        out[i + k * n] = inp[i + k * n] * 2.0 + 1.0`,
    rust: (c) => `// rust-gpu has no register cap, so restructure to keep less state live:
// one value at a time instead of a 16-element array (target ~${c.regs} registers).
for k in 0..16 {
    out[i + k * n] = input[i + k * n] * 2.0 + 1.0;
}`,
  },

  /* ---------------- Matrix multiply ---------------- */
  'gemm-scalar': {
    c: () => `#define T 16
// Launch with a 16x16 local size. Every multiply-add is its own instruction.
__kernel void sgemm(__global const float *A, __global const float *B,
                    __global float *C, int N) {
    __local float As[T][T], Bs[T][T];
    int tx = get_local_id(0), ty = get_local_id(1);
    int row = get_group_id(1) * T + ty, col = get_group_id(0) * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < N; k0 += T) {
        As[ty][tx] = A[row * N + k0 + tx];
        Bs[ty][tx] = B[(k0 + ty) * N + col];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < T; k++) acc += As[ty][k] * Bs[k][tx];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    C[row * N + col] = acc;
}`,
    cpp: () => `constexpr int T = 16;
// Launch with blockDim = (16, 16). Every multiply-add is its own instruction.
__global__ void sgemm(const float* A, const float* B, float* C, int N) {
    __shared__ float As[T][T], Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * T + ty, col = blockIdx.x * T + tx;
    float acc = 0.f;
    for (int k0 = 0; k0 < N; k0 += T) {
        As[ty][tx] = A[row * N + k0 + tx];
        Bs[ty][tx] = B[(k0 + ty) * N + col];
        __syncthreads();
        for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = acc;
}`,
    python: () => `from numba import cuda, float32

T = 16

# Launch with blockdim (16, 16). Every multiply-add is its own instruction.
@cuda.jit
def sgemm(A, B, C):
    As = cuda.shared.array((T, T), float32)
    Bs = cuda.shared.array((T, T), float32)
    tx, ty = cuda.threadIdx.x, cuda.threadIdx.y
    row, col = cuda.blockIdx.y * T + ty, cuda.blockIdx.x * T + tx
    acc = float32(0.0)
    for k0 in range(0, A.shape[1], T):
        As[ty, tx] = A[row, k0 + tx]
        Bs[ty, tx] = B[k0 + ty, col]
        cuda.syncthreads()
        for k in range(T):
            acc += As[ty, k] * Bs[k, tx]
        cuda.syncthreads()
    C[row, col] = acc`,
    rust: () => `${RUST_HEADER}
use spirv_std::arch::workgroup_memory_barrier_with_group_sync;

const T: usize = 16;

#[spirv(compute(threads(16, 16)))]
pub fn sgemm(
    #[spirv(local_invocation_id)] l: UVec3,
    #[spirv(workgroup_id)] g: UVec3,
    #[spirv(push_constant)] n: &u32,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] c: &mut [f32],
    #[spirv(workgroup)] a_s: &mut [[f32; T]; T],
    #[spirv(workgroup)] b_s: &mut [[f32; T]; T],
) {
    let (n, tx, ty) = (*n as usize, l.x as usize, l.y as usize);
    let (row, col) = (g.y as usize * T + ty, g.x as usize * T + tx);
    let mut acc = 0.0f32;
    for k0 in (0..n).step_by(T) {
        a_s[ty][tx] = a[row * n + k0 + tx];
        b_s[ty][tx] = b[(k0 + ty) * n + col];
        unsafe { workgroup_memory_barrier_with_group_sync() };
        for k in 0..T { acc += a_s[ty][k] * b_s[k][tx]; }
        unsafe { workgroup_memory_barrier_with_group_sync() };
    }
    c[row * n + col] = acc;
}`,
  },
  'gemm-mma': {
    c: () => `// OpenCL C has no portable matrix-unit API. The options are:
//  - a vendor extension, e.g. Intel's cl_intel_subgroup_matrix_multiply_accumulate
//  - a tuned library such as CLBlast, or the vendor's BLAS
// Portable matrix units are reachable from Vulkan (VK_KHR_cooperative_matrix)
// and SYCL (joint_matrix) instead.`,
    cpp: () => `#include <mma.h>
using namespace nvcuda;

// One warp computes a 16x16 tile of C on tensor cores
// (half inputs, float accumulation).
__global__ void hgemm(const half* A, const half* B, float* C, int N) {
    int tileM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int tileN = blockIdx.y * blockDim.y + threadIdx.y;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = 0; k < N; k += 16) {
        wmma::load_matrix_sync(a, A + tileM * 16 * N + k, N);
        wmma::load_matrix_sync(b, B + k * N + tileN * 16, N);
        wmma::mma_sync(acc, a, b, acc);          // one warp-wide matrix op
    }
    wmma::store_matrix_sync(C + tileM * 16 * N + tileN * 16, acc, N, wmma::mem_row_major);
}`,
    python: () => `import triton
import triton.language as tl

# Triton works on whole tiles; tl.dot compiles to the GPU's matrix unit.
@triton.jit
def matmul(a_ptr, b_ptr, c_ptr, M, N, K,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(b_ptr + (k + rk)[:, None] * N + rn[None, :])
        acc += tl.dot(a, b)                      # tensor-core MMA
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)`,
    rust: () => `// rust-gpu doesn't expose matrix units yet. Vulkan's
// VK_KHR_cooperative_matrix extension does, so the usual routes are a
// GLSL/Slang shader using it, or a library (for example through wgpu or
// a vendor BLAS), called from Rust.`,
  },
  'gemm-async': {
    c: () => `// OpenCL C's built-in async copy: the work-group copies the next tile into
// local memory while it computes on the current one (double buffering).
__local float As[2][T * T], Bs[2][T * T];
event_t ev[2];
ev[0] = async_work_group_copy(As[0], A + a_tile(0), T * T, 0);
ev[0] = async_work_group_copy(Bs[0], B + b_tile(0), T * T, ev[0]);
for (int t = 0; t < num_tiles; t++) {
    int cur = t % 2, nxt = 1 - cur;
    if (t + 1 < num_tiles) {
        ev[nxt] = async_work_group_copy(As[nxt], A + a_tile(t + 1), T * T, 0);
        ev[nxt] = async_work_group_copy(Bs[nxt], B + b_tile(t + 1), T * T, ev[nxt]);
    }
    wait_group_events(1, &ev[cur]);   // tile t has arrived
    multiply_tile(As[cur], Bs[cur], &acc);
    barrier(CLK_LOCAL_MEM_FENCE);
}`,
    cpp: () => `#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
namespace cg = cooperative_groups;

// Double buffering with cp.async: global -> shared without passing through
// registers, so tile k+1 loads while tile k is multiplied.
auto block = cg::this_thread_block();
__shared__ half As[2][TILE], Bs[2][TILE];
cg::memcpy_async(block, As[0], a_tile(0), sizeof(As[0]));
cg::memcpy_async(block, Bs[0], b_tile(0), sizeof(Bs[0]));
for (int k = 0; k < K_TILES; ++k) {
    if (k + 1 < K_TILES) {
        cg::memcpy_async(block, As[(k + 1) % 2], a_tile(k + 1), sizeof(As[0]));
        cg::memcpy_async(block, Bs[(k + 1) % 2], b_tile(k + 1), sizeof(Bs[0]));
        cg::wait_prior<1>(block);      // tile k is ready; k+1 still in flight
    } else {
        cg::wait(block);
    }
    mma_tile(As[k % 2], Bs[k % 2], acc);  // tensor-core math on tile k
    block.sync();
}`,
    python: () => `# Triton pipelines the loop for you: with num_stages, loads for later
# iterations are issued early (cp.async on NVIDIA Ampere and newer).
for k in tl.range(0, K, BK, num_stages=3):
    a = tl.load(a_ptr + rm[:, None] * K + (k + rk)[None, :])
    b = tl.load(b_ptr + (k + rk)[:, None] * N + rn[None, :])
    acc += tl.dot(a, b)`,
    rust: () => `// SPIR-V/Vulkan has no async global->shared copy, so rust-gpu can't express
// this step. The closest portable pattern is manual double buffering: load
// the next tile into registers before computing on the current one.`,
  },
  'gemm-tma': {
    c: () => `// No OpenCL equivalent: TMA is an NVIDIA Hopper (and newer) feature.`,
    cpp: () => `#include <cuda/barrier>
namespace cde = cuda::device::experimental;
using barrier = cuda::barrier<cuda::thread_scope_block>;

// Host side: describe the matrix once with cuTensorMapEncodeTiled and pass
// the CUtensorMap as a __grid_constant__ kernel parameter.
__global__ void gemm(const __grid_constant__ CUtensorMap a_map /*, ... */) {
    __shared__ alignas(128) half As[TM][TK];
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier bar;
    if (threadIdx.x == 0) { init(&bar, blockDim.x); cde::fence_proxy_async_shared_cta(); }
    __syncthreads();

    barrier::arrival_token token;
    if (threadIdx.x == 0) {
        // One thread describes the tile; the copy engine moves all of it.
        cde::cp_async_bulk_tensor_2d_global_to_shared(&As, &a_map, k0, row0, bar);
        token = cuda::device::barrier_arrive_tx(bar, 1, sizeof(As));
    } else {
        token = bar.arrive();
    }
    bar.wait(std::move(token));
    // ... tensor-core math on As ...
}`,
    python: () => `# Recent Triton versions expose TMA through tensor descriptors.
a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[K, 1],
                                   block_shape=[BM, BK])
b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[N, 1],
                                   block_shape=[BK, BN])
for k in tl.range(0, K, BK, num_stages=3):
    a = a_desc.load([pm * BM, k])     # one bulk tile copy
    b = b_desc.load([k, pn * BN])
    acc += tl.dot(a, b)`,
    rust: () => `// No Vulkan/SPIR-V equivalent: TMA is an NVIDIA Hopper (and newer) feature.`,
  },
};
