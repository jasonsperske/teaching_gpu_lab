// bench.cu — microbenchmarks that measure the constants GPU Teaching Lab models.
//
// Most tests launch ONE block, which runs on ONE SM, and time it with clock64()
// (SM cycles), so no profiler permissions are needed. Prints JSON on stdout.
//
//   nvcc -O3 -arch=sm_86 bench.cu -o bench && ./bench > results/<gpu>.json
//
// Every timed loop runs once to warm the instruction cache and again for real,
// and the best of several launches is kept.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e) { fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
typedef unsigned long long u64;
typedef long long i64;

enum Op { FMA, INT2, RSQRT, BARRIER };

// 32 * CH ops per iteration in CH independent dependency chains. INT2 is an add AND an xor per op.
template <int OP, int CH> __global__ void ops(float* out, i64* t0, i64* t1, float b, float c, int ib, int ic, int iters) {
  float x[CH]; int y[CH];
  for (int i = 0; i < CH; i++) { x[i] = b + i + threadIdx.x * 1e-3f; y[i] = ib + i + threadIdx.x; }
  i64 s = 0, e = 0;
  for (int rep = 0; rep < 2; rep++) {
    __syncthreads(); s = clock64();
    for (int k = 0; k < iters; k++) {
      #pragma unroll
      for (int j = 0; j < 32; j++) {
        #pragma unroll
        for (int i = 0; i < CH; i++) {
          if (OP == FMA) x[i] = fmaf(x[i], b, c);
          if (OP == INT2) y[i] = (y[i] + ib) ^ ic;
          if (OP == RSQRT) asm volatile("rsqrt.approx.ftz.f32 %0,%0;" : "+f"(x[i]));
          if (OP == BARRIER) __syncthreads();
        }
      }
    }
    e = clock64();
  }
  float sf = 0; int si = 0; for (int i = 0; i < CH; i++) { sf += x[i]; si += y[i]; }
  if (sf == 1.2345f && si == 77) out[0] = sf; // keep results alive
  t0[threadIdx.x] = s; t1[threadIdx.x] = e;
}

// m16n8k16 HMMA. F32ACC picks f32 or f16 accumulation (GA102 runs f32 at half rate).
template <int F32ACC, int CH> __global__ void mma(float* out, i64* t0, i64* t1, unsigned a, int iters) {
  float c[CH][4] = {}; unsigned h[CH][2] = {}; i64 s = 0, e = 0;
  for (int rep = 0; rep < 2; rep++) {
    __syncthreads(); s = clock64();
    for (int k = 0; k < iters; k++) {
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        #pragma unroll
        for (int i = 0; i < CH; i++) {
          if (F32ACC) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};" : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a));
          else asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%2,%2,%2},{%2,%2},{%0,%1};" : "+r"(h[i][0]), "+r"(h[i][1]) : "r"(a));
        }
      }
    }
    e = clock64();
  }
  float q = 0; for (int i = 0; i < CH; i++) q += c[i][0] + c[i][1] + c[i][2] + c[i][3] + h[i][0] + h[i][1];
  if (q == 1.2345f) out[0] = q;
  t0[threadIdx.x] = s; t1[threadIdx.x] = e;
}

// Self-pointing shared-memory chase: each lane loads word lane*stride, which holds its own address.
template <int CH> __global__ void shmem(int* out, i64* t0, i64* t1, int stride, int iters) {
  __shared__ int sm[2048];
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) sm[i] = i * 4;
  int p[CH]; for (int i = 0; i < CH; i++) p[i] = (threadIdx.x % 32) * stride * 4;
  i64 s = 0, e = 0;
  for (int rep = 0; rep < 2; rep++) {
    __syncthreads(); s = clock64();
    for (int k = 0; k < iters; k++) {
      #pragma unroll
      for (int j = 0; j < 16; j++) {
        #pragma unroll
        for (int i = 0; i < CH; i++) p[i] = *(int*)((char*)sm + p[i]);
      }
    }
    e = clock64();
  }
  int q = 0; for (int i = 0; i < CH; i++) q += p[i];
  if (q == 12345) out[0] = q;
  t0[threadIdx.x] = s; t1[threadIdx.x] = e;
}

// Absolute 64-bit pointer chase, so a step is one load with no address arithmetic.
__global__ void chase(u64 p, int warm, int n, u64* out, i64* t) {
  for (int i = 0; i < warm; i++) p = *(const u64*)p;
  i64 s = clock64();
  for (int i = 0; i < n; i++) p = *(const u64*)p;
  i64 e = clock64(); out[0] = p; t[0] = e - s;
}
// Dependent load of a page base, then of base+off: is the second in the fetched sector?
__global__ void sector(const unsigned char* a, int off, int n, size_t start, i64* t, unsigned* o) {
  unsigned z = 0; i64 s = clock64();
  for (int i = 0; i < n; i++) { const unsigned char* b = a + start + (size_t)i * 8192; z = *(const unsigned*)(b + z); if (off) z = *(const unsigned*)(b + off + z); }
  i64 e = clock64(); t[0] = e - s; o[0] = z;
}
__global__ void zero(unsigned* a, size_t n) { for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a[i] = 0; }
__global__ void vadd(const float* a, const float* b, float* c, size_t stride) { size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * stride; c[i] = a[i] + b[i]; }
__global__ void readAll(const float4* a, size_t n, float* o) { float s = 0; for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { float4 v = a[i]; s += v.x + v.y + v.z + v.w; } if (s == 1.2345f) o[0] = s; }
// Every SM reads all of a buffer that fits L2 but not L1.
__global__ void readL2(const float4* a, size_t n, int reps, float* o) { float s = 0; for (int r = 0; r < reps; r++) for (size_t i = threadIdx.x; i < n; i += blockDim.x) { float4 v = a[(i + blockIdx.x * 977u * blockDim.x) % n]; s += v.x + v.y + v.z + v.w; } if (s == 1.2345f) o[0] = s; }

// One warp. mode 0: all lanes run A; 1: all run B; 2: even lanes A, odd lanes B.
__global__ void divergeMem(u64 a, u64 b, int n, int mode, u64* o, i64* t0, i64* t1) {
  int lane = threadIdx.x; bool A = mode == 0 || (mode == 2 && !(lane & 1)); u64 p, q; __syncthreads(); i64 s = clock64();
  if (A) { p = a; for (int i = 0; i < n; i++) p = *(const u64*)p; q = p * 3; }
  else { p = b; for (int i = 0; i < n; i++) p = *(const u64*)p; q = p ^ 0x55; }
  __syncthreads(); i64 e = clock64(); o[0] = q; t0[lane] = s; t1[lane] = e;
}
__global__ void divergeMath(u64 a, int n, int mode, float* o, i64* t0, i64* t1) {
  int lane = threadIdx.x; bool A = mode == 0 || (mode == 2 && !(lane & 1)); float x = lane; __syncthreads(); i64 s = clock64();
  if (A) { u64 p = a; for (int i = 0; i < n; i++) p = *(const u64*)p; x += (float)(p & 255); }
  else { for (int i = 0; i < n * 20; i++) x = fmaf(x, 1.0001f, 0.5f); }
  __syncthreads(); i64 e = clock64(); if (x == 1.2345f) o[0] = x; t0[lane] = s; t1[lane] = e;
}
// Core of kernels.ts sharedTranspose: write a row, sync, read a column, sync.
template <int PAD> __global__ void transpose(const float* in, float* out, i64* t0, i64* t1) {
  __shared__ float tile[32][32 + PAD]; int tid = threadIdx.x; float v = in[tid]; i64 s = 0;
  for (int rep = 0; rep < 2; rep++) {
    __syncthreads(); s = clock64();
    for (int i = 0; i < 64; i++) {
      int row = tid / 32 + 8 * (i & 3);
      *(volatile float*)&tile[row][tid % 32] = v; __syncthreads();
      v += *(volatile float*)&tile[tid % 32][row]; __syncthreads();
    }
  }
  i64 e = clock64(); out[tid] = v; t0[tid] = s; t1[tid] = e;
}
// Keep N floats live and record which SM each block ran on and when.
template <int N> __global__ void occ(float* o, i64* rec, float seed) {
  float x[N]; for (int i = 0; i < N; i++) x[i] = seed * i + threadIdx.x;
  unsigned sm; asm volatile("mov.u32 %0,%%smid;" : "=r"(sm)); i64 s = clock64();
  while (clock64() - s < 3000000LL) {
    #pragma unroll
    for (int i = 0; i < N; i++) x[i] = fmaf(x[i], x[(i + 1) % N], x[(i + 7) % N]);
  }
  i64 e = clock64(); float q = 0;
  #pragma unroll
  for (int i = 0; i < N; i++) q = q * 1.01f + x[i];
  if (q == 1.2345f) o[0] = q;
  if (threadIdx.x == 0) { rec[blockIdx.x * 3] = sm; rec[blockIdx.x * 3 + 1] = s; rec[blockIdx.x * 3 + 2] = e; }
}
__global__ void clockRate(i64* o) {
  i64 n0, n1, c0 = clock64(); asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(n0));
  float x = n0; while (clock64() - c0 < 200000000LL) x = x * 1.01f + 1;
  i64 c1 = clock64(); asm volatile("mov.u64 %0,%%globaltimer;" : "=l"(n1));
  if (x == 1) o[3] = 1; o[0] = c1 - c0; o[1] = n1 - n0;
}

static i64 *d0, *d1; static float* fo;
static double span(int threads) {
  std::vector<i64> a(threads), b(threads);
  CK(cudaMemcpy(a.data(), d0, threads * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), d1, threads * 8, cudaMemcpyDeviceToHost));
  return double(*std::max_element(b.begin(), b.end()) - *std::min_element(a.begin(), a.end()));
}
static double bestSpan(int threads, const std::function<void()>& launch, int tries = 7) {
  double best = 1e30; for (int i = 0; i < tries; i++) { launch(); CK(cudaDeviceSynchronize()); best = std::min(best, span(threads)); } return best;
}
static double wallMs(const std::function<void()>& launch, int tries = 8) {
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); double best = 1e30;
  for (int i = 0; i < tries; i++) { cudaEventRecord(a); launch(); cudaEventRecord(b); CK(cudaDeviceSynchronize()); float ms; cudaEventElapsedTime(&ms, a, b); best = std::min(best, (double)ms); }
  return best;
}
// One random cycle of absolute pointers through `bytes`, one node per `stride` bytes.
struct Ring { u64* d; std::vector<u64> starts; };
static Ring ring(size_t bytes, size_t stride) {
  size_t n = bytes / stride; std::vector<unsigned> ord(n); std::iota(ord.begin(), ord.end(), 0u); std::mt19937 g(1); std::shuffle(ord.begin(), ord.end(), g);
  Ring r; CK(cudaMalloc(&r.d, bytes)); u64 base = (u64)r.d; std::vector<u64> v(bytes / 8, 0);
  for (size_t i = 0; i < n; i++) v[(size_t)ord[i] * stride / 8] = base + (u64)ord[(i + 1) % n] * stride;
  for (int k = 0; k < 8; k++) r.starts.push_back(base + (u64)ord[k * n / 8] * stride);
  CK(cudaMemcpy(r.d, v.data(), bytes, cudaMemcpyHostToDevice)); return r;
}
template <int OP, int CH> double opSpan(int warps, int it) { return bestSpan(warps * 32, [&] { ops<OP, CH><<<1, warps * 32>>>(fo, d0, d1, 1.0001f, 0.3f, 3, 7, it); }); }
template <int F, int CH> double mmaSpan(int warps, int it) { return bestSpan(warps * 32, [&] { mma<F, CH><<<1, warps * 32>>>(fo, d0, d1, 0x3c003c00, it); }); }
template <int N> int occRun(int threads, int sms) {
  int blocks = sms * 64; i64* r; CK(cudaMalloc(&r, blocks * 24));
  occ<N><<<blocks, threads>>>(fo, r, 1.0001f); CK(cudaDeviceSynchronize());
  std::vector<i64> v(blocks * 3); CK(cudaMemcpy(v.data(), r, blocks * 24, cudaMemcpyDeviceToHost)); cudaFree(r);
  int best = 0;
  for (int s = 0; s < 1024; s++) { std::vector<std::pair<i64, int>> ev; for (int i = 0; i < blocks; i++) if (v[i * 3] == s) { ev.push_back({v[i * 3 + 1], 1}); ev.push_back({v[i * 3 + 2], -1}); } std::sort(ev.begin(), ev.end()); int c = 0; for (auto& e : ev) best = std::max(best, c += e.second); }
  return best;
}

int main() {
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); int regs; CK(cudaDeviceGetAttribute(&regs, cudaDevAttrMaxRegistersPerMultiprocessor, 0));
  CK(cudaMalloc(&d0, 8192 * 8)); CK(cudaMalloc(&d1, 8192 * 8)); CK(cudaMalloc(&fo, 4096));
  clockRate<<<1, 32>>>(d0); CK(cudaDeviceSynchronize()); i64 c[2]; CK(cudaMemcpy(c, d0, 16, cudaMemcpyDeviceToHost)); double ghz = double(c[0]) / c[1];
  const int sms = p.multiProcessorCount;
  printf("{\n  \"device\": {\"name\": \"%s\", \"computeCapability\": \"%d.%d\", \"sms\": %d, \"smClockGHz\": %.3f, \"l2KB\": %d, \"registersPerSM\": %d, \"maxWarpsPerSM\": %d, \"maxSharedKB\": %.0f},\n", p.name, p.major, p.minor, sms, ghz, p.l2CacheSize / 1024, regs, p.maxThreadsPerMultiProcessor / 32, p.sharedMemPerBlockOptin / 1024.0);

  const int it = 64;
  printf("  \"latency\": {\"fma\": %.2f, \"int\": %.2f, \"rsqrt\": %.2f, \"mmaF32\": %.2f},\n", opSpan<FMA, 1>(1, it) / (it * 32.0), opSpan<INT2, 1>(1, it) / (it * 64.0), opSpan<RSQRT, 1>(1, it) / (it * 32.0), mmaSpan<1, 1>(1, it) / (it * 8.0));
  const int w = 4; // one warp per scheduler: higher counts read lower, for reasons not yet explained
  printf("  \"throughput\": {\"warps\": %d, \"fmaPerCycle\": %.3f, \"intPerCycle\": %.3f, \"rsqrtPerCycle\": %.3f, \"mmaF32CyclesPerScheduler\": %.2f, \"mmaF16CyclesPerScheduler\": %.2f},\n", w,
    w * it * 256.0 / opSpan<FMA, 8>(w, it), w * it * 512.0 / opSpan<INT2, 8>(w, it), w * it * 256.0 / opSpan<RSQRT, 8>(w, it), 4 * mmaSpan<1, 4>(w, it) / (w * it * 32.0), 4 * mmaSpan<0, 4>(w, it) / (w * it * 32.0));
  printf("  \"barrierCycles\": {");
  for (int n : {1, 4, 8, 32}) printf("%s\"%d\": %.2f", n == 1 ? "" : ", ", n, opSpan<BARRIER, 1>(n, it) / (it * 32.0));
  printf("},\n  \"shared\": {\"strideLatency\": {"); bool f = true;
  for (int st : {0, 1, 2, 4, 8, 16, 32, 33}) { printf("%s\"%d\": %.2f", f ? "" : ", ", st, bestSpan(32, [&] { shmem<1><<<1, 32>>>((int*)fo, d0, d1, st, it); }) / (it * 16.0)); f = false; }
  printf("}, \"strideCyclesPerLoad\": {"); f = true;
  for (int st : {0, 1, 2, 4, 8, 16, 32, 33}) { printf("%s\"%d\": %.2f", f ? "" : ", ", st, bestSpan(256, [&] { shmem<4><<<1, 256>>>((int*)fo, d0, d1, st, it); }) / (it * 16.0 * 4 * 8)); f = false; }
  printf("}},\n  \"loadLatencyByKB\": {"); f = true; i64 t;
  for (size_t kb : {16, 32, 64, 96, 112, 128, 160, 256, 1024, 4096, 6144, 8192, 16384}) {
    Ring r = ring(kb * 1024, 128); int n = kb * 8; double best = 1e30;
    for (int k = 0; k < 3; k++) { chase<<<1, 1>>>(r.starts[0], 2 * n, n, (u64*)fo, d0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&t, d0, 8, cudaMemcpyDeviceToHost)); best = std::min(best, double(t) / n); }
    printf("%s\"%zu\": %.1f", f ? "" : ", ", kb, best); f = false; cudaFree(r.d);
  }
  { Ring r = ring(256u << 20, 128); double best = 1e30; // each run starts at an unvisited point of the cycle
    for (u64 s : r.starts) { chase<<<1, 1>>>(s, 0, 20000, (u64*)fo, d0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&t, d0, 8, cudaMemcpyDeviceToHost)); best = std::min(best, t / 20000.0); }
    printf("},\n  \"dramLatency\": %.1f,\n", best); cudaFree(r.d); }
  { unsigned char* a; size_t sz = (size_t)2 << 30, cur = 0; CK(cudaMalloc(&a, sz)); zero<<<2048, 256>>>((unsigned*)a, sz / 4); CK(cudaDeviceSynchronize());
    printf("  \"sectorPairLatency\": {"); f = true;
    for (int off : {0, 4, 28, 32, 64, 128}) { double best = 1e30; for (int k = 0; k < 3; k++) { if (cur + 4096ull * 8192 > sz) cur = 0; sector<<<1, 1>>>(a, off, 4096, cur, d0, (unsigned*)fo); cur += 4096ull * 8192; CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&t, d0, 8, cudaMemcpyDeviceToHost)); best = std::min(best, t / 4096.0); } printf("%s\"%d\": %.0f", f ? "" : ", ", off, best); f = false; }
    printf("},\n");
    size_t n4 = (1u << 30) / 16; double ms = wallMs([&] { readAll<<<sms * 32, 256>>>((float4*)a, n4, fo); }); double dram = (1u << 30) / ms / 1e6;
    size_t l2n = (3u << 20) / 16; double lm = wallMs([&] { readL2<<<sms, 1024>>>((float4*)a, l2n, 100, fo); }); double l2 = double(sms) * (3u << 20) * 100 / lm / 1e6;
    printf("  \"bandwidth\": {\"dramGBs\": %.0f, \"l2GBs\": %.0f},\n", dram, l2); cudaFree(a); }
  { size_t N = 16u << 20; float *a, *b, *o; CK(cudaMalloc(&a, N * 128)); CK(cudaMalloc(&b, N * 128)); CK(cudaMalloc(&o, N * 128)); zero<<<2048, 256>>>((unsigned*)a, N * 32); zero<<<2048, 256>>>((unsigned*)b, N * 32); zero<<<2048, 256>>>((unsigned*)o, N * 32); CK(cudaDeviceSynchronize());
    double base = 0; printf("  \"strideSlowdown\": {"); for (int st : {1, 2, 4, 8, 16, 32}) { double ms = wallMs([&] { vadd<<<(int)(N / 256), 256>>>(a, b, o, st); }); if (st == 1) base = ms; printf("%s\"%d\": %.2f", st == 1 ? "" : ", ", st, ms / base); } printf("},\n"); cudaFree(a); cudaFree(b); cudaFree(o); }
  { Ring a = ring(256u << 20, 256), b = ring(256u << 20, 512); double m[3], x[3], d[3];
    for (int k = 0; k < 3; k++) {
      m[k] = bestSpan(32, [&] { divergeMem<<<1, 32>>>(a.starts[0], b.starts[0], 2000, k, (u64*)fo, d0, d1); }) / 2000; // repeats hit L2
      d[k] = 1e30; for (int q = 0; q < 2; q++) { int z = 1 + k * 2 + q; divergeMem<<<1, 32>>>(a.starts[z], b.starts[z], 4000, k, (u64*)fo, d0, d1); CK(cudaDeviceSynchronize()); d[k] = std::min(d[k], span(32) / 4000); }
      x[k] = bestSpan(32, [&] { divergeMath<<<1, 32>>>(a.starts[0], 500, k, fo, d0, d1); });
    }
    printf("  \"divergence\": {\"note\": \"cycles; a = all lanes side A, b = all lanes side B, both = alternating lanes\", \"memMemL2\": {\"a\": %.0f, \"b\": %.0f, \"both\": %.0f}, \"memMemDram\": {\"a\": %.0f, \"b\": %.0f, \"both\": %.0f}, \"memMath\": {\"a\": %.0f, \"b\": %.0f, \"both\": %.0f}},\n", m[0], m[1], m[2], d[0], d[1], d[2], x[0], x[1], x[2]); cudaFree(a.d); cudaFree(b.d); }
  { float* in; CK(cudaMalloc(&in, 1 << 20)); printf("  \"transposeCore\": {\"unpadded\": %.0f, \"padded\": %.0f},\n", bestSpan(256, [&] { transpose<0><<<1, 256>>>(in, in + 65536, d0, d1); }), bestSpan(256, [&] { transpose<1><<<1, 256>>>(in, in + 65536, d0, d1); })); }
  printf("  \"occupancy\": [{\"live\": 4, \"threads\": 32, \"blocks\": %d}, {\"live\": 4, \"threads\": 128, \"blocks\": %d}, {\"live\": 56, \"threads\": 256, \"blocks\": %d}, {\"live\": 240, \"threads\": 64, \"blocks\": %d}]\n}\n", occRun<4>(32, sms), occRun<4>(128, sms), occRun<56>(256, sms), occRun<240>(64, sms));
}
