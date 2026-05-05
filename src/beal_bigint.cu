/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 pscamillo
 *
 * beal_bigint V3 — Frente B (by-C^z parametrization)
 *
 * GPU implementation of by-C^z parametrization for empirical verification
 * of Beal's conjecture. Iterates over (C, z), uses BSGS-style hash search
 * for (A, x, B, y) such that A^x + B^y = C^z.
 *
 * Target: NVIDIA Blackwell SM 12.0 (tested on RTX 5070, 12 GB VRAM).
 * Should run on any GPU with compute capability >= 7.0.
 *
 * Beal's conjecture: if A^x + B^y = C^z with x,y,z >= 3 and A,B,C >= 1,
 * then gcd(A, B, C) > 1. AMS holds a $1M prize for proof or counterexample.
 *
 * Inverted parametrization (Frente B):
 *   - Outer iterate: (C, z) with C^z < 2^128
 *   - For each (C, z, x), build hash {A^x mod P1 -> A_idx, x}
 *   - For each y, sweep B: target = (T - B^y) mod P1, lookup hash
 *
 * Reuses from V2.2:
 *   - Dual-prime Solinas (P1 = 2^61-31, P2 = 2^59-55)
 *   - 16-byte hash entry layout (k1 full 64b, k2_hash 16b, x 12b, A_idx 36b)
 *   - Knuth multiplicative hashing (eliminates Solinas algebraic FPs)
 *   - mulmod_solinas_dev, addmod_dev, knuth_hash
 *   - 128-bit big-int via __uint128_t (host) / GMP for verification
 *
 * v0 scope:
 *   - 128-bit fixed (LIMBS=2 conceptually; only host-side, mulmods are mod P_64)
 *   - Hash table dynamically allocated per (C, z, x) launch
 *   - No Bloom filter (hash table is L2-resident for small A_max, useless for large)
 *   - Single-launch (C, z, x, y) kernel pipeline
 *
 * Build:
 *   make ARCH=sm_120
 *
 * Usage:
 *   ./beal_bigint <bound> <expmin> <expmax> [--raw]
 *
 *   default (V1-compat): A,B,C all <= bound, A <= B, first (C,z) per sum.
 *                        Cross-validates with V1 ledger and Python oracle.
 *   --raw              : enumerate everything within T^(1/k); A,B may exceed
 *                        bound. Reveals territory V1/V2.2 never covered.
 *
 * Example calls:
 *   ./beal_bigint  50 3 6           # sanity: must produce 17 hits (V1-compat)
 *   ./beal_bigint  50 3 6 --raw     # raw: should produce ~39 (1000+ unique sums)
 *   ./beal_bigint 100 3 10          # oracle: must produce 50 hits
 *   ./beal_bigint  10 3 38          # explore C<=10 to 128-bit ceiling
 */

#include <cuda_runtime.h>
#include <gmp.h>
#include <signal.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t e = call; \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

// ============================================================================
// Solinas dual-prime constants (identical to V1/V2.2)
// ============================================================================

constexpr uint64_t P1 = (1ULL << 61) - 31;   // 2305843009213693921
constexpr uint64_t P2 = (1ULL << 59) - 55;   // 576460752303423433
constexpr uint64_t C1 = 248;                  // 2^64 mod P1
constexpr uint64_t C2 = 1760;                 // 2^64 mod P2

constexpr uint64_t KNUTH = 0x9E3779B97F4A7C15ULL;

// Frente B constraints
static constexpr uint64_t MAX_BOUND = (1ULL << 36) - 1;   // 36-bit A_idx
static constexpr uint32_t MAX_EXPMAX = (1u << 12) - 1;    // 12-bit x field

// ============================================================================
// Modular arithmetic — copied verbatim from V2.2 (validated)
// ============================================================================

template<uint64_t P, uint64_t C>
__device__ __forceinline__ uint64_t mulmod_solinas_dev(uint64_t a, uint64_t b) {
    uint64_t lo = a * b;
    uint64_t hi = __umul64hi(a, b);
    uint64_t X_lo = hi * C;
    uint64_t X_hi = __umul64hi(hi, C);
    uint64_t Y_lo = X_lo + lo;
    uint64_t Y_hi = X_hi + ((Y_lo < X_lo) ? 1ULL : 0ULL);
    uint64_t W = Y_hi * C;
    uint64_t result = Y_lo + W;
    uint64_t carry = (result < Y_lo) ? 1ULL : 0ULL;
    uint64_t before = result;
    result += carry * C;
    if (result < before) result += C;
    result %= P;
    return result;
}

template<uint64_t P>
__device__ __forceinline__ uint64_t addmod_dev(uint64_t a, uint64_t b) {
    uint64_t r = a + b;
    if (r >= P) r -= P;
    return r;
}

template<uint64_t P>
__device__ __forceinline__ uint64_t submod_dev(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + P - b);
}

static inline uint64_t mulmod_host(uint64_t a, uint64_t b, uint64_t P) {
    return (uint64_t)(((__uint128_t)a * b) % P);
}

// ============================================================================
// Hash entry layout (16 bytes, Frente B repurposed from V2.2)
//
//   part1 (u64): A^x mod P1
//   part2 (u64): bits  0..15  k2_hash (Knuth-mixed from A^x mod P2, 16 bits)
//                bits 16..27  x       (12 bits, max 4095)
//                bits 28..63  A_idx   (A - 1, 36 bits, max 6.87×10^10)
//
//   Sentinel: part1 == 0 (A^x mod P1 = 0 only if P1 | A^x; since A < P1 and P1
//             prime, A^x mod P1 ∈ [1, P1) always; sentinel is safe).
// ============================================================================

struct HashEntry {
    uint64_t part1;
    uint64_t part2;
};

__device__ __host__ __forceinline__ uint64_t pack_part2(
    uint64_t k2_p2, uint32_t x, uint64_t A_idx)
{
    uint64_t k2_hash    = (k2_p2 * KNUTH) >> 48;
    uint64_t k2_field   = k2_hash & 0xFFFFULL;
    uint64_t x_field    = ((uint64_t)x & 0xFFFULL) << 16;
    uint64_t Aidx_field = (A_idx & 0xFFFFFFFFFULL) << 28;
    return k2_field | x_field | Aidx_field;
}

__device__ __forceinline__ bool unpack_match(
    const HashEntry e, uint64_t k1, uint32_t k2_hash_query,
    uint32_t* outA, uint32_t* outX)
{
    if (e.part1 != k1) return false;
    uint32_t stored_k2_hash = (uint32_t)(e.part2 & 0xFFFFULL);
    if (stored_k2_hash != k2_hash_query) return false;
    *outX = (uint32_t)((e.part2 >> 16) & 0xFFFULL);
    *outA = (uint32_t)(((e.part2 >> 28) & 0xFFFFFFFFFULL) + 1);
    return true;
}

__device__ __host__ __forceinline__ uint32_t knuth_hash(uint64_t key, uint32_t mask) {
    return (uint32_t)((key * KNUTH) >> 32) & mask;
}

// ============================================================================
// Candidate output (host-side verification needed)
// ============================================================================

struct Candidate {
    uint32_t A;
    uint32_t x;
    uint32_t B;
    uint32_t y;
};

// ============================================================================
// Kernel 1: build hash table {A^x mod P1 -> (A, x)} for A in [1, A_max]
// ============================================================================

__global__ void build_hash_kernel(
    uint32_t A_max, uint32_t x,
    HashEntry* __restrict__ H,
    uint32_t* __restrict__ epoch_arr, uint32_t current_epoch,
    uint32_t Hmask)
{
    uint64_t gid_start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride    = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t gid = gid_start; gid < A_max; gid += stride) {
        uint32_t A = (uint32_t)(gid + 1);
        uint64_t A_u = A;

        // Compute A^x mod P1 and mod P2
        uint64_t Ax_p1 = 1, Ax_p2 = 1;
        for (uint32_t i = 0; i < x; i++) {
            Ax_p1 = mulmod_solinas_dev<P1, C1>(Ax_p1, A_u);
            Ax_p2 = mulmod_solinas_dev<P2, C2>(Ax_p2, A_u);
        }

        // M4: epoch-based sentinel. Slot is "valid" if epoch_arr[slot] == current_epoch.
        // Stale slots (epoch != current) treated as empty without memset.
        uint64_t part2_value = pack_part2(Ax_p2, x, (uint64_t)(A - 1));
        uint32_t slot = knuth_hash(Ax_p1, Hmask);

        while (true) {
            uint32_t prev_epoch = epoch_arr[slot];      // racy load OK
            if (prev_epoch == current_epoch) {
                // Slot owned by another thread in current epoch — probe forward
                slot = (slot + 1) & Hmask;
                continue;
            }
            // Stale or never-set: try to claim
            uint32_t cas_result = atomicCAS(&epoch_arr[slot], prev_epoch, current_epoch);
            if (cas_result == prev_epoch) {
                // Won the slot. Write H[slot] (no race: we own it).
                H[slot].part1 = Ax_p1;
                H[slot].part2 = part2_value;
                break;
            }
            // Lost CAS — retry same slot
        }
    }
}

// ============================================================================
// Kernel 2: sweep B in [1, B_max], lookup (T - B^y) mod P1 in hash
// ============================================================================

__global__ void sweep_kernel(
    uint64_t T_p1, uint64_t T_p2,
    uint32_t B_max, uint32_t y,
    const HashEntry* __restrict__ H, uint32_t Hmask,
    Candidate* __restrict__ out, uint32_t* __restrict__ out_count,
    uint32_t out_max)
{
    uint64_t gid_start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride    = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t gid = gid_start; gid < B_max; gid += stride) {
        uint32_t B = (uint32_t)(gid + 1);
        uint64_t B_u = B;

        // Compute B^y mod P1 and mod P2
        uint64_t By_p1 = 1, By_p2 = 1;
        for (uint32_t i = 0; i < y; i++) {
            By_p1 = mulmod_solinas_dev<P1, C1>(By_p1, B_u);
            By_p2 = mulmod_solinas_dev<P2, C2>(By_p2, B_u);
        }

        // target = (T - B^y) mod P
        uint64_t target_p1 = submod_dev<P1>(T_p1, By_p1);
        uint64_t target_p2 = submod_dev<P2>(T_p2, By_p2);
        uint32_t target_k2_hash = (uint32_t)((target_p2 * KNUTH) >> 48) & 0xFFFFu;

        // Hash lookup with linear probing
        uint32_t slot = knuth_hash(target_p1, Hmask);
        // Bounded probing: stop after Hmask+1 probes (full table scanned)
        // In practice, stop at empty slot.
        for (uint32_t probes = 0; probes <= Hmask; probes++) {
            HashEntry e = H[slot];
            if (e.part1 == 0) break;     // empty slot — no match possible
            uint32_t A, x;
            if (unpack_match(e, target_p1, target_k2_hash, &A, &x)) {
                // Candidate: A^x + B^y ≡ T (mod P1, mod P2 partial)
                uint32_t idx = atomicAdd(out_count, 1u);
                if (idx < out_max) {
                    out[idx] = {A, x, B, y};
                }
                // Continue probing: another slot may also match (different A)
            }
            slot = (slot + 1) & Hmask;
        }
    }
}

// ============================================================================
// M3.8 Mega-sweep: single launch handles ALL y values for a given (C, z, x).
// Grid Y dim = (expmax - expmin + 1). Each block (gridIdx.x, gridIdx.y) covers
// (B range, y). B_max varies per y; passed via device array.
// Eliminates 12-30 launch overheads per (C, z, x) cycle.
// ============================================================================

__global__ void sweep_mega_kernel(
    uint64_t T_p1, uint64_t T_p2,
    uint32_t expmin,
    const uint32_t* __restrict__ B_max_arr,   // [y - expmin] -> B_max (0 = skip)
    const HashEntry* __restrict__ H,
    const uint32_t* __restrict__ epoch_arr, uint32_t current_epoch,
    uint32_t Hmask,
    Candidate* __restrict__ out, uint32_t* __restrict__ out_count,
    uint32_t out_max)
{
    uint32_t y_idx = blockIdx.y;
    uint32_t y = expmin + y_idx;
    uint32_t B_max = B_max_arr[y_idx];
    if (B_max == 0) return;

    uint64_t gid_start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride    = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t gid = gid_start; gid < B_max; gid += stride) {
        uint32_t B = (uint32_t)(gid + 1);
        uint64_t B_u = B;

        uint64_t By_p1 = 1, By_p2 = 1;
        for (uint32_t i = 0; i < y; i++) {
            By_p1 = mulmod_solinas_dev<P1, C1>(By_p1, B_u);
            By_p2 = mulmod_solinas_dev<P2, C2>(By_p2, B_u);
        }

        uint64_t target_p1 = submod_dev<P1>(T_p1, By_p1);
        uint64_t target_p2 = submod_dev<P2>(T_p2, By_p2);
        uint32_t target_k2_hash = (uint32_t)((target_p2 * KNUTH) >> 48) & 0xFFFFu;

        uint32_t slot = knuth_hash(target_p1, Hmask);
        for (uint32_t probes = 0; probes <= Hmask; probes++) {
            // M4: empty = epoch != current
            if (epoch_arr[slot] != current_epoch) break;
            HashEntry e = H[slot];
            uint32_t A, x;
            if (unpack_match(e, target_p1, target_k2_hash, &A, &x)) {
                uint32_t idx = atomicAdd(out_count, 1u);
                if (idx < out_max) {
                    out[idx] = {A, x, B, y};
                }
            }
            slot = (slot + 1) & Hmask;
        }
    }
}

// ============================================================================
// Host helpers
// ============================================================================

// Power-of-2 hash size for given A_max (load factor 2x).
static uint32_t hash_size_for(uint64_t A_max) {
    uint64_t target = A_max * 2;
    uint32_t H = 1024;          // minimum
    while ((uint64_t)H < target) H <<= 1;
    return H;
}

// Compute T = C^z exactly in 128 bits. Returns false if T >= 2^128.
static bool pow128(uint32_t C, uint32_t z, __uint128_t* out_T) {
    __uint128_t T = 1;
    __uint128_t Cu = C;
    for (uint32_t i = 0; i < z; i++) {
        // Overflow check: T * C > 2^128 - 1 ?
        if (T > (((__uint128_t)-1) / Cu)) return false;
        T *= Cu;
    }
    *out_T = T;
    return true;
}

// Compute floor(T^(1/k)) using GMP iroot.
// Reuses static mpz_t to avoid malloc churn.
static uint64_t iroot128(__uint128_t T, uint32_t k) {
    static thread_local mpz_t z, r;
    static thread_local bool initialized = false;
    if (!initialized) {
        mpz_init(z);
        mpz_init(r);
        initialized = true;
    }
    uint64_t lo = (uint64_t)T;
    uint64_t hi = (uint64_t)(T >> 64);
    mpz_set_ui(z, hi);
    mpz_mul_2exp(z, z, 64);
    mpz_add_ui(z, z, lo);
    mpz_root(r, z, k);
    if (mpz_fits_ulong_p(r)) return mpz_get_ui(r);
    return (uint64_t)-1;
}

// Verify A^x + B^y == C^z with full GMP precision.
// Reuses static mpz_t to avoid per-call malloc/free.
static bool verify_gmp(uint32_t A, uint32_t x, uint32_t B, uint32_t y,
                       uint32_t C, uint32_t z) {
    static thread_local mpz_t lhs, rhs, t;
    static thread_local bool initialized = false;
    if (!initialized) {
        mpz_inits(lhs, rhs, t, NULL);
        initialized = true;
    }
    mpz_ui_pow_ui(lhs, A, x);
    mpz_ui_pow_ui(t,   B, y);
    mpz_add(lhs, lhs, t);
    mpz_ui_pow_ui(rhs, C, z);
    return (mpz_cmp(lhs, rhs) == 0);
}

static uint32_t gcd3(uint32_t a, uint32_t b, uint32_t c) {
    auto g2 = [](uint32_t x, uint32_t y) {
        while (y) { uint32_t t = x % y; x = y; y = t; }
        return x;
    };
    return g2(g2(a, b), c);
}

// ============================================================================
// Ledger / checkpoint helpers (M3)
// ============================================================================

static bool file_exists(const char* path) {
    if (!path) return false;
    FILE* f = fopen(path, "r");
    if (f) { fclose(f); return true; }
    return false;
}

static void append_ledger(const char* path,
                          uint64_t bound, uint32_t expmin, uint32_t expmax,
                          uint64_t c_min, uint64_t c_max,
                          const char* mode, const char* verify_mode,
                          double wall_s,
                          uint64_t candidates, uint64_t confirmed,
                          uint64_t unique_hits, uint64_t fps, uint64_t coprime,
                          const char* result_file, const char* notes)
{
    if (!path) return;
    bool exists = file_exists(path);
    FILE* f = fopen(path, "a");
    if (!f) {
        fprintf(stderr, "WARNING: cannot open ledger %s\n", path);
        return;
    }
    if (!exists) {
        fprintf(f, "bound,expmin,expmax,c_min,c_max,mode,verify_mode,"
                   "wall_seconds,candidates,confirmed,unique_hits,fps,coprime_hits,"
                   "date,gpu,result_file,notes\n");
    }
    char date[64];
    time_t t = time(NULL);
    strftime(date, sizeof(date), "%Y-%m-%d %H:%M", localtime(&t));
    fprintf(f, "%llu,%u,%u,%llu,%llu,%s,%s,%.3f,%llu,%llu,%llu,%llu,%llu,%s,RTX5070,%s,%s\n",
            (unsigned long long)bound, expmin, expmax,
            (unsigned long long)c_min, (unsigned long long)c_max,
            mode, verify_mode, wall_s,
            (unsigned long long)candidates, (unsigned long long)confirmed,
            (unsigned long long)unique_hits, (unsigned long long)fps,
            (unsigned long long)coprime,
            date,
            result_file ? result_file : "",
            notes ? notes : "");
    fclose(f);
}

// Checkpoint format: single line "C z" — last completed (C, z) pair.
// Resume skips all (C', z') <= last (lex order).
static bool read_checkpoint(const char* path, uint32_t* out_C, uint32_t* out_z) {
    if (!path) return false;
    FILE* f = fopen(path, "r");
    if (!f) return false;
    int n = fscanf(f, "%u %u", out_C, out_z);
    fclose(f);
    return n == 2;
}

static void write_checkpoint(const char* path, uint32_t C, uint32_t z) {
    if (!path) return;
    FILE* f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "%u %u\n", C, z);
    fclose(f);
}

static void delete_checkpoint(const char* path) {
    if (!path) return;
    remove(path);
}

// ============================================================================
// M7: Incremental hits persistence
// Hits saved as binary records, appended after each (C, z) cycle.
// Format per record: 7 × uint32_t (A, x, B, y, C, z, gcd) = 28 bytes.
// File can be safely truncated mid-write (we just lose latest records).
// ============================================================================

struct HitRecord {
    uint32_t A, x, B, y, C, z, g;
};
static_assert(sizeof(HitRecord) == 28, "HitRecord must be 28 bytes");

static std::string derive_hits_path(const char* checkpoint_path) {
    if (!checkpoint_path) return "";
    return std::string(checkpoint_path) + ".hits";
}

static void append_hits_to_file(const std::string& path,
                                 const std::vector<HitRecord>& batch) {
    if (path.empty() || batch.empty()) return;
    FILE* f = fopen(path.c_str(), "ab");
    if (!f) {
        fprintf(stderr, "WARNING: cannot open hits file %s for append\n", path.c_str());
        return;
    }
    fwrite(batch.data(), sizeof(HitRecord), batch.size(), f);
    fflush(f);          // ensure on disk
    fsync(fileno(f));   // hard sync (overnight crash protection)
    fclose(f);
}

static size_t read_hits_from_file(const std::string& path,
                                   std::vector<std::tuple<uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t>>& out) {
    if (path.empty()) return 0;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return 0;
    HitRecord rec;
    size_t n = 0;
    while (fread(&rec, sizeof(HitRecord), 1, f) == 1) {
        out.emplace_back(rec.A, rec.x, rec.B, rec.y, rec.C, rec.z, rec.g);
        n++;
    }
    fclose(f);
    return n;
}

// ============================================================================
// M7: SIGINT handler — clean shutdown saving all in-flight state
// Set by main(), reads global flag in loop. Avoids partial writes.
// ============================================================================
static volatile sig_atomic_t g_shutdown_requested = 0;
static void sigint_handler(int) {
    g_shutdown_requested = 1;
    // Brief stderr signal so user knows it was received
    const char msg[] = "\n[INT received] requesting clean shutdown after current (C,z)...\n";
    write(STDERR_FILENO, msg, sizeof(msg) - 1);
}

// ============================================================================
// Main runner
// ============================================================================

struct Config {
    uint64_t bound = 0;
    uint32_t expmin = 3;
    uint32_t expmax = 6;
    bool raw_mode = false;
    uint64_t c_min = 0;       // 0 = use 2 (default)
    uint64_t c_max = 0;       // 0 = use bound (default)
    const char* ledger_path = nullptr;
    const char* checkpoint_path = nullptr;
    bool resume = false;
    bool skip_gmp_verify = false;
    uint32_t gmp_sample = 1;  // 1 = full verify; N = verify 1 in N
    const char* result_file = nullptr;  // for ledger record only
    const char* notes = "";
    // M6: skip extreme cases where A_max or B_max exceed threshold.
    // Default 10M cuts ~95% of kernel time at cost of losing few large hits.
    // Override with --max-Amax=N, or fully disable with --exhaustive.
    uint64_t max_a_b_extreme = 10000000ULL;   // 10M default
    bool exhaustive = false;
    // M7.1: checkpoint behavior
    // resume: kept for backwards-compat but now no-op (auto-resume is default)
    // restart: explicit flag to delete existing checkpoint+hits and start from zero
    bool restart = false;
};

static void usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s <bound> <expmin> <expmax> [options]\n"
        "  bound, expmin, expmax  positional, V1-style\n"
        "  --raw                  RAW mode (default: V1-compat with A,B<=bound + first cz)\n"
        "  --c-min N              start C iteration at N (default 2)\n"
        "  --c-max N              end C iteration at N (default = bound)\n"
        "  --ledger PATH          append summary line to CSV\n"
        "  --checkpoint PATH      checkpoint file (enables M7 incremental hits + auto-resume)\n"
        "  --resume               (deprecated, no-op — auto-resume is now default)\n"
        "  --restart              delete existing checkpoint+hits and start from zero\n"
        "  --skip-gmp-verify      bypass GMP verify (trust Solinas+Knuth k2)\n"
        "                         coprime hits ALWAYS verified (counterexample candidates)\n"
        "  --gmp-sample N         verify 1 in N hits (always verify coprimes)\n"
        "  --result-file PATH     just records this in ledger (for tee'd outputs)\n"
        "  --notes \"TEXT\"         notes column in ledger\n"
        "  --max-Amax=N           skip (C,z,x) where A_max>N or B_max>N (default 10M)\n"
        "  --exhaustive           disable extreme-case skip (cover full A_max,B_max)\n",
        prog);
}

static int parse_cli(int argc, char** argv, Config& cfg) {
    if (argc < 4) { usage(argv[0]); return 1; }
    cfg.bound  = (uint64_t)atoll(argv[1]);
    cfg.expmin = (uint32_t)atoi(argv[2]);
    cfg.expmax = (uint32_t)atoi(argv[3]);

    for (int i = 4; i < argc; i++) {
        const char* a = argv[i];
        auto next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "Missing arg for %s\n", flag); exit(1); }
            return argv[++i];
        };
        if      (strcmp(a, "--raw") == 0)               cfg.raw_mode = true;
        else if (strcmp(a, "--c-min") == 0)             cfg.c_min = (uint64_t)atoll(next("--c-min"));
        else if (strcmp(a, "--c-max") == 0)             cfg.c_max = (uint64_t)atoll(next("--c-max"));
        else if (strcmp(a, "--ledger") == 0)            cfg.ledger_path = next("--ledger");
        else if (strcmp(a, "--checkpoint") == 0)        cfg.checkpoint_path = next("--checkpoint");
        else if (strcmp(a, "--resume") == 0)            cfg.resume = true;     // M7.1: now no-op (auto-resume default)
        else if (strcmp(a, "--restart") == 0)           cfg.restart = true;
        else if (strcmp(a, "--skip-gmp-verify") == 0)   cfg.skip_gmp_verify = true;
        else if (strcmp(a, "--gmp-sample") == 0)        cfg.gmp_sample = (uint32_t)atoi(next("--gmp-sample"));
        else if (strcmp(a, "--result-file") == 0)       cfg.result_file = next("--result-file");
        else if (strcmp(a, "--notes") == 0)             cfg.notes = next("--notes");
        else if (strcmp(a, "--exhaustive") == 0)        cfg.exhaustive = true;
        else if (strncmp(a, "--max-Amax=", 11) == 0)    cfg.max_a_b_extreme = (uint64_t)atoll(a + 11);
        else if (strcmp(a, "--max-Amax") == 0)          cfg.max_a_b_extreme = (uint64_t)atoll(next("--max-Amax"));
        else { fprintf(stderr, "Unknown flag: %s\n", a); usage(argv[0]); return 1; }
    }
    return 0;
}

int main(int argc, char** argv) {
    Config cfg;
    if (parse_cli(argc, argv, cfg) != 0) return 1;

    uint64_t bound = cfg.bound;
    uint32_t expmin = cfg.expmin;
    uint32_t expmax = cfg.expmax;
    bool raw_mode = cfg.raw_mode;

    if (bound < 2)   bound = 2;
    if (expmin < 3)  expmin = 3;
    if (bound > MAX_BOUND || expmax > MAX_EXPMAX) {
        fprintf(stderr, "Out of range\n");
        return 1;
    }

    // Resolve c_min, c_max defaults
    uint64_t c_min = cfg.c_min ? cfg.c_min : 2;
    uint64_t c_max = cfg.c_max ? cfg.c_max : bound;
    if (c_min < 2) c_min = 2;
    if (c_max > bound) c_max = bound;

    // Verify mode label
    const char* verify_label;
    char verify_buf[32];
    if (cfg.skip_gmp_verify) verify_label = "skip-gmp";
    else if (cfg.gmp_sample > 1) {
        snprintf(verify_buf, sizeof(verify_buf), "sample-1in%u", cfg.gmp_sample);
        verify_label = verify_buf;
    } else verify_label = "full";

    // M7.1: auto-resume by default if checkpoint exists; --restart to overwrite
    uint32_t resume_C = 0, resume_z = 0;
    bool will_resume = false;
    std::string hits_file_path = derive_hits_path(cfg.checkpoint_path);

    if (cfg.checkpoint_path) {
        bool checkpoint_exists = read_checkpoint(cfg.checkpoint_path, &resume_C, &resume_z);
        if (checkpoint_exists && cfg.restart) {
            printf("[restart] --restart: deleting existing checkpoint and hits file.\n");
            delete_checkpoint(cfg.checkpoint_path);
            if (!hits_file_path.empty()) remove(hits_file_path.c_str());
            resume_C = 0; resume_z = 0;
            will_resume = false;
        } else if (checkpoint_exists) {
            printf("[auto-resume] checkpoint found at (C=%u, z=%u); continuing.\n",
                   resume_C, resume_z);
            printf("              Use --restart to discard and start from zero.\n");
            will_resume = true;
        }
    }

    printf("beal_bigint V3 — Frente B (by C^z) for Beal's conjecture\n");
    printf("  bound (A,B,C max) = %llu, C in [%llu, %llu], exp in [%u, %u]\n",
           (unsigned long long)bound,
           (unsigned long long)c_min, (unsigned long long)c_max,
           expmin, expmax);
    printf("  mode = %s, verify = %s\n",
           raw_mode ? "RAW (no A,B cap)" : "V1-compat (A<=B<=bound, first cz)",
           verify_label);
    printf("  P1 = 2^61 - 31, P2 = 2^59 - 55, big-int teto = 2^128\n");
    if (cfg.exhaustive) {
        printf("  M6 skip: DISABLED (--exhaustive: full coverage, slower)\n");
    } else {
        printf("  M6 skip: A_max,B_max > %llu (use --exhaustive to disable)\n",
               (unsigned long long)cfg.max_a_b_extreme);
    }
    if (cfg.ledger_path)     printf("  ledger:     %s\n", cfg.ledger_path);
    if (cfg.checkpoint_path) printf("  checkpoint: %s\n", cfg.checkpoint_path);

    // M7: SIGINT handler + hits file already prepared above (M7.1 auto-resume logic)
    if (!hits_file_path.empty()) {
        printf("  hits file:  %s\n", hits_file_path.c_str());
    }
    {
        struct sigaction sa = {};
        sa.sa_handler = sigint_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;     // no SA_RESTART: let blocking calls return
        sigaction(SIGINT, &sa, nullptr);
        sigaction(SIGTERM, &sa, nullptr);
    }
    printf("\n");

    // Allocate maximum hash table once. Limit: 8GB = 2^29 slots.
    constexpr uint32_t HMAX = 1U << 29;     // 512M slots = 8 GB
    HashEntry* d_H = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_H, (size_t)HMAX * sizeof(HashEntry)));

    // M4: epoch array (uint32_t per slot). Stale slots = epoch != current.
    // Eliminates per-(C,z,x) memset of d_H.
    uint32_t* d_epoch = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_epoch, (size_t)HMAX * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_epoch, 0, (size_t)HMAX * sizeof(uint32_t)));   // one-time init
    uint32_t current_epoch = 0;     // bumped per (C, z, x) cycle

    constexpr uint32_t OUT_MAX = 1U << 20;     // 1M candidates buffer (16MB)
    Candidate* d_out = nullptr;
    uint32_t*  d_out_count = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_out, OUT_MAX * sizeof(Candidate)));
    CUDA_CHECK(cudaMalloc((void**)&d_out_count, sizeof(uint32_t)));

    // M3.8: B_max array for mega-sweep (one entry per y in [expmin, expmax])
    uint32_t* d_B_max_arr = nullptr;
    constexpr uint32_t MAX_Y_RANGE = 64;        // expmax up to 4095, but realistic ≤ 64
    CUDA_CHECK(cudaMalloc((void**)&d_B_max_arr, MAX_Y_RANGE * sizeof(uint32_t)));
    std::vector<uint32_t> h_B_max_arr(MAX_Y_RANGE, 0);

    std::vector<Candidate> h_out(OUT_MAX);
    auto t_start = std::chrono::high_resolution_clock::now();

    // M3.9 instrumentation: split (C,z,x) cycle into 3 buckets to find gargalo
    double t_bucket_setup_ms = 0;    // host: iroot, hash_size, B_max array
    double t_bucket_gpu_ms   = 0;    // all GPU calls (includes sync waits)
    double t_bucket_post_ms  = 0;    // host: gcd, verify_gmp, emplace

    // M5 fine profiling: per-kernel cudaEvent timing
    cudaEvent_t ev_build_start, ev_build_end, ev_sweep_start, ev_sweep_end;
    CUDA_CHECK(cudaEventCreate(&ev_build_start));
    CUDA_CHECK(cudaEventCreate(&ev_build_end));
    CUDA_CHECK(cudaEventCreate(&ev_sweep_start));
    CUDA_CHECK(cudaEventCreate(&ev_sweep_end));
    double t_build_total_ms = 0;
    double t_sweep_total_ms = 0;
    uint64_t n_build_launches = 0;
    uint64_t n_sweep_launches = 0;
    // Histograms by kernel size — separate work into bins
    // For build: by A_max (workload). For sweep: by B_max_global × y_count.
    struct BinStats { double sum_ms = 0; uint64_t n = 0; };
    BinStats build_bins[8];   // bins by A_max: <1K, <10K, <100K, <1M, <10M, <100M, <1G, >=1G
    BinStats sweep_bins[8];   // bins by B_max: same scale

    uint64_t total_candidates = 0;
    uint64_t total_confirmed  = 0;
    uint64_t total_fps        = 0;
    uint64_t total_coprime    = 0;
    uint64_t total_skipped_xy = 0;     // (C,z,x) skipped because A_max > VRAM
    // M6 counters
    uint64_t total_skipped_extreme_a = 0;   // (C,z,x) skipped because A_max > threshold
    uint64_t total_skipped_extreme_b = 0;   // y-slots zeroed because B_max(y) > threshold

    // Output dedup set on host (canonical = (A, x, B, y, C, z) tuple).
    // For sanity tests we want explicit dedup of duplicate hits from kernel
    // (A row may be hashed in multiple slots when A^x collides under linear probing
    // — extra checks are bounded by load factor, ~2 expected probes max).
    // Use std::vector + sort+unique at the end.
    std::vector<std::tuple<uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t>> all_hits;

    // M7: on resume, load previously-saved hits from file
    if (will_resume && !hits_file_path.empty()) {
        size_t loaded = read_hits_from_file(hits_file_path, all_hits);
        if (loaded > 0) {
            printf("[auto-resume] loaded %zu previously-saved hits from %s\n",
                   loaded, hits_file_path.c_str());
            total_confirmed = loaded;
            // Note: total_candidates / total_coprime can't be perfectly reconstructed
            // from hits alone (we lose FPs and gcd info for sample mode). They restart
            // at 0 for this session — printed summary will reflect SESSION counts.
        }
    }

    // ------------------------------------------------------------------------
    // Outer loops: (C, z, x, y)
    // ------------------------------------------------------------------------
    uint32_t C_loop_min = (uint32_t)c_min;
    uint32_t C_loop_max = (uint32_t)c_max;
    uint64_t hit_seq = 0;     // monotonic hit counter (for --gmp-sample mode)

    // Progress reporting (stderr, every ~30s)
    auto t_progress = std::chrono::high_resolution_clock::now();
    constexpr double PROGRESS_INTERVAL_S = 30.0;

    for (uint32_t C = C_loop_min; C <= C_loop_max; C++) {
        // Pre-compute C^expmin in mod P1, mod P2.
        uint64_t Cz_p1 = 1, Cz_p2 = 1;
        uint64_t C_u = C;
        for (uint32_t i = 0; i < expmin - 1; i++) {
            Cz_p1 = mulmod_host(Cz_p1, C_u, P1);
            Cz_p2 = mulmod_host(Cz_p2, C_u, P2);
        }

        for (uint32_t z = expmin; z <= expmax; z++) {
            Cz_p1 = mulmod_host(Cz_p1, C_u, P1);
            Cz_p2 = mulmod_host(Cz_p2, C_u, P2);

            // Resume skip: if checkpoint says (rC, rz), skip everything <= (rC, rz)
            if (will_resume && resume_C != 0) {
                if (C < resume_C || (C == resume_C && z <= resume_z)) {
                    continue;
                }
            }

            // M7: snapshot all_hits size before this (C,z) for incremental append
            size_t hits_before_cz = all_hits.size();

            __uint128_t T_full;
            if (!pow128(C, z, &T_full)) {
                break;  // C^z >= 2^128 — and any larger z also overflows
            }
            uint64_t T_p1 = Cz_p1;
            uint64_t T_p2 = Cz_p2;

            for (uint32_t x = expmin; x <= expmax; x++) {
                auto t_iter_0 = std::chrono::high_resolution_clock::now();

                // A_max = floor(T^(1/x)), capped by bound in V1-compat mode
                uint64_t A_max_64 = iroot128(T_full, x);
                if (!raw_mode && A_max_64 > bound) A_max_64 = bound;
                if (A_max_64 < 1) continue;
                if (A_max_64 > MAX_BOUND) {
                    total_skipped_xy++;
                    continue;
                }
                uint32_t A_max = (uint32_t)A_max_64;

                // M6: skip (C,z,x) if A_max exceeds threshold (unless --exhaustive)
                if (!cfg.exhaustive && (uint64_t)A_max > cfg.max_a_b_extreme) {
                    total_skipped_extreme_a++;
                    continue;
                }

                // Hash table size
                uint32_t Hsize = hash_size_for(A_max);
                if (Hsize > HMAX) {
                    total_skipped_xy++;
                    continue;
                }
                uint32_t Hmask = Hsize - 1;

                // M3.8: precompute B_max for each y, find global max (host setup)
                uint32_t y_count = expmax - expmin + 1;
                if (y_count > MAX_Y_RANGE) y_count = MAX_Y_RANGE;
                uint32_t B_max_global = 0;
                for (uint32_t y = expmin; y < expmin + y_count; y++) {
                    uint64_t bm = iroot128(T_full, y);
                    if (!raw_mode && bm > bound) bm = bound;
                    if (bm > MAX_BOUND) bm = 0;
                    // M6: skip y-slots whose B_max exceeds threshold
                    if (!cfg.exhaustive && bm > cfg.max_a_b_extreme) {
                        bm = 0;
                        total_skipped_extreme_b++;
                    }
                    h_B_max_arr[y - expmin] = (uint32_t)bm;
                    if ((uint32_t)bm > B_max_global) B_max_global = (uint32_t)bm;
                }

                auto t_iter_1 = std::chrono::high_resolution_clock::now();

                // ---- GPU work bucket ----
                // M4: bump epoch instead of memset d_H
                current_epoch++;
                if (current_epoch == 0) {
                    // Wrapped after 2^32 cycles — full reset of epoch array
                    CUDA_CHECK(cudaMemset(d_epoch, 0,
                                          (size_t)HMAX * sizeof(uint32_t)));
                    current_epoch = 1;
                }

                dim3 block(256);
                dim3 grid_build((A_max + block.x - 1) / block.x);
                if (grid_build.x > 65535) grid_build.x = 65535;
                CUDA_CHECK(cudaEventRecord(ev_build_start));
                build_hash_kernel<<<grid_build, block>>>(
                    A_max, x, d_H, d_epoch, current_epoch, Hmask);
                CUDA_CHECK(cudaEventRecord(ev_build_end));

                CUDA_CHECK(cudaMemset(d_out_count, 0, sizeof(uint32_t)));

                if (B_max_global > 0) {
                    CUDA_CHECK(cudaMemcpy(d_B_max_arr, h_B_max_arr.data(),
                                          y_count * sizeof(uint32_t),
                                          cudaMemcpyHostToDevice));
                    dim3 grid_sweep((B_max_global + block.x - 1) / block.x, y_count);
                    if (grid_sweep.x > 65535) grid_sweep.x = 65535;
                    CUDA_CHECK(cudaEventRecord(ev_sweep_start));
                    sweep_mega_kernel<<<grid_sweep, block>>>(
                        T_p1, T_p2, expmin, d_B_max_arr,
                        d_H, d_epoch, current_epoch, Hmask,
                        d_out, d_out_count, OUT_MAX);
                    CUDA_CHECK(cudaEventRecord(ev_sweep_end));
                }

                uint32_t out_count = 0;
                CUDA_CHECK(cudaMemcpy(&out_count, d_out_count,
                                      sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (out_count > OUT_MAX) {
                    fprintf(stderr, "WARNING: candidate buffer overflow "
                            "(C=%u z=%u x=%u: %u > %u — y-loop hits truncated)\n",
                            C, z, x, out_count, OUT_MAX);
                    out_count = OUT_MAX;
                }
                if (out_count > 0) {
                    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out,
                                          out_count * sizeof(Candidate),
                                          cudaMemcpyDeviceToHost));
                }

                // M5: pull per-kernel timings (events already synced via memcpy above)
                {
                    float dt_build_f = 0, dt_sweep_f = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&dt_build_f, ev_build_start, ev_build_end));
                    t_build_total_ms += dt_build_f;
                    n_build_launches++;
                    int b_bin = 0;
                    uint32_t v = A_max;
                    while (v >= 10 && b_bin < 7) { v /= 10; b_bin++; }
                    build_bins[b_bin].sum_ms += dt_build_f;
                    build_bins[b_bin].n++;
                    if (B_max_global > 0) {
                        CUDA_CHECK(cudaEventElapsedTime(&dt_sweep_f, ev_sweep_start, ev_sweep_end));
                        t_sweep_total_ms += dt_sweep_f;
                        n_sweep_launches++;
                        int s_bin = 0;
                        uint32_t s = B_max_global;
                        while (s >= 10 && s_bin < 7) { s /= 10; s_bin++; }
                        sweep_bins[s_bin].sum_ms += dt_sweep_f;
                        sweep_bins[s_bin].n++;
                    }
                }

                auto t_iter_2 = std::chrono::high_resolution_clock::now();

                t_bucket_setup_ms += std::chrono::duration<double, std::milli>(t_iter_1 - t_iter_0).count();
                t_bucket_gpu_ms   += std::chrono::duration<double, std::milli>(t_iter_2 - t_iter_1).count();

                if (out_count == 0) continue;

                total_candidates += out_count;

                // ---- Host post bucket ----
                for (uint32_t i = 0; i < out_count; i++) {
                    const Candidate& c = h_out[i];
                    uint32_t g = gcd3(c.A, c.B, C);
                    bool is_coprime_candidate = (g == 1);
                    bool do_verify;
                    if (cfg.skip_gmp_verify)         do_verify = is_coprime_candidate;
                    else if (cfg.gmp_sample > 1)     do_verify = is_coprime_candidate
                                                              || (hit_seq % cfg.gmp_sample == 0);
                    else                              do_verify = true;
                    hit_seq++;

                    bool ok = do_verify ? verify_gmp(c.A, c.x, c.B, c.y, C, z) : true;
                    if (ok) {
                        total_confirmed++;
                        if (is_coprime_candidate) total_coprime++;
                        all_hits.emplace_back(c.A, c.x, c.B, c.y, C, z, g);
                    } else {
                        total_fps++;
                    }
                }

                auto t_iter_3 = std::chrono::high_resolution_clock::now();
                t_bucket_post_ms += std::chrono::duration<double, std::milli>(t_iter_3 - t_iter_2).count();
            }

            // Checkpoint after completing (C, z) pair
            if (cfg.checkpoint_path) {
                write_checkpoint(cfg.checkpoint_path, C, z);
            }

            // M7: append new hits from this (C,z) to disk
            if (!hits_file_path.empty() && all_hits.size() > hits_before_cz) {
                std::vector<HitRecord> batch;
                batch.reserve(all_hits.size() - hits_before_cz);
                for (size_t i = hits_before_cz; i < all_hits.size(); i++) {
                    uint32_t A, x, B, y, hC, hz, g;
                    std::tie(A, x, B, y, hC, hz, g) = all_hits[i];
                    batch.push_back({A, x, B, y, hC, hz, g});
                }
                append_hits_to_file(hits_file_path, batch);
            }

            // M7: clean shutdown if SIGINT received (after current (C,z) is fully saved)
            if (g_shutdown_requested) {
                fprintf(stderr, "[shutdown] SIGINT received — exiting cleanly after (C=%u, z=%u). "
                                "Resume with --resume\n", C, z);
                fflush(stderr);
                goto shutdown_clean;
            }

            // Progress print to stderr (every ~30s wall time)
            auto now = std::chrono::high_resolution_clock::now();
            double dt = std::chrono::duration<double>(now - t_progress).count();
            if (dt >= PROGRESS_INTERVAL_S) {
                double total = std::chrono::duration<double>(now - t_start).count();
                double pct = 100.0 * (double)(C - C_loop_min) / (double)(C_loop_max - C_loop_min + 1);
                fprintf(stderr,
                    "[progress] C=%u/%u (%.1f%%) z=%u  candidates=%lu confirmed=%lu coprime=%lu  elapsed=%.1fs\n",
                    C, C_loop_max, pct, z,
                    total_candidates, total_confirmed, total_coprime, total);
                fflush(stderr);
                t_progress = now;
            }
        }
    }

shutdown_clean:
    bool was_interrupted = (g_shutdown_requested != 0);
    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_s = std::chrono::duration<double>(t_end - t_start).count();

    // ------------------------------------------------------------------------
    // Dedup all_hits by tuple, then optionally apply V1-compat filter
    // ------------------------------------------------------------------------
    std::sort(all_hits.begin(), all_hits.end());
    auto last = std::unique(all_hits.begin(), all_hits.end());
    all_hits.erase(last, all_hits.end());

    // V1-compat filter: keep only (A <= B) AND first (C, z) per sum value.
    // First (C, z) means smallest C then smallest z for the same A^x + B^y.
    // We compute the sum with GMP and group.
    if (!raw_mode) {
        // Build cz_map: for each C in [1, bound], for each z in [expmin, expmax],
        // record (C, z) for sum = C^z (only if not already present).
        // Then for each hit, only keep if (C, z) == cz_map[A^x + B^y] AND A <= B.
        std::vector<std::tuple<uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t>> filtered;
        mpz_t s_mpz, c_pow;
        mpz_inits(s_mpz, c_pow, NULL);

        // Build cz_map keyed by mpz (use string repr since we lack a fast big-int hash).
        // For efficiency: only build for sums that actually appear in hits.
        // Step 1: collect unique sums from confirmed hits.
        std::vector<std::pair<std::string, std::tuple<uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t>>>
            sum_to_hit;
        for (const auto& h : all_hits) {
            uint32_t A, x, B, y, C, z, g;
            std::tie(A, x, B, y, C, z, g) = h;
            if (A > B) continue;
            mpz_ui_pow_ui(s_mpz, A, x);
            mpz_ui_pow_ui(c_pow, B, y);
            mpz_add(s_mpz, s_mpz, c_pow);
            char* s_str = mpz_get_str(NULL, 10, s_mpz);
            sum_to_hit.emplace_back(std::string(s_str), h);
            free(s_str);
        }

        // Step 2: for each unique sum, find the first (C, z) per V1 rule —
        // iterate (C asc, z asc), test if C^z == sum.
        std::map<std::string, std::pair<uint32_t,uint32_t>> first_cz;
        for (const auto& kv : sum_to_hit) {
            const std::string& s = kv.first;
            if (first_cz.count(s)) continue;
            // Find first (C, z) with C^z == sum.
            mpz_set_str(s_mpz, s.c_str(), 10);
            for (uint32_t C = 1; C <= bound; C++) {
                mpz_ui_pow_ui(c_pow, C, expmin);
                for (uint32_t z = expmin; z <= expmax; z++) {
                    int cmp = mpz_cmp(c_pow, s_mpz);
                    if (cmp == 0) {
                        first_cz[s] = {C, z};
                        goto found;
                    }
                    if (cmp > 0) break;  // c_pow > sum, larger z only larger
                    mpz_mul_ui(c_pow, c_pow, C);
                }
            }
            found:;
        }
        mpz_clears(s_mpz, c_pow, NULL);

        // Step 3: filter hits: keep if A<=B and (C,z) == first_cz[sum].
        for (const auto& kv : sum_to_hit) {
            const std::string& s = kv.first;
            const auto& h = kv.second;
            uint32_t A, x, B, y, C, z, g;
            std::tie(A, x, B, y, C, z, g) = h;
            auto it = first_cz.find(s);
            if (it == first_cz.end()) continue;
            if (it->second.first != C || it->second.second != z) continue;
            filtered.push_back(h);
        }

        all_hits = filtered;
    }

    printf("\n=== Confirmed hits (sorted, dedup) ===\n");
    for (const auto& h : all_hits) {
        uint32_t A, x, B, y, C, z, g;
        std::tie(A, x, B, y, C, z, g) = h;
        printf("  %u^%u + %u^%u = %u^%u  gcd=%u%s\n",
               A, x, B, y, C, z, g,
               (g == 1) ? "  *** COUNTEREXAMPLE ***" : "");
    }

    printf("\n=== Summary ===\n");
    printf("  bound = %llu, C in [%llu, %llu], exp in [%u, %u], mode = %s, verify = %s\n",
           (unsigned long long)bound,
           (unsigned long long)c_min, (unsigned long long)c_max,
           expmin, expmax,
           raw_mode ? "RAW" : "V1-compat", verify_label);
    printf("  candidates from kernel: %lu\n", total_candidates);
    printf("  confirmed (GMP):        %lu\n", total_confirmed);
    printf("  unique (after filter):  %zu\n", all_hits.size());
    printf("  false positives:        %lu\n", total_fps);
    printf("  coprime hits (Beal!):   %lu\n", total_coprime);
    printf("  (C,z,x) skipped:        %lu\n", total_skipped_xy);
    if (!cfg.exhaustive) {
        printf("  M6 extreme-A skipped:   %lu  ((C,z,x) with A_max > %llu)\n",
               total_skipped_extreme_a, (unsigned long long)cfg.max_a_b_extreme);
        printf("  M6 extreme-B skipped:   %lu  (y-slots with B_max > %llu)\n",
               total_skipped_extreme_b, (unsigned long long)cfg.max_a_b_extreme);
    }
    printf("  wall time: %.3f s\n", wall_s);

    // M3.9 breakdown: where did the time go?
    double bucket_total = (t_bucket_setup_ms + t_bucket_gpu_ms + t_bucket_post_ms) / 1000.0;
    printf("  --- M3.9 timing breakdown ---\n");
    printf("    host setup (iroot, hash size, B_max): %7.2f s  (%5.1f%%)\n",
           t_bucket_setup_ms / 1000.0,
           100.0 * t_bucket_setup_ms / (bucket_total * 1000.0 + 1e-9));
    printf("    gpu work   (memsets, kernels, syncs): %7.2f s  (%5.1f%%)\n",
           t_bucket_gpu_ms / 1000.0,
           100.0 * t_bucket_gpu_ms / (bucket_total * 1000.0 + 1e-9));
    printf("    host post  (gcd, verify_gmp, push):   %7.2f s  (%5.1f%%)\n",
           t_bucket_post_ms / 1000.0,
           100.0 * t_bucket_post_ms / (bucket_total * 1000.0 + 1e-9));
    printf("    sum: %.2f s  (vs wall %.2f s — diff = (C,z) overhead + skipped iters)\n",
           bucket_total, wall_s);

    // M5 fine-grained breakdown: per-kernel time + histograms
    printf("  --- M5 per-kernel breakdown ---\n");
    printf("    build_hash:  %7.2f s  total / %lu launches  (avg %.3f ms)\n",
           t_build_total_ms / 1000.0, (unsigned long)n_build_launches,
           n_build_launches > 0 ? t_build_total_ms / (double)n_build_launches : 0.0);
    printf("    sweep_mega:  %7.2f s  total / %lu launches  (avg %.3f ms)\n",
           t_sweep_total_ms / 1000.0, (unsigned long)n_sweep_launches,
           n_sweep_launches > 0 ? t_sweep_total_ms / (double)n_sweep_launches : 0.0);
    double kernel_total_s = (t_build_total_ms + t_sweep_total_ms) / 1000.0;
    printf("    kernel_sum:  %7.2f s  (vs gpu_work %.2f s — diff = memsets+memcpys+sync wait)\n",
           kernel_total_s, t_bucket_gpu_ms / 1000.0);
    printf("\n  build_hash by A_max (where time goes):\n");
    const char* bin_labels[8] = {"<10", "<100", "<1K", "<10K", "<100K", "<1M", "<10M", ">=10M"};
    for (int i = 0; i < 8; i++) {
        if (build_bins[i].n == 0) continue;
        printf("    A_max %-7s : %6.2f s  (%5lu launches, avg %.3f ms)\n",
               bin_labels[i], build_bins[i].sum_ms / 1000.0,
               (unsigned long)build_bins[i].n,
               build_bins[i].sum_ms / (double)build_bins[i].n);
    }
    printf("\n  sweep_mega by B_max_global:\n");
    for (int i = 0; i < 8; i++) {
        if (sweep_bins[i].n == 0) continue;
        printf("    B_max %-7s : %6.2f s  (%5lu launches, avg %.3f ms)\n",
               bin_labels[i], sweep_bins[i].sum_ms / 1000.0,
               (unsigned long)sweep_bins[i].n,
               sweep_bins[i].sum_ms / (double)sweep_bins[i].n);
    }

    cudaEventDestroy(ev_build_start);
    cudaEventDestroy(ev_build_end);
    cudaEventDestroy(ev_sweep_start);
    cudaEventDestroy(ev_sweep_end);

    // Append summary line to ledger CSV
    if (cfg.ledger_path) {
        append_ledger(cfg.ledger_path,
                      bound, expmin, expmax, c_min, c_max,
                      raw_mode ? "raw" : "v1compat", verify_label,
                      wall_s,
                      total_candidates, total_confirmed,
                      (uint64_t)all_hits.size(), total_fps, total_coprime,
                      cfg.result_file, cfg.notes);
        printf("  ledger:                 %s (appended)\n", cfg.ledger_path);
    }

    // Run completed — only cleanup if NOT interrupted (so user can --resume)
    if (was_interrupted) {
        printf("\n[interrupted] Checkpoint and hits file PRESERVED for resume:\n");
        if (cfg.checkpoint_path)
            printf("    checkpoint: %s\n", cfg.checkpoint_path);
        if (!hits_file_path.empty())
            printf("    hits file:  %s (%zu hits saved)\n",
                   hits_file_path.c_str(), all_hits.size());
        printf("  Resume command: add --resume to original command\n");
    } else {
        if (cfg.checkpoint_path) {
            delete_checkpoint(cfg.checkpoint_path);
        }
        if (!hits_file_path.empty()) {
            remove(hits_file_path.c_str());
        }
    }

    cudaFree(d_H);
    cudaFree(d_out);
    cudaFree(d_out_count);
    cudaFree(d_B_max_arr);
    return 0;
}
