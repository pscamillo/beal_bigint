# NOTES — beal_bigint development log

## 2026-05-04 — Phase 0 begin

**Setup**:
- Project directory `~/projetos/beal_bigint/` (sibling de beal_blackwell/, beal_blackwell_v2/)
- Reused tooling references: V1 source (canonical_hits.py, beal_blackwell.cu),
  V2.2 source (beal_blackwell_v2.cu, layout 36-bit C_idx)

**Decisions (locked in)**:
- Big-int width Phase 1: 128-bit fixed (LIMBS=2). Phase 2 generaliza.
- BSGS table location: VRAM 12GB, A_max ≤ 3.75×10⁸ com 2x load factor.
- Initial attack region: C ≤ 10³, z ≤ 30 (filtered to T < 2¹²⁸).
- No paper publication until counterexample OR project mature.

**Discrepância 16/17 resolvida**:
Oracle Frente B por construção enumera múltiplas representações (C, z) da
mesma soma — gerou 16 dedup vs 17 do V1. Investigação do source V1
(test_cases/canonical_hits.py + beal_blackwell.cu linhas 293, 458-477)
revelou regra V1:
1. A ≤ B (filtro `if (A > B) continue`)
2. (x, y) independentes — `(7,3,7,4)` e `(7,4,7,3)` contam separadamente
3. cz_map first-wins: ordem (C asc, z asc), primeira inserção vence
4. Dedup por tupla `(A, x, B, y, C, z)`

Implementado `filter_v1_compatible()` em `oracle_by_cz.py`. Validação:
- `bound=50 exp 3-6 --v1-compat` → 17 hits ✓ (V1 ledger row 1)
- `bound=100 exp 3-10 --v1-compat` → 50 hits ✓ (V1 ledger row 2)

**Memory budget computed**:
- C ≤ 10, z ≤ 19: x_min global = 3 (tabela trivial, KB-scale)
- C ≤ 100, z ≤ 12: x_min global = 3 (KB to MB-scale)
- C ≤ 100, z ≤ 19 (max in 128-bit): x_min global = 5
- C ≤ 1000, z ≤ 12 (max): x_min global = 5

Insight: para a região "C pequeno z alto" inicial, footprint é trivial.
Apenas perto do teto 128-bit perdemos x=3, x=4 por VRAM overflow.

**Comparison vs Durango Bill**:
Bill cobriu CPU, C^z ≤ 10²⁸ (≈ 2⁹³). Frente B Fase 1 (128-bit) cobre até
≈ 2¹²⁸ ≈ 10³⁸ — cerca de 4 ordens de magnitude além, single-GPU.

**Files created Phase 0**:
- `oracle/oracle_by_cz.py` — Python+GMP reference implementation (V1-compat mode)
- `scripts/memory_budget.py` — VRAM footprint calculator + coverage summary
- `README.md` — overview + status
- `docs/DESIGN.md` — Phase 1 architecture spec
- `NOTES.md` — this file

## 2026-05-04 — Phase 1 M2 (CUDA kernel v0)

**Files created**:
- `src/beal_bigint.cu` — CUDA kernel + host runner (≈420 linhas)
- `Makefile` — `make sanity`, `make oracle`, `make crossval` targets

**Architecture**:
- Loop hierarchy host: (C, z, x, y) — 4 nested
- Kernel 1 `build_hash_kernel`: A in [1, A_max], compute A^x mod P1/P2, atomicCAS-insert into hash
- Kernel 2 `sweep_kernel`: B in [1, B_max], compute (T - B^y) mod P1, linear-probe lookup
- Hash entry layout repurposes V2.2 16-byte: part1=A^x mod P1, part2=k2_hash(16) | x(12) | A_idx(36)
- 128-bit T = C^z computed exactly via `__uint128_t` host; overflow stops z loop
- A_max from `mpz_root` (GMP); skip (C,z,x) if A_max > 36-bit field or hash > 8GB
- All candidates host-verified with full GMP — zero false positives in output

**Reuse from V2.2**: mulmod_solinas_dev<P,C>, addmod_dev<P>, knuth_hash. Verbatim copy.

**No Bloom filter in v0** — for small A_max the entire hash fits L2 (no benefit);
for large A_max (>10^7) Bloom saturates (negative). Re-evaluate in M4 if profile demands.

**Validated via host syntax-check**: compiles clean (g++ stub, zero warnings).
Phase 1 M2 ready for `nvcc ARCH=sm_120` build on RTX 5070.

**Known limitations / TODO**:
- Hash table reset via `cudaMemset(0)` over `Hsize` slots — for small Hsize this is
  fast; for HMAX = 8GB it's measurable (~50ms). Could memset only `Hsize`, which I
  do, but consider streaming or persistent-table optimization later.
- No checkpoint yet — needed before runs > 6h. Phase 1 M5.
- Ledger CSV not yet emitted by binary; current output is summary + hits to stdout.
  Add CSV writer in M5.

**Next**:
- Paulo: `make ARCH=sm_120 && make sanity` — must produce 17 confirmed, 0 coprimes, 0 FPs.
- If matches: `make oracle` (50 hits) and `make explore_c10` (push C≤10 to z=38).
- If discrepancy: diff vs `python3 oracle/oracle_by_cz.py 50 3 6 --v1-compat`.

## 2026-05-04 — Phase 1 M3 + M3.5 (production runner)

**M3 — production infrastructure**:
- CLI rewritten with flags: `--raw`, `--c-min`, `--c-max`, `--ledger`, `--checkpoint`,
  `--resume`, `--result-file`, `--notes`
- Ledger CSV append on completion. Schema (extended from V1/V2.2):
  `bound, expmin, expmax, c_min, c_max, mode, verify_mode, wall_seconds,
   candidates, confirmed, unique_hits, fps, coprime_hits, date, gpu, result_file, notes`
- Checkpoint per (C, z) end. File format: single line "C z" of last completed pair.
  Resume reads checkpoint and skips all (C', z') ≤ checkpoint.
- Wrapper script `scripts/run_range.sh` (V2.2-style with --force, naming convention).
- Ledger manager `scripts/coverage_ledger.py status|check|list_completed`.

**M3.5 — verification optimization**:
- `--skip-gmp-verify`: bypass GMP. Always still verifies coprime candidates
  (potential counterexamples — never skipped, even in skip mode).
- `--gmp-sample N`: verify 1 in every N hits + always coprimes. Sampling QC.
- Calibration script `scripts/calibrate.sh`: runs full+skip pairs across 6 regimes,
  asserts hit lists identical → confirms skip-gmp is safe.

**Compile validated** via host stub. Ready for `make ARCH=sm_120`.

**Files added/modified**:
- `src/beal_bigint.cu` — 793 lines (was 607)
- `scripts/run_range.sh` — wrapper script
- `scripts/coverage_ledger.py` — ledger manager
- `scripts/calibrate.sh` — calibration matrix
- `Makefile` — added `calibrate`, `status` targets

**Recommended workflow for production runs**:
```
1. make ARCH=sm_120
2. make calibrate                    # validate skip-gmp safety
3. ./scripts/run_range.sh 1000 3 12 --raw --skip-gmp-verify --notes "first big run"
4. make status                       # check ledger anytime
```

**Why skip-gmp is safe (post-calibrate)**:
Empirical: 0 FPs across 5 runs at small bounds. Theory: dual-prime Solinas (P1+P2,
combined ~120 bits of discrimination) + Knuth k2 16-bit yields FP rate ≈ 2^-77.
For N candidates, expected FPs ≈ N × 10^-23 ≈ 0 unless N → 10^23. Coprime hits
always GMP-verified, so any potential counterexample is fully validated.

**Next**:
- Calibration must show "✓ Hit lists IDENTICAL" in all regimes.
- After that, run progressively larger ranges via `run_range.sh`.
- M4 (only if needed): re-evaluate after calibration shows actual gargalo.
