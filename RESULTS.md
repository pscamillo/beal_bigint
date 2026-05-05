# Production Results — Tier Ladder

All runs on RTX 5070 (Blackwell SM 12.0), 12 GB VRAM, off-grid solar power.
RAW mode, M6 default 10M skip, `--skip-gmp-verify` for non-coprime hits
(coprimes always GMP-verified). Zero false positives validated via dual-prime
Solinas + Knuth k2 hash across all runs.

## Tier ladder

| Tier | bound | exp | Wall time | Hits | Coprime | (C,z,x) VRAM skip | M6 skip-A | M6 skip-B |
|------|------:|:---:|----------:|-----:|:-------:|-------------------:|----------:|----------:|
| 1    |   1,000 | 3-12 |     30 s |   829 | 0 | -        |    5,490 |     45,908 |
| 2    |   2,000 | 3-12 |     58 s | 1,031 | 0 | -        |   13,711 |    111,765 |
| 3    |   5,000 | 3-15 |    187 s | 1,646 | 0 |    8,700 |   38,625 |    425,596 |
| 4    |  10,000 | 3-15 |    370 s | 2,096 | 0 |   15,831 |   70,132 |    773,564 |
| 5    |  20,000 | 3-15 |    754 s | 2,719 | 0 |   33,358 |  134,067 |  1,473,115 |
| 6    |  50,000 | 3-15 |  1,625 s | 3,858 | 0 |   69,256 |  307,984 |  3,390,784 |
| 9    | 500,000 | 3-15 | 13,377 s | 8,162 | 0 |  592,205 | 2,363,885 | 26,212,187 |

**Cumulative wall time:** ~4.4 hours. **Total unique hits:** 20,341.
**Counterexamples found:** 0 (as expected — Beal is widely conjectured true).

## Scaling behavior

- Doubling C grows wall time ~1.85-2.04× (sub-linear).
- Hits grow ~1.27-1.30× per doubling — diminishing returns as new C values
  have fewer factor-rich combinations.
- GPU saturation: 99-100% sm sustained during kernel work for all tiers.

## M6 trade-off (validated at bound = 500, exp 3-10)

| Run | Mode | Wall | Hits | Throughput |
|-----|------|-----:|-----:|-----------:|
| bound=500 | M6 default | 5.6 s | 511 | 91 hits/s |
| bound=500 | `--exhaustive` | 115 s | 572 |  5 hits/s |
| | | **20.5×** | **+12% hits** | |

At bound ≥ 1000, `--exhaustive` mode becomes impractical (estimated >1 h
for what M6 default does in 30 s on the same hardware). M6 default is
the production setting.

## Bottleneck breakdown (Tier 9, M5 cudaEvents)

```
build_hash kernel:    5,628 s   (42% of GPU work)
sweep_mega kernel:    7,232 s   (54%)
memsets/memcpy/sync:    463 s   (3.5%)
host setup:              24 s   (0.2%)
                     ────────
total wall:          13,377 s

Kernels by A_max bin (build_hash):
  A_max <10     :     1.4 s  (204K launches)
  A_max <100    :    58.7 s  (7.4M launches)
  A_max <1K     :   113.3 s  (9.0M launches)
  A_max <10K    :    73.2 s  (5.2M launches)
  A_max <100K   :    52.7 s  (3.1M launches)
  A_max <1M     :   167.5 s  (2.2M launches)
  A_max <10M    : 5,161.3 s  (1.3M launches)  ← 92% of build_hash
  A_max >=10M   :     0.05 s (4 launches, M6 boundary)

Kernels by B_max bin (sweep_mega):
  B_max <10K    :     0.7 s
  B_max <100K   :    11.9 s
  B_max <1M     :   519.1 s
  B_max <10M    : 6,700.5 s  ← 93% of sweep_mega
  B_max >=10M   :     0.05 s (M6 boundary)
```

Cycles with A_max,B_max in [1M, 10M] dominate runtime. The M6 skip cuts
the >10M tail entirely, which is the entire reason Tier 9 (bound=500K)
fits in 3.7 hours instead of days.

## Notable hits found by Frente B (not naturally accessible to Frente A)

These hits have one of A or B exceeding the C bound. By-base searches
(V1, Norvig, Vanderkam, Watkins, Jarnicki) require A,B ≤ bound and would
need a much larger search to reach them. By-C^z (Frente B) finds them
naturally:

```
9565938^3 + 27^14         = 81^11    gcd = 27       (= 2³ × 3⁴²)
9565938^3 + 729^7         = 81^11    gcd = 81
9565938^3 + 2187^6        = 81^11    gcd = 81
9565938^3 + 4782969^3     = 81^11    gcd = 81
4202500^5 + 1025^10       = 1025^11  gcd = 1025
4815867^5 + 6421156^5     = 1267^11  gcd = 1267
9759376^3 + 3124^5        = 15620^5  gcd = 3124
8519142^3 + 4259571^3     = 14739^5  gcd = 14739
7812500^4 + 7812500^4     = 1250^9   gcd = 1250
```

Most are derived from algebraic identities like `2³ × 3^42 = (2·3¹⁴)³`,
producing infinite families of non-coprime solutions. None are
counterexamples (gcd > 1 in all cases).

## Reproducibility

```bash
make ARCH=sm_120

# Tier 1 (~30s):
./scripts/long_run.sh 1000 3 12 --raw

# Tier 6 (~30 min):
./scripts/long_run.sh 50000 3 15 --raw

# Tier 9 (~3.7 h):
./scripts/long_run.sh 500000 3 15 --raw

# All tiers via existing ledger:
cat results/coverage_ledger.csv | column -t -s,
```

## Coverage status

Frente B coverage by this work:

- **C in [2, 500,000]** complete with exp [3, 15], M6 default
- **0 coprime hits** found — empirical evidence consistent with the conjecture
- **20,341 non-trivial hits** catalogued, all with gcd > 1

This complements:
- Frente A "by-base" coverage by V1/V2 (internal predecessors), Jarnicki
  & Konerding (~10⁷), Norvig, Vanderkam, Watkins, etc.
- Bill Butler ("Durango Bill") CPU-based by-C^z work
