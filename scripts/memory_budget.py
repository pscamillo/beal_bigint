#!/usr/bin/env python3
"""
memory_budget.py — orçamento de memória da tabela BSGS para Frente B Fase 1.

Modelo de tabela hash {A^x mod P1 -> A_idx}:
  - 16 bytes/entrada (compatível V2.2: part1 64b, part2 com k2_hash + A_idx + x)
  - load factor 2x (linear probing, ~50% fill)

Para cada (C, z) com C^z < 2^128 e cada x em [3..expmax]:
  A_max(C, z, x) = floor((C^z - 1)^(1/x))
  table_bytes  = A_max * 16 * load_factor

x_min_effective: menor x tal que tabela A^x cabe em 12GB VRAM com load 2x.
Esse é o x mínimo praticamente atacável para cada (C, z) na Fase 1.
"""

from gmpy2 import mpz, iroot
from math import log2

ENTRY_BYTES = 16
LOAD_FACTOR = 2.0
VRAM_GB = 12

bigint_max = mpz(1) << 128
A_MAX_VRAM_LOAD = (VRAM_GB * 1024**3) // (ENTRY_BYTES * LOAD_FACTOR)


def a_max_for(C, z, x):
    T = mpz(C) ** z
    if T >= bigint_max or T <= 1:
        return 0
    a, _ = iroot(T - 1, x)
    return int(a)


def fmt_bytes(n):
    if n == 0:
        return "—"
    if n < 1024**2:
        return f"{n/1024:.1f}K"
    if n < 1024**3:
        return f"{n/1024**2:.0f}M"
    return f"{n/1024**3:.1f}G"


def x_min_effective(C, z, expmin=3):
    for x in range(expmin, 65):
        if a_max_for(C, z, x) <= A_MAX_VRAM_LOAD:
            return x
    return 65


def report():
    print(f"# Frente B Phase 1 memory budget — entry={ENTRY_BYTES}B, "
          f"load={LOAD_FACTOR}x, VRAM={VRAM_GB}GB, teto=2^128")
    print(f"# A_max VRAM (com load) = {A_MAX_VRAM_LOAD:,}")
    print()
    print(f"{'C':>6} {'z':>3} {'log2T':>6}  "
          f"{'x=3':>6} {'x=4':>6} {'x=5':>6} {'x=6':>6} {'x=7':>6} {'x=8':>6}  "
          f"{'xmin_eff':>8}")
    print("-" * 90)

    spotlights = [2, 3, 5, 7, 10, 50, 100, 500, 1000]
    for C in spotlights:
        prev_xmin = None
        first_z = True
        for z in range(3, 65):
            T = mpz(C) ** z
            if T >= bigint_max:
                break
            cells = []
            for x in [3, 4, 5, 6, 7, 8]:
                am = a_max_for(C, z, x)
                cells.append(fmt_bytes(int(am * ENTRY_BYTES * LOAD_FACTOR)))
            xmin = x_min_effective(C, z)
            if xmin != prev_xmin or first_z:
                print(f"{C:>6} {z:>3} {float(log2(T)):>6.1f}  "
                      f"{cells[0]:>6} {cells[1]:>6} {cells[2]:>6} {cells[3]:>6} "
                      f"{cells[4]:>6} {cells[5]:>6}  {xmin:>8}")
                prev_xmin = xmin
                first_z = False
        # Print last z too if not already
        last_z = z - 1 if mpz(C) ** z >= bigint_max else z
        if last_z > 3:
            T_last = mpz(C) ** last_z
            cells = [fmt_bytes(int(a_max_for(C, last_z, xx) * ENTRY_BYTES * LOAD_FACTOR))
                     for xx in [3, 4, 5, 6, 7, 8]]
            xmin = x_min_effective(C, last_z)
            print(f"{C:>6} {last_z:>3} {float(log2(T_last)):>6.1f}  "
                  f"{cells[0]:>6} {cells[1]:>6} {cells[2]:>6} {cells[3]:>6} "
                  f"{cells[4]:>6} {cells[5]:>6}  {xmin:>8}  (max z)")
        print()


def coverage_summary():
    print("# Cobertura efetiva por região (escolha de C_max, z_max):")
    print()
    print(f"{'C_max':>6} {'z_max':>5}  {'log2(T_worst)':>13}  "
          f"{'x_min_global':>12}  {'região':<35}")
    print("-" * 90)

    regions = [
        (10,    19, "C=2..10, z=3..19"),
        (10,    38, "C=2..10, z=3..38 (max p/ C=2)"),
        (100,   12, "C=11..100, z=3..12"),
        (100,   19, "C=11..100, z=3..19 (max)"),
        (1000,   9, "C=101..1000, z=3..9"),
        (1000,  12, "C=101..1000, z=3..12 (max)"),
    ]
    for Cmax, zmax, label in regions:
        worst_xmin = 0
        worst_T = mpz(0)
        for C in range(2, Cmax + 1):
            for z in range(3, zmax + 1):
                T = mpz(C) ** z
                if T >= bigint_max:
                    break
                xm = x_min_effective(C, z)
                if xm > worst_xmin:
                    worst_xmin = xm
                    worst_T = T
        log2T = float(log2(worst_T)) if worst_T > 0 else 0
        print(f"{Cmax:>6} {zmax:>5}  {log2T:>13.1f}  "
              f"{worst_xmin:>12}  {label:<35}")


if __name__ == "__main__":
    report()
    print()
    coverage_summary()
