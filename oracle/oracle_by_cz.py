#!/usr/bin/env python3
"""
oracle_by_cz.py — Beal Frente B oracle (CPU reference)

Parametrização "by C^z": itera (C, z), pré-computa tabela {A^x : A in [1, A_max]}
para cada x, depois sweep B^y procurando T - B^y na tabela.

Dual-purpose:
  1. Sanity check: deve reproduzir os mesmos hits de V1/V2.2 (parametrização inversa)
  2. Ground truth: oracle estável para validar implementações GPU futuras.

Author: Paulo S. Camillo + Claude
License: Apache 2.0
"""

from __future__ import annotations
import argparse
import time
from math import gcd
from typing import Iterator
import gmpy2
from gmpy2 import mpz


def iter_pairs(bound: int, expmin: int, expmax: int) -> Iterator[tuple]:
    """
    Para cada (C, z) com C^z <= 2^128, executa BSGS para todos (x, y).

    Yields (A, x, B, y, C, z) tuples — uma por solução A^x + B^y = C^z.
    Não filtra triviais (gcd>1) nem dedupa (A,x)<->(B,y); chamador decide.
    """
    bigint_max = mpz(1) << 128  # teto 128-bit (exclusivo)

    for C in range(2, bound + 1):
        Cm = mpz(C)
        for z in range(expmin, expmax + 1):
            T = Cm ** z
            if T >= bigint_max:
                break  # z maior só estoura mais — pula direto

            # ----- Build phase: tabela {A^x -> A} para cada x -----
            # Otimização: shared dict por x; key é A^x (potencialmente grande)
            for x in range(expmin, expmax + 1):
                # A_max tal que A^x <= T - 1 (para deixar B^y >= 1)
                if T <= 1:
                    continue
                A_max_root, exact = gmpy2.iroot(T - 1, x)
                A_max = min(int(A_max_root), bound)
                if A_max < 1:
                    continue

                ax_table = {}
                for A in range(1, A_max + 1):
                    ax_table[mpz(A) ** x] = A

                # ----- Lookup phase: para cada y, sweep B -----
                for y in range(expmin, expmax + 1):
                    B_max_root, _ = gmpy2.iroot(T - 1, y)
                    B_max = min(int(B_max_root), bound)
                    if B_max < 1:
                        continue

                    for B in range(1, B_max + 1):
                        diff = T - mpz(B) ** y
                        if diff <= 0:
                            break
                        A = ax_table.get(diff)
                        if A is not None:
                            yield (A, x, B, y, C, z)


def canonical(hit: tuple) -> tuple:
    """
    Canonicaliza (A,x,B,y,C,z) por ordem A ≤ B (regra V1).
    Se A == B, mantém a ordem original de (x, y) — V1 conta (A,x,A,y) e
    (A,y,A,x) como hits distintos quando x ≠ y.
    """
    A, x, B, y, C, z = hit
    if A > B:
        A, x, B, y = B, y, A, x
    return (A, x, B, y, C, z)


def filter_v1_compatible(hits: list, bound: int, expmin: int, expmax: int) -> list:
    """
    Aplica regra V1 first-wins ao conjunto de hits do oracle by-C^z.

    V1 build phase (linhas 458-477 de beal_blackwell.cu):
        for C in [1..bound]:
            for z in [expmin..expmax]:
                if hash[C^z] vazio: insere (C, z)
        # primeira ordem (C asc, z asc) vence

    Para cada soma S = A^x + B^y, mantemos apenas o hit cujo (C, z) é o
    primeiro (em ordem lex C asc, z asc) tal que C^z = S, com A ≤ B.
    """
    # Build cz_map idêntica a V1
    cz_map = {}
    for C in range(1, bound + 1):
        Cm = mpz(C)
        Cz = Cm ** expmin
        for z in range(expmin, expmax + 1):
            if Cz not in cz_map:
                cz_map[Cz] = (C, z)
            Cz *= Cm

    # Filtra hits: apenas A ≤ B e (C,z) == cz_map[soma]
    seen = set()
    out = []
    for hit in hits:
        A, x, B, y, C, z = hit
        if A > B:
            continue
        soma = mpz(A) ** x + mpz(B) ** y
        canonical_cz = cz_map.get(soma)
        if canonical_cz != (C, z):
            continue
        key = (A, x, B, y, C, z)
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
    return out


def is_counterexample(hit: tuple) -> bool:
    """gcd(A, B, C) == 1  =>  Beal counterexample (pelo enunciado)."""
    A, x, B, y, C, z = hit
    return gcd(gcd(A, B), C) == 1


def main():
    ap = argparse.ArgumentParser(description="Beal Frente B oracle (by C^z)")
    ap.add_argument("bound", type=int, help="max(A,B,C)")
    ap.add_argument("expmin", type=int, help="min(x,y,z)")
    ap.add_argument("expmax", type=int, help="max(x,y,z)")
    ap.add_argument("--all", action="store_true",
                    help="mostra todas as soluções raw (inclui simetrias)")
    ap.add_argument("--v1-compat", action="store_true",
                    help="aplica regra V1 first-wins (A<=B + first cz_map)")
    ap.add_argument("--counterexamples", action="store_true",
                    help="filtra apenas gcd(A,B,C)==1 (potential counterexamples)")
    args = ap.parse_args()

    print(f"# Beal Frente B oracle: bound={args.bound}, "
          f"exp=[{args.expmin}..{args.expmax}], 128-bit teto")
    t0 = time.time()

    # Phase 1: enumerate everything (raw)
    raw_hits = list(iter_pairs(args.bound, args.expmin, args.expmax))

    # Phase 2: optional V1-compatible filter
    if args.v1_compat:
        display_hits = filter_v1_compatible(raw_hits, args.bound,
                                            args.expmin, args.expmax)
        mode = "V1-compatible"
    elif args.all:
        display_hits = raw_hits
        mode = "raw (all symmetries)"
    else:
        # Default: dedup by tuple, keep all (C,z) representations
        seen = set()
        display_hits = []
        for h in raw_hits:
            ch = canonical(h)
            if ch in seen:
                continue
            seen.add(ch)
            display_hits.append(ch)
        mode = "dedup by tuple (A<=B)"

    counterexamples = 0
    for hit in display_hits:
        A, x, B, y, C, z = hit
        ce = is_counterexample(hit)
        if ce:
            counterexamples += 1
        if args.counterexamples and not ce:
            continue
        flag = " ⚠️ COUNTEREXAMPLE" if ce else ""
        print(f"  {A}^{x} + {B}^{y} = {C}^{z}{flag}")

    dt = time.time() - t0
    print(f"# mode={mode} raw={len(raw_hits)} shown={len(display_hits)} "
          f"counterexamples={counterexamples} ({dt:.2f}s)")


if __name__ == "__main__":
    main()
