# DESIGN — Frente B Phase 1 (CUDA, 128-bit)

## Objetivo

Para cada (C, z) com C^z < 2¹²⁸, e para cada (x, y) com expmin ≤ x,y ≤ expmax,
encontrar todas as soluções `A^x + B^y = C^z` com A, B ≥ 1.

O contraexemplo de Beal seria qualquer hit com `gcd(A, B, C) = 1`. Os demais
(triviais) servem para validação contra V1/V2.2.

## Arquitetura BSGS

Para cada (C, z, x):

1. **Build phase** (CPU host ou GPU kernel): construir hash table  
   `{ A^x mod P1 -> (A, k2_hash) }` para A em `[1, A_max(C,z,x)]`,  
   onde `A_max = floor((C^z - 1)^(1/x))`.

2. **Sweep phase** (GPU kernel): para cada B em `[1, B_max(C,z,y)]` e cada y,
   computar `S = (C^z - B^y) mod P1`, fazer lookup na hash. Em hit, verificar
   k2_hash, depois confirmação GMP no host.

A hash table tem footprint:
```
table_bytes = A_max × 16 × LOAD_FACTOR
```
e fica residente em VRAM enquanto o sweep de y roda. Quando (x) muda, a
tabela é reconstruída para o novo A_max e novo expoente.

## Big-int 128-bit

LIMBS = 2 × uint64 = 128 bits.

Por que 128 e não 256 desde o início:
- 128-bit cobre C^z ≤ 2¹²⁸ ≈ 3.4×10³⁸ = ~4 ordens além do Durango Bill (10²⁸).
- Aritmética 128-bit é simples (mul lo/hi com __umul128 / inline PTX), sem
  necessidade do dispatch variable do ecm_blackwell.
- Fase 2 generaliza para 192/256.

Operações big-int necessárias:
- `add128(a, b) -> 128-bit + carry` (overflow check)
- `sub128(a, b) -> 128-bit + borrow` (underflow check, B^y > C^z?)
- `mul128_to_256(a, b) -> 256-bit` (para mulmod com primos > 64-bit, mas...)
- `pow128_modN(base, exp, N) -> 128-bit` (CPU host, GMP, build phase only)
- `iroot128(N, k) -> 128-bit` (host, GMP, A_max calc)

Note que a aritmética **principal** continua sendo Solinas mod P1 (64-bit) e
mod P2 (64-bit), reaproveitando V1/V2.2. O 128-bit é só para:
- Computar `T = C^z` exato (host, comparar com 2¹²⁸ teto)
- Verificação final GMP de candidatos (host)

Dentro do kernel, **nunca** fazemos aritmética 128-bit. Todo trabalho é mod P1
e mod P2 (ambos ≤ 2⁶¹). Isso preserva a velocidade de V2.2.

## Reúso V2.2

Cópia direta:
- Constantes Solinas: `P1 = 2⁶¹ - 31`, `C1 = 31`, `P2 = 2⁵⁹ - 55`, `C2 = 55`
- `mulmod_solinas_dev<P, C>` (PTX inline, sem branches)
- `addmod_dev<P>`, `submod_dev<P>` (mod-add com correção de overflow)
- Knuth multiplicative hash para mixar P2 mod (`KNUTH = 0x9E3779B97F4A7C15`)
- Bloom filter 16MB L2-resident (16M bits = 2M bytes; *ajustar se ficar largo*)
- Hash table layout 16 bytes (part1=k1 full 64b, part2=k2_hash 16b + idx 36b
  + meta 12b — *idx semantics muda em Frente B; veja abaixo*)

## Hash entry layout (Frente B)

V1/V2.2 hash table guarda `{C^z mod P1 -> (C_idx, z)}`. Em Frente B inverte:
guarda `{A^x mod P1 -> (A_idx, x)}`. Layout reusado:

```
part1 (u64): A^x mod P1                      [primary lookup]
part2 (u64):
  bits  0..15  k2_hash  (16 bits, Knuth-mixed from A^x mod P2)
  bits 16..27  x        (12 bits, max 4095)
  bits 28..63  A_idx    (36 bits, max 6.87×10¹⁰)
```

Sentinela = `part1 == 0 && part2 == 0` (impossível porque A^x mod P1 ∈ [1, P1)
para A ≥ 1, x ≥ 1).

## Ledger schema

Compatível com V1/V2.2 mas com colunas extras para a parametrização inversa:

```
C_min,C_max,z_min,z_max,x_min,x_max,y_min,y_max,T_max_log2,
wall_seconds,hits,counterexamples,date,gpu,result_file,notes
```

Ledger fica em `~/projetos/beal_bigint/results/coverage_ledger.csv`.

## Phase 1 milestones

1. **M1 — host-side reference** (Python/GMP)  
   Oracle by-C^z bate com V1: 17 hits @ bound=50 exp 3-6, 50 hits @ bound=100
   exp 3-10. ✓ DONE

2. **M2 — CUDA kernel single (C, z, x, y)**  
   Single launch que aceita T_p1, T_p2 (host-computed), A_max, B_max, x, y, e
   produz candidatos. Validação: bate com oracle Python para casos pequenos.

3. **M3 — runner host-side**  
   Loop em (C, z, x, y) no host, lança kernel M2 por (x). Tabela A^x rebuild
   por (C, z, x). Sweep de y dentro da mesma tabela.

4. **M4 — Solinas + Bloom integration**  
   Pré-filtragem mod P1 + Bloom 16MB. Verificação dual-prime + Knuth k2.

5. **M5 — checkpoint + ledger**  
   Checkpoint a cada (C, z) completo. Run ≤6h por janela. Ledger CSV
   compatível com V1/V2.2.

6. **M6 — sanity vs V1/V2.2**  
   Para cada (C_max, z_max, expmax) combo, contagem de hits Frente B
   filtrada com `--v1-compat` deve bater com contagem V1 quando os ranges
   se sobrepõem.

## Risks / open questions

- **Solinas P1=2⁶¹-31 discriminância em T 128-bit**: T mod P1 perde ~67 bits.
  Isso não afeta correção (Bloom + dual prime + GMP catch FPs), mas afeta
  taxa de FPs. Em V1/V2.2 com T ≤ 10^15 a taxa era ~1 em 10⁹ probes; em 128-bit
  a taxa esperada é ~1 em 10⁹ ainda (Bloom é o gargalo, não P1). Validar M4.
- **Hash collisions** com A_max grande: load factor 2x deve manter probing
  curto. Em V1 tive 16K probes em 800 inserts (clustering); revisar slot fn.
- **kernel launch overhead** com loop CPU em (C, z, x, y): potencialmente
  10⁶ launches no run mais agressivo. Avaliar batch de (x, y) por launch.
