# Diffused Non-Archimedean Variety Cryptosystems Artifacts

Reference implementation and algebraic cryptanalysis scripts for **P-SKEA** ($n=2$) and **P-VKEA** ($n=4$) over $p$-adic quadric hyperspheres $S_p^n \subset \mathbb{Q}_p^{n+1}$.

## Repository Contents

* `pvkea_simd.c`: Constant-time C11 reference implementation over $\mathbb{Z}/5^{64}\mathbb{Z}$ ($L = 64$) featuring 3-limb Montgomery arithmetic, AVX-512 masked state multiplexing (`_mm512_mask_blend_epi64`), overflow-redirected dummy-slot FIFO buffering (`Eq. (4.11)`), division-free bitwise modular reduction for $p \in \{5, 7\}$ (`Lemma 5.3`), unbiased base-$p$ `BitExtract`, and verification of all four deterministic test vectors from Section 4.6 ($p = 5$, $m = 4$).
* `attack_benchmark.py`: SageMath 10.4 script constructing the exact base-$p$ digit-level polynomial system over $\mathbb{F}_p$ in $2n(L-2)$ active unknowns (`Proposition 5.2`) and benchmarking Faugère's $\mathbf{F_4}$ Gröbner basis solver (`Table 1`, $L \in \{5, 6\}$, $m = 4$).

## Execution Requirements

* **C11 Implementation:** GCC $\ge 14.0$ or Clang $\ge 18.0$ with `-mavx512f -mavx512dq`.
* **Algebraic Benchmarks:** SageMath 10.4 with the `m4ri` linear algebra backend.

## Compilation and Execution

```bash
gcc -O3 -std=c11 -mavx512f -mavx512dq pvkea_simd.c -o pvkea_simd
./pvkea_simd
```

```bash
sage attack_benchmark.py
```
