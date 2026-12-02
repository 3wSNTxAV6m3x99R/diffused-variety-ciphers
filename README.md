# Diffused Non-Archimedean Variety Cryptosystems Artifacts

This repository provides the reference implementation and cryptanalytic testbeds for the **P-SKEA** ($n=2$) and **P-VKEA** ($n=4$) stream ciphers over quadric algebraic varieties $S_p^n \subset \mathbb{Q}_p^{n+1}$.

## Repository Contents
* `pvkea_simd.c`: Constant-time C11 implementation featuring 512-bit AVX-512 SIMD vector pipelines, branchless register blending (`_mm512_mask_blend_epi64`), constant-time overflow-redirected FIFO buffering, Lemma 5.3 division-free bitwise modular reduction for $p \in \{5, 7\}$, and exact verification of all four deterministic test vectors from Section 4.6 ($p = 5$, $m = 4$).
* `attack_benchmark.py`: SageMath 10.4 cryptanalytic script modeling the $2n(L-2)$ active $p$-adic digits over $\mathbb{F}_p$ and benchmarking the solving degree ($d_{\mathrm{reg}}$) under Faugère's $\mathbf{F_4}$ Gröbner basis solver (Table 1).

## Execution Requirements
* **C11 Vectorized Primitives:** GCC $\ge 14.0$ or Clang $\ge 18.0$ with target support for `-mavx512f` and `-mavx512dq`.
* **Cryptanalytic Benchmarks:** SageMath 10.4 operating with the multi-threaded `m4ri` matrix library backend.

## Compilation and Execution
To compile and run the constant-time pipeline and test-vector verification:
```bash
gcc -O3 -std=c11 -mavx512f -mavx512dq pvkea_simd.c -o pvkea_simd
./pvkea_simd
```

To run the $\mathbf{F_4}$ Gröbner basis state-recovery benchmarks:
```bash
sage attack_benchmark.py
```
```
