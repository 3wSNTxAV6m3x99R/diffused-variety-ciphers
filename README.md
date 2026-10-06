# Diffused Non-Archimedean Variety Cryptosystems Artifacts

This repository provides the official source code package and cryptanalytic simulation testbeds for the **P-SKEA** and **P-VKEA** stream cipher suite.

## Repository Contents
* `pvkea_simd.c`: Optimized C11 implementation using 512-bit AVX-512 SIMD vector pipelines and Lemma 5.3 branchless division-free Pseudo-Mersenne modulo 5 reduction logic.
* `attack_benchmark.py`: SageMath 10.4 cryptanalytic verification script demonstrating the linear scaling of the degree of regularity (\(d_{reg}\)) and the structural memory exhaustion under F₄ Gröbner basis attacks.

## Execution Requirements
* For C11 Vectorized Primitives: GCC >= 14.0 or Clang >= 18.0 with target support for `-mavx512f` / `-mavx512dq` instruction extensions.
* For Cryptanalytic Benchmarks: SageMath 10.4 operating with the multi-threaded `m4ri` matrix library backend.

## Compilation and Running
To compile and execute the constant-time branchless hardware pipeline simulation:
```bash
gcc -O3 -std=c11 -mavx512f -mavx512dq pvkea_simd.c -o pvkea_simd
./pvkea_simd
```
To run the automated F4 Gröbner basis state-recovery benchmarks:
```bash
sage attack_benchmark.py
```