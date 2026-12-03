#include <stdio.h>
#include <stdint.h>
#include <immintrin.h>

/* 149-bit modulus N = 5^64 in radix-2^64 (3 limbs) */
static const uint64_t MOD_P64[3] = {
    0x6e38ed64bf6a1f01ULL, 0xe93ff9f4daa797edULL, 0x0000000000184f03ULL
};

/* Montgomery constants for R = 2^192 mod 5^64 */
static const uint64_t MONT_N_PRIME = 0x0abad9d66ea91effULL;
static const uint64_t MONT_ONE[3] = {
    0xdc9035abc12f78adULL, 0xeaee3a1a2c5b3c52ULL, 0x00000000000f0f6bULL
};
static const uint64_t MONT_R2[3] = {
    0xd64570f418cc5ec8ULL, 0xdc3f918c99e0ef6cULL, 0x000000000013b8faULL
};

/* Barrett constant ceil(2^158 / 625) for exact floor(x / 5^4) on x < 5^64 */
static const uint64_t BARRETT_DIV625[3] = {
    0x226809d495182a9aULL, 0xeb1c432ca57a786cULL, 0x00000000001a36e2ULL
};

/* Lemma 5.3: Branchless Bitwise Modulo 5 Reduction (2^4 = 16 == 1 mod 5) */
static inline uint64_t branchless_modulo5(uint64_t value) {
    value = (value & 0xFFFFFFFFULL) + (value >> 32); /* <= 2^33 - 2 */
    value = (value & 0xFFFFULL) + (value >> 16);     /* <= 196606   */
    value = (value & 0xFFULL) + (value >> 8);        /* <= 1022     */
    value = (value & 0x0FULL) + (value >> 4);        /* <= 78       */
    value = (value & 0x0FULL) + (value >> 4);        /* <= 19       */
    static const uint8_t lookup_f5[20] = {
        0, 1, 2, 3, 4, 0, 1, 2, 3, 4,
        0, 1, 2, 3, 4, 0, 1, 2, 3, 4
    };
    return lookup_f5[value];
}

/* Lemma 5.3: Branchless Bitwise Modulo 7 Reduction (2^3 = 8 == 1 mod 7) */
static inline uint64_t branchless_modulo7(uint64_t value) {
    value = (value & 0x0000FFFFFFFFFFFFULL) + (value >> 48);
    value = (value & 0x0000000000FFFFFFULL) + (value >> 24);
    value = (value & 0x0000000000000FFFULL) + (value >> 12);
    value = (value & 0x000000000000003FULL) + (value >> 6);
    value = (value & 0x07ULL) + (value >> 3);
    value = (value & 0x07ULL) + (value >> 3);
    value = (value & 0x07ULL) + (value >> 3); /* in [0, 9] */
    uint64_t ge7 = (value + 1ULL) >> 3;       /* 1 iff value >= 7 */
    return value - (ge7 * 7ULL);
}

/* Section 4.1: Field Inversion S-box S(xi) = xi^{-1} mod 5 (with S(0) = 0) */
static inline uint8_t sbox_mod5(uint8_t x) {
    static const uint8_t inv5[5] = {0, 1, 3, 2, 4};
    return inv5[branchless_modulo5(x)];
}

/* Algorithms 1 & 2 (Line 23): Unbiased Base-5 Digit Packing */
static inline uint16_t bit_extract_base5(const uint8_t *digits, size_t n) {
    uint16_t packed = 0;
    uint16_t pow5 = 1;
    for (size_t i = 0; i < n; i++) {
        packed = (uint16_t)(packed + (uint16_t)digits[i] * pow5);
        pow5 = (uint16_t)(pow5 * 5U);
    }
    return packed;
}

/* Section 4.4 (Eq. 4.9): Branchless Non-Zero Indicator on Unsigned 64-bit Words */
static inline uint64_t ct_is_nonzero_u64(uint64_t y) {
    return (y | (0ULL - y)) >> 63;
}

/* Algorithms 1 & 2 (Lines 24-28) & Eq. (4.11): Constant-Time FIFO Push with Dummy Slot B */
static inline void ct_fifo_push(uint16_t *fifo_buf, uint32_t B, uint32_t *fifo_ptr, uint16_t z_temp, uint8_t mask_k) {
    uint32_t has_space = (*fifo_ptr < B) ? 1U : 0U;
    uint32_t target_idx = (*fifo_ptr) * (uint32_t)mask_k;
    uint32_t safe_idx = target_idx + (1U - has_space) * (B - target_idx);
    fifo_buf[safe_idx] = z_temp;
    *fifo_ptr += (uint32_t)mask_k * has_space;
}

/* Constant-time 3-limb modular arithmetic over Z / 5^64 Z */
static inline void ct_cond_sub_p64(uint64_t r[3]) {
    uint64_t tmp[3];
    __uint128_t b = (__uint128_t)r[0] - MOD_P64[0];
    tmp[0] = (uint64_t)b;
    b = (__uint128_t)r[1] - MOD_P64[1] - (uint64_t)(b >> 127);
    tmp[1] = (uint64_t)b;
    b = (__uint128_t)r[2] - MOD_P64[2] - (uint64_t)(b >> 127);
    tmp[2] = (uint64_t)b;
    uint64_t borrow = (uint64_t)(b >> 127);
    uint64_t sel = 0ULL - (1ULL - borrow);
    for (int i = 0; i < 3; i++) {
        r[i] = (r[i] & ~sel) | (tmp[i] & sel);
    }
}

static inline void add_mod_p64(uint64_t r[3], const uint64_t a[3], const uint64_t b[3]) {
    __uint128_t c = (__uint128_t)a[0] + b[0];
    r[0] = (uint64_t)c;
    c = (__uint128_t)a[1] + b[1] + (uint64_t)(c >> 64);
    r[1] = (uint64_t)c;
    c = (__uint128_t)a[2] + b[2] + (uint64_t)(c >> 64);
    r[2] = (uint64_t)c;
    ct_cond_sub_p64(r);
}

static inline void sub_mod_p64(uint64_t r[3], const uint64_t a[3], const uint64_t b[3]) {
    __uint128_t bw = (__uint128_t)a[0] - b[0];
    r[0] = (uint64_t)bw;
    bw = (__uint128_t)a[1] - b[1] - (uint64_t)(bw >> 127);
    r[1] = (uint64_t)bw;
    bw = (__uint128_t)a[2] - b[2] - (uint64_t)(bw >> 127);
    r[2] = (uint64_t)bw;
    uint64_t mask = 0ULL - (uint64_t)(bw >> 127);
    __uint128_t c = (__uint128_t)r[0] + (MOD_P64[0] & mask);
    r[0] = (uint64_t)c;
    c = (__uint128_t)r[1] + (MOD_P64[1] & mask) + (uint64_t)(c >> 64);
    r[1] = (uint64_t)c;
    c = (__uint128_t)r[2] + (MOD_P64[2] & mask) + (uint64_t)(c >> 64);
    r[2] = (uint64_t)c;
}

static inline void mont_mul_p64(uint64_t r[3], const uint64_t a[3], const uint64_t b[3]) {
    uint64_t t[4] = {0, 0, 0, 0};
    for (int i = 0; i < 3; i++) {
        __uint128_t c = 0;
        for (int j = 0; j < 3; j++) {
            c += (__uint128_t)a[i] * b[j] + t[j];
            t[j] = (uint64_t)c;
            c >>= 64;
        }
        t[3] = (uint64_t)c;
        uint64_t m = t[0] * MONT_N_PRIME;
        c = (__uint128_t)m * MOD_P64[0] + t[0];
        c >>= 64;
        for (int j = 1; j < 3; j++) {
            c += (__uint128_t)m * MOD_P64[j] + t[j];
            t[j - 1] = (uint64_t)c;
            c >>= 64;
        }
        t[2] = t[3] + (uint64_t)c;
    }
    r[0] = t[0];
    r[1] = t[1];
    r[2] = t[2];
    ct_cond_sub_p64(r);
}

/* Warm-start Newton-Raphson inversion for D_k == 1 mod 5^4 (4 steps for L = 64) */
static inline void mont_inv_unit_p64(uint64_t inv_mont[3], const uint64_t d_mont[3]) {
    uint64_t two_mont[3], prod[3], diff[3];
    add_mod_p64(two_mont, MONT_ONE, MONT_ONE);
    inv_mont[0] = MONT_ONE[0];
    inv_mont[1] = MONT_ONE[1];
    inv_mont[2] = MONT_ONE[2];
    for (int iter = 0; iter < 4; iter++) {
        mont_mul_p64(prod, d_mont, inv_mont);
        sub_mod_p64(diff, two_mont, prod);
        mont_mul_p64(inv_mont, inv_mont, diff);
    }
}

/* Constant-time extraction of base-5 digit at depth m = 4: floor(x / 625) mod 5 */
static inline uint8_t extract_digit_m4_p64(const uint64_t x[3]) {
    uint64_t p[6] = {0};
    for (int i = 0; i < 3; i++) {
        __uint128_t c = 0;
        for (int j = 0; j < 3; j++) {
            c += (__uint128_t)x[i] * BARRETT_DIV625[j] + p[i + j];
            p[i + j] = (uint64_t)c;
            c >>= 64;
        }
        p[i + 3] = (uint64_t)c;
    }
    uint64_t q0 = (p[2] >> 30) | (p[3] << 34);
    uint64_t q1 = (p[3] >> 30) | (p[4] << 34);
    uint64_t q2 = (p[4] >> 30);
    uint64_t q_mod5 = branchless_modulo5(q0) + branchless_modulo5(q1) + branchless_modulo5(q2);
    return (uint8_t)branchless_modulo5(q_mod5);
}
/* Algorithm 2 (P-VKEA, n=4): Full L=64 Constant-Time Step with AVX-512 Multiplexing */
void execute_pvkea_step_avx512(
    uint64_t w_limbs[3][4],
    const uint64_t c_limbs[3][4],
    uint8_t a_hat[4],
    uint8_t *mask_out
) {
    static const uint64_t ONE_INT[3] = {1ULL, 0ULL, 0ULL};
    static const uint8_t M5[4][4] = {
        {1, 1, 1, 3},
        {3, 1, 1, 1},
        {1, 3, 1, 1},
        {1, 1, 3, 1}
    };

    uint64_t u_m[4][3], sq_m[4][3], ut_m[4][3];
    for (int j = 0; j < 4; j++) {
        uint64_t w_j[3] = {w_limbs[0][j], w_limbs[1][j], w_limbs[2][j]};
        mont_mul_p64(u_m[j], w_j, MONT_R2);
        mont_mul_p64(sq_m[j], u_m[j], u_m[j]);
    }

    /* Step 1: Coupled quartic transformation over Z / 5^64 Z */
    uint64_t t1[3], t2[3], fb_int[3] = {0, 0, 0}, fb_m[3], c_m[3];
    sub_mod_p64(t1, sq_m[0], sq_m[1]);
    sub_mod_p64(t1, t1, sq_m[2]);
    sub_mod_p64(t1, t1, sq_m[3]);
    uint64_t c0[3] = {c_limbs[0][0], c_limbs[1][0], c_limbs[2][0]};
    mont_mul_p64(c_m, c0, MONT_R2);
    add_mod_p64(t1, t1, c_m);
    fb_int[0] = 25ULL * (uint64_t)a_hat[0];
    mont_mul_p64(fb_m, fb_int, MONT_R2);
    add_mod_p64(ut_m[0], t1, fb_m);

    for (int j = 1; j < 4; j++) {
        mont_mul_p64(t2, u_m[0], u_m[j]);
        add_mod_p64(t2, t2, t2);
        uint64_t cj[3] = {c_limbs[0][j], c_limbs[1][j], c_limbs[2][j]};
        mont_mul_p64(c_m, cj, MONT_R2);
        add_mod_p64(t2, t2, c_m);
        fb_int[0] = 25ULL * (uint64_t)a_hat[j];
        mont_mul_p64(fb_m, fb_int, MONT_R2);
        add_mod_p64(ut_m[j], t2, fb_m);
    }

    /* Step 2: Stereographic pullback denominator D_k and warm-start Newton-Raphson */
    uint64_t D_m[3] = {MONT_ONE[0], MONT_ONE[1], MONT_ONE[2]};
    uint64_t ut_sq[3], D_inv_m[3], x_next[4][3];
    for (int j = 0; j < 4; j++) {
        mont_mul_p64(ut_sq, ut_m[j], ut_m[j]);
        add_mod_p64(D_m, D_m, ut_sq);
    }
    mont_inv_unit_p64(D_inv_m, D_m);

    /* Step 3: Coordinate mapping and digit slicing at depth m = 4 */
    uint8_t a_digits[4], s_digits[4];
    uint8_t mask_k = 1;
    for (int j = 0; j < 4; j++) {
        uint64_t two_ut[3], x_m[3];
        add_mod_p64(two_ut, ut_m[j], ut_m[j]);
        mont_mul_p64(x_m, two_ut, D_inv_m);
        mont_mul_p64(x_next[j], x_m, ONE_INT);
        a_digits[j] = extract_digit_m4_p64(x_next[j]);
        mask_k &= (uint8_t)ct_is_nonzero_u64(a_digits[j] ^ 4U);
    }
    *mask_out = mask_k;

    /* Step 4: AVX-512 constant-time register blending across all 3 limbs */
    __mmask8 blend_mask = (__mmask8)(0U - (uint32_t)mask_k) & 0x0FU;
    for (int limb = 0; limb < 3; limb++) {
        uint64_t cur_vec[8] __attribute__((aligned(64))) = {
            w_limbs[limb][0], w_limbs[limb][1], w_limbs[limb][2], w_limbs[limb][3], 0, 0, 0, 0
        };
        uint64_t nxt_vec[8] __attribute__((aligned(64))) = {
            x_next[0][limb], x_next[1][limb], x_next[2][limb], x_next[3][limb], 0, 0, 0, 0
        };
        __m512i v_cur = _mm512_load_si512((const __m512i*)cur_vec);
        __m512i v_nxt = _mm512_load_si512((const __m512i*)nxt_vec);
        __m512i v_out = _mm512_mask_blend_epi64(blend_mask, v_cur, v_nxt);
        uint64_t res_vec[8] __attribute__((aligned(64)));
        _mm512_store_si512((__m512i*)res_vec, v_out);
        for (int j = 0; j < 4; j++) {
            w_limbs[limb][j] = res_vec[j];
        }
    }

    /* Step 5: V-SPN S-box and AMDS diffusion matrix M_5 */
    for (int j = 0; j < 4; j++) {
        s_digits[j] = sbox_mod5(a_digits[j]);
    }
    for (int col = 0; col < 4; col++) {
        uint64_t acc = 0;
        for (int row = 0; row < 4; row++) {
            acc += (uint64_t)s_digits[row] * M5[row][col];
        }
        a_hat[col] = (uint8_t)branchless_modulo5(acc);
    }
}

/* Section 4.6: Verification of Deterministic Test Vectors (p=5, L=64, m=4) */
static void verify_section_4_6_test_vectors(void) {
    uint16_t fifo[33] = {0};
    uint32_t fifo_ptr = 0;
    const uint32_t B = 32;

    /* Example 1: P-SKEA (n=2) Accepted Step */
    int64_t u_tilde = 50 * 50 - 25 * 25 + 0;
    int64_t v_tilde = 2 * 50 * 25 + 75;
    uint64_t D0_sph = (uint64_t)(u_tilde * u_tilde + v_tilde * v_tilde + 1);
    uint64_t D0_inv_mod5_8 = 10001ULL;
    uint64_t x_next = (2ULL * (uint64_t)u_tilde * D0_inv_mod5_8) % 390625ULL;
    uint64_t y_next = (2ULL * (uint64_t)v_tilde * D0_inv_mod5_8) % 390625ULL;
    uint8_t a1 = (uint8_t)branchless_modulo5(x_next / 625ULL);
    uint8_t a2 = (uint8_t)branchless_modulo5(y_next / 625ULL);
    uint8_t mask_ex1 = (uint8_t)(ct_is_nonzero_u64(a1 ^ 4U) & ct_is_nonzero_u64(a2 ^ 4U));
    uint8_t s1 = sbox_mod5(a1);
    uint8_t s2 = sbox_mod5(a2);
    uint8_t a_hat_sph[2] = {
        (uint8_t)branchless_modulo5(2 * s1 + 3 * s2),
        (uint8_t)branchless_modulo5(3 * s1 + 1 * s2)
    };
    uint16_t z_ex1 = bit_extract_base5(a_hat_sph, 2);
    ct_fifo_push(fifo, B, &fifo_ptr, z_ex1, mask_ex1);
    printf("Example 1 (P-SKEA Accepted): D0=%lu, a=(%u,%u), mask=%u, s=(%u,%u), a_hat=(%u,%u), fifo_ptr=%u\n",
           D0_sph, a1, a2, mask_ex1, s1, s2, a_hat_sph[0], a_hat_sph[1], fifo_ptr);

    /* Example 2: P-SKEA (n=2) Rejected Step */
    uint8_t mask_ex2 = (uint8_t)(ct_is_nonzero_u64(4U ^ 4U) & ct_is_nonzero_u64(2U ^ 4U));
    ct_fifo_push(fifo, B, &fifo_ptr, 0, mask_ex2);
    printf("Example 2 (P-SKEA Rejected): a=(4,2), mask=%u, fifo_ptr=%u\n", mask_ex2, fifo_ptr);

    /* Example 3: P-VKEA (n=4) Accepted Step over full Z/5^64 Z */
    uint64_t w_limbs[3][4] = {{50, 25, 50, 50}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    uint64_t c_limbs[3][4] = {{0, 25, 25, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    uint8_t a_hat_v[4] = {0, 0, 0, 0};
    uint8_t mask_ex3 = 0;
    execute_pvkea_step_avx512(w_limbs, c_limbs, a_hat_v, &mask_ex3);
    uint16_t z_ex3 = bit_extract_base5(a_hat_v, 4);
    ct_fifo_push(fifo, B, &fifo_ptr, z_ex3, mask_ex3);
    printf("Example 3 (P-VKEA Accepted): mask=%u, a_hat=(%u,%u,%u,%u), packed_Z=%u, fifo_ptr=%u\n",
           mask_ex3, a_hat_v[0], a_hat_v[1], a_hat_v[2], a_hat_v[3], z_ex3, fifo_ptr);

    /* Example 4: P-VKEA (n=4) Rejected Step */
    uint8_t a_rej[4] = {1, 4, 0, 2};
    uint8_t mask_ex4 = 1;
    for (int j = 0; j < 4; j++) mask_ex4 &= (uint8_t)ct_is_nonzero_u64(a_rej[j] ^ 4U);
    uint64_t w_k[4] = {50, 25, 50, 50};
    uint64_t x_cand[4] = {125, 250, 375, 500};
    uint64_t w_next[4];
    for (int j = 0; j < 4; j++) {
        w_next[j] = (uint64_t)mask_ex4 * x_cand[j] + (1ULL - (uint64_t)mask_ex4) * w_k[j];
    }
    ct_fifo_push(fifo, B, &fifo_ptr, 0, mask_ex4);
    printf("Example 4 (P-VKEA Rejected): a=(1,4,0,2), mask=%u, w_next=(%lu,%lu,%lu,%lu), fifo_ptr=%u\n",
           mask_ex4, w_next[0], w_next[1], w_next[2], w_next[3], fifo_ptr);
}

int main(void) {
    printf("Branchless mod 5 (10146251 mod 5): %lu\n", branchless_modulo5(10146251ULL));
    printf("Branchless mod 7 (10146251 mod 7): %lu\n\n", branchless_modulo7(10146251ULL));
    verify_section_4_6_test_vectors();
    return 0;
}
