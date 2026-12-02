# SageMath 10.4 - F4 Gröbner Basis State-Recovery Benchmark
# Implements the base-p digit polynomial system of Proposition 5.2 (Table 1)
import time
import sys
import io
import re

def digit_add_carry_poly(a, b, c_in, p):
    """Exact base-p carry polynomial over GF(p) via Lagrange interpolation."""
    R = a.parent()
    carry = R(0)
    for va in range(p):
        for vb in range(p):
            for vc in range(p):
                q = (va + vb + vc) // p
                if q != 0:
                    term = R(q)
                    for x, vx in ((a, va), (b, vb), (c_in, vc)):
                        for r in range(p):
                            if r != vx:
                                term *= (x - r) * pow(vx - r, -1, p)
                    carry += term
    return carry

def add_digit_vecs(X, Y, p):
    """Component-wise addition of length-L base-p digit vectors over GF(p)."""
    L = len(X)
    R = X[0].parent()
    Z = [R(0)] * L
    carry = R(0)
    for k in range(L):
        Z[k] = X[k] + Y[k] + carry
        if k + 1 < L:
            carry = digit_add_carry_poly(X[k], Y[k], carry, p)
    return Z

def mul_digit_vecs(X, Y, p):
    """Truncated base-p multiplication modulo p^L over GF(p)."""
    L = len(X)
    R = X[0].parent()
    acc = [R(0)] * L
    for i in range(L):
        if X[i] == 0:
            continue
        partial = [R(0)] * L
        carry = R(0)
        for j in range(L - i):
            prod = X[i] * Y[j] + carry
            partial[i + j] = prod
            if i + j + 1 < L:
                q_poly = R(0)
                for vx in range(p):
                    for vy in range(p):
                        q_val = (vx * vy) // p
                        if q_val != 0:
                            lx = R(1)
                            ly = R(1)
                            for r in range(p):
                                if r != vx:
                                    lx *= (X[i] - r) * pow(vx - r, -1, p)
                                if r != vy:
                                    ly *= (Y[j] - r) * pow(vy - r, -1, p)
                            q_poly += q_val * lx * ly
                carry = q_poly
        acc = add_digit_vecs(acc, partial, p)
    return acc

def build_coupled_system(n, L, p=5, T=2):
    """Constructs the Proposition 5.2 polynomial system in 2n(L-2) unknowns."""
    active_layers = L - 2
    num_vars = 2 * n * active_layers
    var_names = (
        [f'alpha_{i}_{lam}' for i in range(1, n + 1) for lam in range(2, L)] +
        [f'beta_{i}_{lam}' for i in range(1, n + 1) for lam in range(2, L)]
    )
    R = PolynomialRing(GF(p), num_vars, var_names, order='degrevlex')
    gens = R.gens()

    # Initialize digit vectors with p^2-valuation padding (indices 0, 1 are zero)
    w = []
    c = []
    for i in range(n):
        w_row = [R(0), R(0)]
        c_row = [R(0), R(0)]
        for k in range(active_layers):
            w_row.append(gens[i * active_layers + k])
            c_row.append(gens[n * active_layers + i * active_layers + k])
        w.append(w_row)
        c.append(c_row)

    if n == 2:
        M = Matrix(GF(p), 2, 2, [2, 3, 3, 1])
    else:
        M = Matrix(GF(p), 4, 4, [
            1, 1, 1, 3,
            3, 1, 1, 1,
            1, 3, 1, 1,
            1, 1, 3, 1
        ])

    m_depth = 3 if L == 4 else 4
    a_hat = [R(0)] * n
    equations = []

    # Field equations alpha^p - alpha = 0, beta^p - beta = 0
    for v in gens:
        equations.append(v**p - v)

    one_vec = [R(1)] + [R(0)] * (L - 1)
    two_vec = [R(2)] + [R(0)] * (L - 1)

    for step in range(T):
        sq = [mul_digit_vecs(w[i], w[i], p) for i in range(n)]
        u_tilde = []
        for i in range(n):
            fb_vec = [R(0), R(0), a_hat[i]] + [R(0)] * (L - 3)
            if i == 0:
                acc = sq[0]
                for j in range(1, n):
                    acc = add_digit_vecs(acc, [-x for x in sq[j]], p)
            else:
                acc = mul_digit_vecs(two_vec, mul_digit_vecs(w[0], w[i], p), p)
            acc = add_digit_vecs(acc, c[i], p)
            acc = add_digit_vecs(acc, fb_vec, p)
            u_tilde.append(acc)

        # Denominator D_k = 1 + sum u_tilde_j^2 (D_k == 1 mod p^4)
        D = list(one_vec)
        for j in range(n):
            D = add_digit_vecs(D, mul_digit_vecs(u_tilde[j], u_tilde[j], p), p)

        # Finite Neumann series inverse D_k^{-1} = 1 - (D_k - 1) + ... mod p^L
        delta_D = [D[k] - one_vec[k] for k in range(L)]
        D_inv = list(one_vec)
        term = list(one_vec)
        for lam in range(1, (L - 1) // 4 + 1):
            term = mul_digit_vecs(term, delta_D, p)
            sign = -1 if (lam % 2 == 1) else 1
            D_inv = add_digit_vecs(D_inv, [sign * x for x in term], p)

        x_next = [mul_digit_vecs(two_vec, mul_digit_vecs(u_tilde[j], D_inv, p), p) for j in range(n)]
        a_digits = [x_next[j][m_depth] for j in range(n)]
        s_digits = [a_digits[j]**(p - 2) for j in range(n)]
        a_hat = [sum(s_digits[r] * M[r, col] for r in range(n)) for col in range(n)]

        # Output keystream observation constraints on diffused digits
        for col in range(n):
            equations.append(a_hat[col] - GF(p)((step + col + 1) % p))
        w = x_next

    return R, equations

def run_variety_attack(n, L, p=5):
    print(f"Target: n={n}, L={L}, p={p} | Active unknowns: {2*n*(L-2)}")
    R, equations = build_coupled_system(n, L, p=p, T=2)
    print(f"Constructed {len(equations)} equations over GF({p}).")

    old_stdout = sys.stdout
    buf = io.StringIO()
    sys.stdout = buf
    set_verbose(1)
    start_time = time.time()
    try:
        I = ideal(equations)
        gb = I.groebner_basis(algorithm='f4')
        elapsed = time.time() - start_time
        set_verbose(0)
        sys.stdout = old_stdout
        trace = buf.getvalue()
        degs = [int(m) for m in re.findall(r'degree\s+(\d+)', trace)]
        d_reg = max(degs) if degs else max((g.degree() for g in gb), default=0)
        print(f"F4 completed in {elapsed:.2f} s | Solving degree d_reg = {d_reg}\n")
    except Exception as exc:
        elapsed = time.time() - start_time
        set_verbose(0)
        sys.stdout = old_stdout
        print(f"F4 terminated after {elapsed:.2f} s ({exc}).\n")

if __name__ == "__main__":
    run_variety_attack(n=2, L=4)
    run_variety_attack(n=2, L=5)
    run_variety_attack(n=2, L=6)
    run_variety_attack(n=4, L=4)
    # run_variety_attack(n=4, L=5)
    # run_variety_attack(n=4, L=6)  # Exceeds 512 GB RAM
