#!/usr/bin/env python3
"""certify_117a.py - Zero-float exact big-integer verifier for C_117a (Reverse Sidorenko constant).

Pure Python 3 stdlib (fractions, hashlib, json, operator, pathlib, sys, time.monotonic_ns) ONLY:
  - 0 violations under ast-zero-float-check.py (zero floats anywhere).
  - 0 raw `assert` statements (safe under `python3 -B -O -I -S -W error`).
  - Runs in < 30s and < 65 MB RSS.

Scope and Trusted Computing Base (TCB):
  This script certifies in pure exact integer arithmetic everything downstream of the
  base DP lower bound E_0 = mant * 2^{total_shift} <= e(D*_{86.5}(2, 1)):
    1. SHA-256 integrity of `dp_simd_v3.c` and `dstar_86_5_rot21.txt`, plus exact point-set
       equality between `dstar_86_5_rot21.txt` and the algebraic formula for D*_{86.5}(2, 1).
    2. Explicit 2D realizer (L_1, L_2) on all 276 elements and exhaustive check over all
       C(276, 2) = 37,950 pairs confirming:
         - P = L_1 cap L_2 matches algebraic order (x < x' and y <= y') identically,
         - phi(x, y) = (y, -x) is a poset isomorphism P -> Pbar (proving e(P) = e(Pbar)),
         - tau(x, y) = (-x, -y) is an anti-isomorphism P -> P^op (proving exact MITM identity),
         - chain lengths are palindromic (G_len[k] == G_len[m - 1 - k]).
    3. Explicit verification of self-conjugacy of both outer posets Q_3 (n = 9) and N (n = 4)
       via verify_2d_poset_axioms, confirming P_final = N^3[Q_3[P]] is self-conjugate.
    4. Independent pure-Python exact recomputation of all 277 level widths W[0..276],
       palindromic symmetry W[k] == W[276 - k], half-ideal count, total order-ideal count,
       max level width, and all 14 logged level checkpoints against `witness_117a.json`.
    5. Independent brute-force bitmask linear-extension cross-checks on small 2D posets
       (N, Q_3, D_2(2, 1), N[C_2], N[A_2], N[V_3]) and verification of the 5-interval
       multinomial formula for e(Q_3[C_r]) against independent order-ideal DP for r = 1..4
       (both full mode and windowed lower-bound modes at r = 4, plus r = 10 windowed check).
    6. Pure-Python exact big-integer lower bound F_{Q_3,LB} <= e(Q_3[C_{276}]) via a
       non-negative subset of the 5-interval decomposition, followed by the substitution
       recurrence E_1 = F_{Q_3,LB} * E_0^9 and three N-substitutions
       E_{k+1} = F_N(|P_k|) * E_k^4 (final size N = 158,976).
    7. Direct exact integer recomputation of the live `main` [Vig2026] bound from the verbatim
       E = 853412983056466540338529304 * 10^280 in `constants/117a.md` (proving
       1.142615 <= psi_Vig < 1.142616), followed by the exact big-integer inequalities:
         1.142616 < 1.1444 <= 1.144403 <= psi(N^3[Q_3[P]]) (and < 1.144404 for this lower estimate).
    8. Seven non-tautological planted-error negative controls (ALL 7 MUST raise CertificationError).

  TCB disclosure: The single base inequality E_0 <= e(D*_{86.5}(2, 1)) is NOT recomputed
  by this Python script (2.62e10 order ideals); it is produced by our zero-float C engine
  `dp_simd_v3.c` (~49 min, 2 threads, ~2.13 GB RAM) and audited across 4 independent gates
  (compiled fresh from source) in `audit_dp_engine.py`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from fractions import Fraction
from operator import mul
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WITNESS_PATH = BASE_DIR / "witness_117a.json"


class CertificationError(Exception):
    """Raised whenever any certification gate fails."""


# ---------------------------------------------------------------------------
# Pure-integer exact combinatorics (binary splitting, zero floats)
# ---------------------------------------------------------------------------

def prod_range(lo: int, hi: int) -> int:
    if lo > hi:
        return 1
    if lo == hi:
        return lo
    if hi - lo == 1:
        return lo * hi
    mid = (lo + hi) // 2
    return prod_range(lo, mid) * prod_range(mid + 1, hi)


def exact_factorial(n: int) -> int:
    if n < 0:
        raise CertificationError("negative factorial")
    return prod_range(1, n)


def exact_comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    if k > n - k:
        k = n - k
    return prod_range(n - k + 1, n) // prod_range(1, k)


def exact_F_N(r: int) -> int:
    """Exact e(N[C_r, C_r, C_r, C_r]) = (C(4r, 2r) + C(2r, r)^2) // 2."""
    c4 = exact_comb(4 * r, 2 * r)
    c2 = exact_comb(2 * r, r)
    num = c4 + c2 * c2
    if num % 2 != 0:
        raise CertificationError("Parity invariant violated in F_N")
    return num // 2


def exact_psi_floor_decimal(
    E: int,
    n: int,
    digits: int,
    lo_hint: int,
    hi_hint: int,
    fact_n: int | None = None,
) -> tuple[int, str]:
    """Find largest integer lo in [lo_hint, hi_hint] such that
    E^2 * (10^(digits*n)) >= (lo^n) * n!, proving psi(P) >= lo / 10^digits.
    Pure exact integer arithmetic only!
    """
    if digits < 1 or n < 1 or lo_hint < 0 or hi_hint <= lo_hint or E <= 0:
        raise CertificationError("Invalid arguments to exact_psi_floor_decimal")
    scale = 10 ** digits
    E2 = E * E
    if fact_n is None:
        fact_n = exact_factorial(n)
    lhs = E2 * (scale ** n)
    lo = lo_hint
    hi = hi_hint
    if (lo ** n) * fact_n > lhs:
        raise CertificationError("lo_hint exceeds certified value")
    if (hi ** n) * fact_n <= lhs:
        raise CertificationError("hi_hint below certified value")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if (mid ** n) * fact_n <= lhs:
            lo = mid
        else:
            hi = mid
    whole = lo // scale
    frac = lo % scale
    return lo, f"{whole}.{frac:0{digits}d}"


# ---------------------------------------------------------------------------
# 2D Poset construction, realizer, self-conjugacy & central anti-isomorphism
# ---------------------------------------------------------------------------

def build_dstar_rot21(r4_max: int) -> list[tuple[int, int]]:
    """Generate {(2a - b, a + 2b) : a=2i-1, b=2j-1, a^2 + b^2 <= r4_max}."""
    lim = 0
    while (2 * lim - 1) * (2 * lim - 1) <= r4_max:
        lim += 1
    pts: list[tuple[int, int]] = []
    for i in range(-lim, lim + 1):
        a = 2 * i - 1
        a2 = a * a
        if a2 > r4_max:
            continue
        for j in range(-lim, lim + 1):
            b = 2 * j - 1
            if a2 + b * b <= r4_max:
                pts.append((2 * a - b, a + 2 * b))
    pts.sort()
    return pts


def build_2d_realizer(pts: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """Construct strict linear orders L1 = lex(x, -y) and L2 = lex(y, x).
    Returns rank arrays (r1, r2) where r1[k], r2[k] in 0..n-1.
    """
    n = len(pts)
    if len(set(pts)) != n:
        raise CertificationError("Duplicate points in poset")
    L1 = sorted(range(n), key=lambda k: (pts[k][0], -pts[k][1]))
    L2 = sorted(range(n), key=lambda k: (pts[k][1], pts[k][0]))
    r1 = [0] * n
    r2 = [0] * n
    for rk, k in enumerate(L1):
        r1[k] = rk
    for rk, k in enumerate(L2):
        r2[k] = rk
    return r1, r2


def verify_2d_poset_axioms(
    pts: list[tuple[int, int]],
    r1: list[int],
    r2: list[int],
    phi_fn,
    tau_fn,
) -> dict[str, int]:
    """Exhaustively verify over all C(n, 2) pairs:
      1. r1 and r2 are valid bijections 0..n-1.
      2. P = L1 cap L2 matches algebraic order (x < x' and y <= y') identically.
      3. phi_fn is a bijection P -> Pbar preserving comparability on every pair.
      4. tau_fn is a bijection P -> P^op reversing comparability on every pair.
    """
    n = len(pts)
    if sorted(r1) != list(range(n)) or sorted(r2) != list(range(n)):
        raise CertificationError("Realizer is not a pair of permutations")

    idx_of = {pt: k for k, pt in enumerate(pts)}
    phi_map = [0] * n
    tau_map = [0] * n
    for k, pt in enumerate(pts):
        q_phi = phi_fn(pt)
        q_tau = tau_fn(pt)
        if q_phi not in idx_of:
            raise CertificationError(f"phi image {q_phi} not in point set (breaks self-conjugacy)")
        if q_tau not in idx_of:
            raise CertificationError(f"tau image {q_tau} not in point set (breaks central symmetry)")
        phi_map[k] = idx_of[q_phi]
        tau_map[k] = idx_of[q_tau]

    if len(set(phi_map)) != n:
        raise CertificationError("phi is not a bijection")
    if len(set(tau_map)) != n:
        raise CertificationError("tau is not a bijection")

    pairs_P = 0
    pairs_Pbar = 0
    for a in range(n):
        xa, ya = pts[a]
        r1a, r2a = r1[a], r2[a]
        pa, ta = phi_map[a], tau_map[a]
        for b in range(a + 1, n):
            xb, yb = pts[b]
            r1b, r2b = r1[b], r2[b]
            lt_P_ab = (r1a < r1b) and (r2a < r2b)
            lt_P_ba = (r1b < r1a) and (r2b < r2a)
            alg_ab = (xa < xb) and (ya <= yb)
            alg_ba = (xb < xa) and (yb <= ya)
            if alg_ab != lt_P_ab or alg_ba != lt_P_ba:
                raise CertificationError(f"Realizer does not match algebraic order on pair ({a}, {b})")

            if lt_P_ab or lt_P_ba:
                pairs_P += 1
            else:
                pairs_Pbar += 1

            pb = phi_map[b]
            phi_lt_ab = (r1[pa] < r1[pb]) and (r2[pa] > r2[pb])
            phi_lt_ba = (r1[pb] < r1[pa]) and (r2[pb] > r2[pa])
            if lt_P_ab != phi_lt_ab or lt_P_ba != phi_lt_ba:
                raise CertificationError(f"phi fails P -> Pbar isomorphism on pair ({a}, {b})")

            tb = tau_map[b]
            tau_lt_ba = (r1[tb] < r1[ta]) and (r2[tb] < r2[ta])
            tau_lt_ab = (r1[ta] < r1[tb]) and (r2[ta] < r2[tb])
            if lt_P_ab != tau_lt_ba or lt_P_ba != tau_lt_ab:
                raise CertificationError(f"tau fails P -> P^op anti-isomorphism on pair ({a}, {b})")

    return {"pairs_P": pairs_P, "pairs_Pbar": pairs_Pbar, "total_pairs": pairs_P + pairs_Pbar}


# ---------------------------------------------------------------------------
# Independent exact order-ideal level-count recomputation
# ---------------------------------------------------------------------------

def exact_ideal_level_counts(pts: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """Exact Markov DP along chains of constant y, returning (chain_lengths, W[0..n])."""
    by_y: dict[int, list[int]] = {}
    for x, y in pts:
        by_y.setdefault(y, []).append(x)
    ys = sorted(by_y.keys())
    chains = [sorted(by_y[y]) for y in ys]
    chain_lens = [len(c) for c in chains]
    n = sum(chain_lens)
    inf_x = max(x for x, _ in pts) + 1 if pts else 1
    dp: dict[tuple[int, int], int] = {(inf_x, 0): 1}
    for c in chains:
        L = len(c)
        nxt: dict[tuple[int, int], int] = {}
        for (mu, s), cnt in dp.items():
            c0 = c[0]
            nmu0 = c0 if c0 < mu else mu
            key0 = (nmu0, s)
            nxt[key0] = nxt.get(key0, 0) + cnt
            for h in range(1, L + 1):
                if c[h - 1] > mu:
                    break
                if h == L:
                    nmu = mu
                else:
                    ch = c[h]
                    nmu = ch if ch < mu else mu
                key = (nmu, s + h)
                nxt[key] = nxt.get(key, 0) + cnt
        dp = nxt
    levels = [0] * (n + 1)
    for (_, s), cnt in dp.items():
        levels[s] += cnt
    return chain_lens, levels


def verify_witness_counts(
    witness: dict,
    chain_lens: list[int],
    levels: list[int],
) -> tuple[int, int, int]:
    """Verify exact chain lengths, level palindrome, half/total ideals, and checkpoints."""
    n0 = len(levels) - 1
    if n0 % 2 != 0:
        raise CertificationError("Expected even base poset size n0")
    if chain_lens != list(reversed(chain_lens)):
        raise CertificationError("Chain lengths are not palindromic (breaks MITM complement rule)")
    for k in range(n0 + 1):
        if levels[k] != levels[n0 - k]:
            raise CertificationError(f"Level width palindrome violated at k={k}")
    smax = n0 // 2
    half_ideals = sum(levels[: smax + 1])
    total_ideals = sum(levels)
    max_level = max(levels)
    if len(chain_lens) != int(witness["num_chains"]):
        raise CertificationError("Chain count mismatch")
    if half_ideals != int(witness["half_ideals"]):
        raise CertificationError(f"Half-ideal count mismatch: {half_ideals} != {witness['half_ideals']}")
    if total_ideals != int(witness["total_ideals"]):
        raise CertificationError(f"Total-ideal count mismatch: {total_ideals} != {witness['total_ideals']}")
    if max_level != int(witness["max_level_width"]):
        raise CertificationError(f"Max level width mismatch: {max_level} != {witness['max_level_width']}")
    checkpoints = witness.get("level_checkpoints")
    if not isinstance(checkpoints, dict) or not checkpoints:
        raise CertificationError("Missing level_checkpoints in witness")
    for ck_s_str, ck_w in checkpoints.items():
        ck_s = int(ck_s_str)
        if not (0 <= ck_s <= n0):
            raise CertificationError(f"Checkpoint index out of range: {ck_s}")
        if levels[ck_s] != int(ck_w):
            raise CertificationError(f"Level checkpoint mismatch at s={ck_s}: {levels[ck_s]} != {ck_w}")
    return half_ideals, total_ideals, max_level


# ---------------------------------------------------------------------------
# Independent brute-force bitmask LE counter & substitution cross-checks
# ---------------------------------------------------------------------------

def brute_count_le(n: int, preds: list[int]) -> int:
    cur = {0: 1}
    full = (1 << n) - 1
    for _ in range(n):
        nxt: dict[int, int] = {}
        for mask, cnt in cur.items():
            rem = full ^ mask
            while rem:
                lsb = rem & -rem
                i = lsb.bit_length() - 1
                rem ^= lsb
                if (preds[i] & mask) == preds[i]:
                    nm = mask | lsb
                    nxt[nm] = nxt.get(nm, 0) + cnt
        cur = nxt
    return cur[full]


def brute_2d_le_from_pts(pts: list[tuple[int, int]]) -> tuple[int, int]:
    n = len(pts)
    r1, r2 = build_2d_realizer(pts)
    pP = [0] * n
    pPb = [0] * n
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            if r1[a] < r1[b] and r2[a] < r2[b]:
                pP[b] |= 1 << a
            if r1[a] < r1[b] and r2[a] > r2[b]:
                pPb[b] |= 1 << a
    return brute_count_le(n, pP), brute_count_le(n, pPb)


def direct_order_ideal_F_Q3(r: int) -> int:
    """Direct exact order-ideal DP for e(Q_3[C_r,...,C_r]) (independent of 5-interval formula)."""
    pts_q3 = [(j + i, j - i) for i in range(-1, 2) for j in range(-1, 2)]
    m = 9
    preds = [0] * m
    for a, (u1, v1) in enumerate(pts_q3):
        for b, (u2, v2) in enumerate(pts_q3):
            if a != b and u1 < u2 and v1 <= v2:
                preds[b] |= 1 << a
    avail_cache: dict[int, tuple[int, ...]] = {}

    def get_avail(fm: int) -> tuple[int, ...]:
        res = avail_cache.get(fm)
        if res is None:
            res = tuple(i for i in range(m) if not (fm & (1 << i)) and (preds[i] & fm) == preds[i])
            avail_cache[fm] = res
        return res

    av0 = get_avail(0)
    dp: dict[tuple[int, tuple[int, ...]], int] = {(0, (0,) * len(av0)): 1}
    for _ in range(m * r):
        nxt: dict[tuple[int, tuple[int, ...]], int] = {}
        for (fm, pv), cnt in dp.items():
            av = avail_cache[fm]
            for pos, idx in enumerate(av):
                c = pv[pos] + 1
                if c < r:
                    key = (fm, pv[:pos] + (c,) + pv[pos + 1 :])
                else:
                    nfm = fm | (1 << idx)
                    nav = get_avail(nfm)
                    old_map = {av[k]: pv[k] for k in range(len(av)) if k != pos}
                    key = (nfm, tuple(old_map.get(j, 0) for j in nav))
                nxt[key] = nxt.get(key, 0) + cnt
        dp = nxt
    return dp[((1 << m) - 1, ())]


def F_Q3_five_interval_lb(r: int, W_s: int, W_u: int) -> int:
    """Zero-float exact big-integer lower bound on e(Q_3[C_r,...,C_r]) for r >= 1.
    For r == 1, returns exact 687. For r >= 2:
      - When W_s >= 2*r and W_u >= 2*r (full mode), computes exact e(Q_3[C_r,...,C_r]).
      - When W_s < 2*r or W_u < 2*r (windowed mode), sums a non-negative subset of the
        5-interval multinomial decomposition, giving an unconditionally rigorous lower bound.
    """
    if r == 1:
        return 687
    if r < 2:
        raise CertificationError("r must be >= 1")
    if W_s < 0 or W_u < 0:
        raise CertificationError("Window radii W_s and W_u must be non-negative")
    M = 2 * r
    full_s = W_s >= 2 * r
    full_u = W_u >= 2 * r
    s_lo = 0 if full_s else max(0, r - W_s)
    s_hi = 2 * M if full_s else min(2 * M, r + W_s)
    sp_lo = 0 if full_s else max(0, 3 * r - W_s)
    sp_hi = 2 * M if full_s else min(2 * M, 3 * r + W_s)

    max_xy = min(5 * r, max(r + s_hi, 5 * r - sp_lo))
    max_x = min(3 * r, max_xy)
    max_y = min(2 * r, max_xy)

    P = [[0] * (max_y + 1) for _ in range(max_x + 1)]
    d1_x0 = 1
    for x in range(max_x + 1):
        if 0 < x <= 2 * r:
            d1_x0 = (d1_x0 * (r - 1 + x)) // x
        row = P[x]
        prow = P[x - 1] if x > 0 else None
        y_lim = min(max_y, max_xy - x)
        d1_xy = d1_x0
        for y in range(y_lim + 1):
            if x <= 2 * r and y <= r:
                if y > 0:
                    d1_xy = (d1_xy * (r - 1 + x + y)) // y
                v = d1_xy
            else:
                v = 0
            if x > 0:
                v += prow[y]
            if y > 0:
                v += row[y - 1]
            row[y] = v

    d_max_all = max(0, sp_hi - s_lo)
    C_d = [1] * (d_max_all + 1)
    for d in range(1, d_max_all + 1):
        C_d[d] = (C_d[d - 1] * (r - 2 + d)) // d

    up_lo = 0 if full_u else max(0, r - W_u)
    up_hi = M if full_u else min(M, r + W_u)
    L_up = up_hi - up_lo + 1

    b_rows: dict[int, tuple[int, int, list[int]]] = {}
    for sp in range(sp_lo, sp_hi + 1):
        i0 = max(0, (sp - M) - up_lo)
        i1 = min(L_up - 1, min(M, sp) - up_lo)
        if i0 <= i1:
            vals: list[int] = []
            for idx_up in range(i0, i1 + 1):
                up = up_lo + idx_up
                a = M - (sp - up)
                b = M - up
                if 0 <= a <= max_x - r and 0 <= b <= max_y:
                    vals.append(P[r + a][b])
                else:
                    raise CertificationError(f"Out-of-range P read in b_rows: a={a}, b={b}")
            b_rows[sp] = (i0, i1 + 1, vals)

    ans = 0
    for s in range(s_lo, s_hi + 1):
        u_min = max(0, s - M)
        u_max = min(s, M) if full_u else min(W_u, s, M)
        if u_min > u_max:
            continue
        vec0 = [P[r + u][s - u] for u in range(u_min, u_max + 1)]
        d0 = max(0, sp_lo - s)
        d_hi = sp_hi - s
        if d0 > d_hi:
            continue
        k_min = max(0, up_lo - u_max)
        k_max = min(d0, up_hi - u_min)
        c_d0: list[int] = []
        if k_min <= k_max:
            val = exact_comb(d0, k_min)
            c_d0 = [0] * (k_max - k_min + 1)
            c_d0[0] = val
            for idx in range(1, k_max - k_min + 1):
                k = k_min + idx
                val = (val * (d0 - k + 1)) // k
                c_d0[idx] = val

        vec = [0] * L_up
        if c_d0:
            for idx_up in range(L_up):
                up = up_lo + idx_up
                k_lo = max(k_min, up - u_max)
                k_hi = min(k_max, up - u_min)
                if k_lo <= k_hi:
                    v0_hi = up - k_lo - u_min
                    v0_lo = up - k_hi - u_min
                    c_lo = k_lo - k_min
                    c_hi = k_hi - k_min + 1
                    seg_v = vec0[v0_lo : v0_hi + 1]
                    seg_c = c_d0[c_lo:c_hi]
                    if len(seg_v) != len(seg_c):
                        raise CertificationError("Convolution slice length mismatch")
                    vec[idx_up] = sum(map(mul, reversed(seg_v), seg_c))

        for d in range(d0, d_hi + 1):
            sp = s + d
            br = b_rows.get(sp)
            if br is not None:
                i0, i1_end, bvals = br
                seg = vec[i0:i1_end]
                if len(seg) != len(bvals):
                    raise CertificationError("Dot-product slice length mismatch")
                dot = sum(map(mul, seg, bvals))
                ans += dot * C_d[d]
            if d < d_hi:
                # Multiply by (1 + z) inside [up_lo..up_hi]; dropping non-negative inflow at up_lo is safe.
                for i in range(L_up - 1, 0, -1):
                    vec[i] += vec[i - 1]
    return ans


def verify_substitution_N(F_N_fn) -> None:
    """Brute-force verify e(N[P]) = F_N(|P|) * e(P)^4 on 3 distinct base posets P."""
    N_edges = [(0, 2), (1, 2), (1, 3)]

    def build_N_of_P(k: int, inner_edges: list[tuple[int, int]]) -> list[int]:
        preds = [0] * (4 * k)
        for blk in range(4):
            off = blk * k
            for u, v in inner_edges:
                preds[off + v] |= 1 << (off + u)
        for b1, b2 in N_edges:
            for u in range(k):
                for v in range(k):
                    preds[b2 * k + v] |= 1 << (b1 * k + u)
        return preds

    for k, iedges, eP_exp in [
        (2, [(0, 1)], 1),            # C_2 (n=8)
        (2, [], 2),                  # A_2 (n=8)
        (3, [(0, 2), (1, 2)], 2),    # V_3 (n=12)
    ]:
        e_sub = brute_count_le(4 * k, build_N_of_P(k, iedges))
        e_thm = F_N_fn(k) * (eP_exp ** 4)
        if e_sub != e_thm:
            raise CertificationError(f"Substitution theorem failed on N[P] (k={k}): {e_sub} != {e_thm}")


def verify_small_posets_and_substitutions() -> None:
    """Verify self-conjugacy & exact counts of N, Q_3, D_2(2,1), N[P], and Q_3[C_r] (r=1..4 + windowed)."""
    # 1. Explicit self-conjugacy & central anti-isomorphism of N (centered at odd coords) and Q_3
    pts_N = sorted([(b + a, b - a) for a in (-1, 1) for b in (-1, 1)])
    r1N, r2N = build_2d_realizer(pts_N)
    verify_2d_poset_axioms(pts_N, r1N, r2N, lambda p: (p[1], -p[0]), lambda p: (-p[0], -p[1]))
    eN, eNb = brute_2d_le_from_pts(pts_N)
    if (eN, eNb) != (5, 5):
        raise CertificationError("Brute-force check failed on N")

    pts_Q3 = sorted([(j + i, j - i) for i in range(-1, 2) for j in range(-1, 2)])
    r1Q, r2Q = build_2d_realizer(pts_Q3)
    verify_2d_poset_axioms(pts_Q3, r1Q, r2Q, lambda p: (p[1], -p[0]), lambda p: (-p[0], -p[1]))
    eQ3, eQ3b = brute_2d_le_from_pts(pts_Q3)
    if (eQ3, eQ3b) != (687, 687):
        raise CertificationError("Brute-force check failed on Q_3")

    pts_D2 = sorted([(2 * i - j, i + 2 * j) for i in range(-1, 2) for j in range(-1, 2)])
    eD2, eD2b = brute_2d_le_from_pts(pts_D2)
    if (eD2, eD2b) != (687, 687):
        raise CertificationError("Brute-force check failed on D_2(2,1)")

    # 2. Brute-force verify substitution theorem e(N[P]) = F_N(|P|) * e(P)^4
    verify_substitution_N(exact_F_N)

    # 3. Verify 5-interval formula for F_{Q_3}(r) against direct order-ideal DP on Q_3[C_r] for r = 1..4
    for r in [1, 2, 3, 4]:
        f_direct = direct_order_ideal_F_Q3(r)
        f_formula = F_Q3_five_interval_lb(r, W_s=2 * r, W_u=2 * r)
        if f_direct != f_formula:
            raise CertificationError(f"F_Q3 formula mismatch at r={r}: {f_formula} != {f_direct}")
        if r == 4:
            # Verify multiple truncated windows strictly <= independent exact DP count
            for ws, wu in [(1, 1), (2, 2), (2, 3), (3, 4)]:
                f_win = F_Q3_five_interval_lb(4, W_s=ws, W_u=wu)
                if not (0 < f_win <= f_direct):
                    raise CertificationError(f"Windowed F_Q3 LB violated at r=4, ({ws},{wu})")
    # Also verify windowed mode <= full mode at r = 10
    f10_exact = F_Q3_five_interval_lb(10, W_s=20, W_u=20)
    f10_win = F_Q3_five_interval_lb(10, W_s=6, W_u=8)
    if not (0 < f10_win <= f10_exact):
        raise CertificationError("Windowed F_Q3 lower bound violated at r=10")


def verify_vignali_baseline_from_page(witness: dict) -> tuple[int, str, int]:
    """Recompute [Vig2026] bound directly from constants/117a.md verbatim integer E."""
    E_vig = int(witness["vignali_E_mantissa"]) * (10 ** int(witness["vignali_E_pow10"]))
    n_vig = int(witness["vignali_n_base"])
    for _ in range(int(witness["vignali_n_subst"])):
        E_vig = exact_F_N(n_vig) * (E_vig ** 4)
        n_vig = 4 * n_vig
    vig_floor_int, vig_floor_dec = exact_psi_floor_decimal(E_vig, n_vig, 6, 1142000, 1143000)
    return vig_floor_int, vig_floor_dec, vig_floor_int + 1


def verify_final_bound_strict(
    E_final_sq: int,
    N_final: int,
    fact_N: int,
    target_num: int,
    target_den: int,
) -> None:
    f_t = Fraction(target_num, target_den)
    if not (E_final_sq * (f_t.denominator ** N_final) > (f_t.numerator ** N_final) * fact_N):
        raise CertificationError(f"Final bound does NOT strictly exceed {f_t}")


# ---------------------------------------------------------------------------
# Planted-error negative controls (7 non-tautological controls, ALL MUST FAIL)
# ---------------------------------------------------------------------------

def run_negative_controls(
    witness: dict,
    pts: list[tuple[int, int]],
    chain_lens: list[int],
    levels: list[int],
    E_final_sq: int,
    N_final: int,
    fact_N: int,
    fin_int: int,
) -> int:
    passed_rejections = 0

    def must_fail(name: str, fn) -> None:
        nonlocal passed_rejections
        try:
            fn()
        except CertificationError:
            passed_rejections += 1
            return
        raise RuntimeError(f"NEGATIVE CONTROL FAILED TO REJECT: {name}")

    # Control 1: corrupt_poset_edge (shift one point, breaking 90-deg symmetry)
    def ctrl_corrupt_point() -> None:
        bad = list(pts)
        bad[0] = (bad[0][0] + 1, bad[0][1])
        r1, r2 = build_2d_realizer(bad)
        verify_2d_poset_axioms(bad, r1, r2, lambda p: (p[1], -p[0]), lambda p: (-p[0], -p[1]))

    must_fail("corrupt_poset_edge", ctrl_corrupt_point)

    # Control 2: break_self_conjugate (wrong bijection phi'(x, y) = (x, -y))
    def ctrl_bad_phi() -> None:
        r1, r2 = build_2d_realizer(pts)
        verify_2d_poset_axioms(pts, r1, r2, lambda p: (p[0], -p[1]), lambda p: (-p[0], -p[1]))

    must_fail("break_self_conjugate", ctrl_bad_phi)

    # Control 3: break_2d_realizer (swap two elements in L2)
    def ctrl_bad_realizer() -> None:
        r1, r2 = build_2d_realizer(pts)
        r2_bad = list(r2)
        r2_bad[0], r2_bad[1] = r2_bad[1], r2_bad[0]
        verify_2d_poset_axioms(pts, r1, r2_bad, lambda p: (p[1], -p[0]), lambda p: (-p[0], -p[1]))

    must_fail("break_2d_realizer", ctrl_bad_realizer)

    # Control 4: break_mitm_symmetry (wrong central anti-isomorphism tau'(x, y) = (y, x))
    def ctrl_bad_tau() -> None:
        r1, r2 = build_2d_realizer(pts)
        verify_2d_poset_axioms(pts, r1, r2, lambda p: (p[1], -p[0]), lambda p: (p[1], p[0]))

    must_fail("break_mitm_symmetry", ctrl_bad_tau)

    # Control 5: corrupt_witness_half_ideals (tamper cloned witness through real verifier)
    def ctrl_corrupt_ideals() -> None:
        w_bad = json.loads(json.dumps(witness))
        w_bad["half_ideals"] = int(w_bad["half_ideals"]) + 1
        verify_witness_counts(w_bad, chain_lens, levels)

    must_fail("corrupt_witness_half_ideals", ctrl_corrupt_ideals)

    # Control 6: corrupt_subst_factor (inject F_N + 1 into real brute-force substitution check)
    def ctrl_corrupt_subst() -> None:
        verify_substitution_N(lambda r: exact_F_N(r) + 1)

    must_fail("corrupt_subst_factor", ctrl_corrupt_subst)

    # Control 7: tighten_target_two_sided (raise target by +1e-6 to fin_int + 1 = 1.144404)
    def ctrl_raise_target() -> None:
        verify_final_bound_strict(E_final_sq, N_final, fact_N, fin_int + 1, 1000000)

    must_fail("tighten_target_two_sided", ctrl_raise_target)

    return passed_rejections


# ---------------------------------------------------------------------------
# Main certification pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    t0_ns = time.monotonic_ns()
    if not WITNESS_PATH.is_file():
        raise FileNotFoundError(f"Missing witness file: {WITNESS_PATH}")
    witness = json.loads(WITNESS_PATH.read_text(encoding="utf-8"))

    # 1. Verify C DP engine source & points file SHA-256 (pinned filenames in BASE_DIR)
    c_src_path = BASE_DIR / "dp_simd_v3.c"
    c_sha = hashlib.sha256(c_src_path.read_bytes()).hexdigest()
    if c_sha != witness["dp_engine_sha256"]:
        raise CertificationError(f"C DP source SHA-256 mismatch: {c_sha} != {witness['dp_engine_sha256']}")

    pts_file = BASE_DIR / "dstar_86_5_rot21.txt"
    pts_sha = hashlib.sha256(pts_file.read_bytes()).hexdigest()
    if pts_sha != witness["points_file_sha256"]:
        raise CertificationError(f"Points file SHA-256 mismatch: {pts_sha} != {witness['points_file_sha256']}")

    # 2. Construct base poset D*_{86.5}(2, 1), verify equality with points file, verify 2D axioms
    r4_max = int(witness["r4_max"])
    pts = build_dstar_rot21(r4_max)
    file_pts: list[tuple[int, int]] = []
    for raw in pts_file.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) != 2:
            raise CertificationError(f"Malformed line in points file: {raw!r}")
        file_pts.append((int(parts[0]), int(parts[1])))
    if sorted(file_pts) != pts:
        raise CertificationError("dstar_86_5_rot21.txt does not match algebraic D*_{86.5}(2, 1)")

    n0 = len(pts)
    if n0 != int(witness["n_base"]):
        raise CertificationError(f"Point count mismatch: {n0} != {witness['n_base']}")

    r1, r2 = build_2d_realizer(pts)
    axioms = verify_2d_poset_axioms(pts, r1, r2, lambda p: (p[1], -p[0]), lambda p: (-p[0], -p[1]))

    # 3. Independently recompute all exact level widths W[0..n0] and verify witness counts/checkpoints
    chain_lens, levels = exact_ideal_level_counts(pts)
    half_ideals, total_ideals, max_level = verify_witness_counts(witness, chain_lens, levels)

    # 4. Brute-force verification of small 2D posets, outer self-conjugacy & substitution theorems
    verify_small_posets_and_substitutions()

    # 5. Recompute [Vig2026] bound directly from verbatim constants/117a.md E
    vig_floor_int, vig_floor_dec, vig_ceil_int = verify_vignali_baseline_from_page(witness)

    # 6. Reconstruct exact base integer lower bound E_0 = mant << total_shift <= e(P)
    mant = int(witness["dp_mantissa"])
    total_shift = int(witness["dp_total_shift"])
    if mant <= 0 or total_shift < 0:
        raise CertificationError("Invalid DP mantissa/shift")
    E0 = mant << total_shift
    _, base_dec = exact_psi_floor_decimal(E0, n0, 6, 1130000, 1150000)

    # 7. Exact zero-float pure-Python Q_3 substitution lower bound F_{Q_3,LB} <= e(Q_3[C_{n0}])
    W_s = int(witness["q3_window_s"])
    W_u = int(witness["q3_window_u"])
    t_q3_ns = time.monotonic_ns()
    F_Q3_lb = F_Q3_five_interval_lb(n0, W_s=W_s, W_u=W_u)
    q3_ms = (time.monotonic_ns() - t_q3_ns) // 1_000_000

    n1 = 9 * n0
    E1 = F_Q3_lb * (E0 ** 9)
    _, q3_dec = exact_psi_floor_decimal(E1, n1, 6, 1135000, 1155000)

    # 8. Exact N-substitution applied k_N times on top of Q_3[P]
    k_N = int(witness["n_subst_steps"])
    E_cur = E1
    n_cur = n1
    for _ in range(k_N):
        FN = exact_F_N(n_cur)
        E_cur = FN * (E_cur ** 4)
        n_cur = 4 * n_cur

    E_final = E_cur
    N_final = n_cur
    if N_final != int(witness["N_final"]):
        raise CertificationError(f"Final size mismatch: {N_final} != {witness['N_final']}")

    # 9. Exact big-integer final inequality strictly beating unrounded [Vig2026] (< vig_ceil_int/10^6)
    T_target = int(witness["target_num"])
    D_target = int(witness["target_den"])
    f_target = Fraction(T_target, D_target)
    f_vig_ub = Fraction(vig_ceil_int, 1000000)
    fin_int = int(witness["certified_6dec_int"])
    f_fin = Fraction(fin_int, 1000000)
    if not (f_fin >= f_target > f_vig_ub):
        raise CertificationError("Target ordering f_fin >= f_target > f_vig_ub violated")

    E_final_sq = E_final * E_final
    fact_N = exact_factorial(N_final)
    verify_final_bound_strict(E_final_sq, N_final, fact_N, fin_int, 1000000)
    fin_dec = f"{fin_int // 1000000}.{fin_int % 1000000:06d}"

    # 10. Run all 7 non-tautological planted-error negative controls
    neg_passed = run_negative_controls(
        witness, pts, chain_lens, levels, E_final_sq, N_final, fact_N, fin_int
    )

    elapsed_ms = (time.monotonic_ns() - t0_ns) // 1_000_000
    print("=== C_117a ZERO-FLOAT EXACT BIG-INTEGER DOWNSTREAM CERTIFICATION PASS ===")
    print(f"Base poset          : D*_{{86.5}}(2, 1), n = {n0}, chains = {len(chain_lens)} (palindromic)")
    print(f"2D realizer check   : {axioms['total_pairs']} pairs ({axioms['pairs_P']} P / {axioms['pairs_Pbar']} Pbar), phi & tau EXACT")
    print(f"Outer self-conj     : Q_3 (n=9, e=687) and N (n=4, e=5) phi & tau EXACT")
    print(f"Order ideals        : half = {half_ideals:,d}, total = {total_ideals:,d}, max_level = {max_level:,d}")
    print(f"Base DP lower bound : E_0 = {mant} * 2^{total_shift} (from dp_simd_v3.c) => psi(P) >= {base_dec}")
    print(f"After Q_3[P]        : n = {n1:,d}, psi(Q_3[P]) >= {q3_dec} (pure-Python LB in {q3_ms // 1000}.{q3_ms % 1000:03d}s)")
    print(f"After N^{k_N}[Q_3[P]]  : N = {N_final:,d}, C_117 >= {fin_dec} > {T_target}/{D_target}")
    print(f"Live [Vig2026] check: {vig_floor_dec} <= psi_Vig < {vig_ceil_int // 1000000}.{vig_ceil_int % 1000000:06d} (strictly beaten)")
    print(f"Negative controls   : {neg_passed}/7 planted errors REJECTED")
    print(f"Total runtime       : {elapsed_ms // 1000}.{elapsed_ms % 1000:03d}s (0 floats, 0 asserts, pure stdlib Python)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
