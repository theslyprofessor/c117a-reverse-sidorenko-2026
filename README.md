# C_117a (Reverse Sidorenko Constant for Linear Extensions): Zero-Float Lower Bound `1.144403 > 1.1444*`

**BibTeX key:** `[Tir2026-117a]`
**Author:** Nakul Tiruviluamala ([@theslyprofessor](https://github.com/theslyprofessor)), 29 Dec 2026
**Target constant:** `C_117` (`constants/117a.md` in `teorth/optimizationproblems`, upstream `493c2489c7ae`)

## Main Result

We establish an unrefereed, zero-float integer lower bound for the reverse Sidorenko constant $C_{117}$ of 2-dimensional posets:

$$
C_{117} = \sup_{P} \left(\frac{e(P)\,e(\overline{P})}{|P|!}\right)^{1/|P|} \ge 1.144403 > \frac{11444}{10000} = 1.1444.
$$

This improves the prior `main` record `[Vig2026]` (`1.1426*`; recomputed directly from the verbatim integer $E = 853412983056466540338529304 \cdot 10^{280}$ in `constants/117a.md` as $1.142615 \le \psi_{\mathrm{Vig}} < 1.142616$ on $18{,}752$ elements) by more than $+0.001787$ (`+0.0018` at 4 decimal places), via two ingredients:

1. **Gaussian-rotated lattice disc $P = D^*_{86.5}(2, 1)$ ($n = 276$):** Rotating the cell-centered odd-coordinate disc $S_0 = \{(a, b) \in (2\mathbb{Z} + 1)^2 : a^2 + b^2 \le 346\}$ by $(x, y) = (2a - b, a + 2b)$ preserves exact self-conjugacy $\phi(x, y) = (y, -x)$ and central anti-symmetry $\tau(x, y) = (-x, -y)$ while achieving $\psi(P) \ge 1.140609$ with $26{,}229{,}796{,}226$ total order ideals ($13{,}248{,}252{,}291$ half-ideals, $2.6\times$ fewer total ideals than `[Vig2026]`'s $D_{90}$).
2. **Exact 5-interval $Q_3$ substitution + $N^3$ tail ($N = 158{,}976$):** Substituting $P$ into the 9-element self-conjugate half-grid $Q_3$ ($e(Q_3) = 687$) raises the bound from $1.140609$ to $\ge 1.143954$ ($n = 2{,}484$) using a pure-Python zero-float non-negative subset of the exact 5-interval multinomial decomposition of $e(Q_3[C_{276}])$. Three $N$-substitutions ($F_N(r) = \frac{1}{2}(\binom{4r}{2r} + \binom{2r}{r}^2)$) then reach $N = 158{,}976$ and prove $C_{117} \ge 1.144403 > 1.1444$.

See [proof.pdf](proof.pdf) ([proof.tex](proof.tex)) for complete self-contained mathematical proofs of all four lemmas (2D realizer/symmetries, general substitution, exact 5-interval $Q_3$ decomposition and windowed lower bound, and the C floor-shift + subset-cardinality short-circuit invariants).

## Honest Trusted Computing Base (TCB) Disclosure

This certificate cleanly separates the fast pure-Python verifier from the heavy base DP counter:

1. **Fast pure-Python downstream verifier (`certify_117a.py`, ~29s, ~53 MiB RSS):** Pure Python 3 standard library (`int`, `fractions.Fraction`), zero floats (0 violations under `ast-zero-float-check.py`), zero raw `assert` statements (safe under `python3 -B -O -I -S -W error`). Verifies:
   - SHA-256 digests of `dp_simd_v3.c` and `dstar_86_5_rot21.txt`, plus exact point-set equality with $D^*_{86.5}(2,1)$;
   - explicit 2D realizer $(L_1, L_2)$ across all $37{,}950$ pairs, $\phi$-isomorphism $P \cong \overline{P}$, $\tau$-anti-isomorphism $P \cong P^{\mathrm{op}}$, chain-length palindrome, and explicit self-conjugacy of $Q_3$ and $N$;
   - exact recomputation of all $277$ order-ideal level widths $W[0..276]$ and palindrome $W[k] = W[276-k]$;
   - brute-force cross-checks on small posets ($N, Q_3, D_2(2,1), N[C_2], N[A_2], N[V_3]$) and exact/windowed $F_{Q_3}(r)$ checks against direct order-ideal DP ($r = 1..4$, plus $r = 10$);
   - exact pure-Python computation of $F_{Q_3,\mathrm{LB}}(276)$ (`W_s = 48, W_u = 62`), three $N$-substitutions, direct recomputation of `[Vig2026]`'s bound from `constants/117a.md`, the final big-integer inequality, and 7/7 non-tautological planted-error negative controls.
2. **Base DP inequality $E_0 = 8040700745815795051398 \cdot 2^{876} \le e(D^*_{86.5}(2,1))$ (`dp_simd_v3.c`, ~49 min on 2 threads, ~2.13 GiB RAM):** Because $D^*_{86.5}(2,1)$ has $13.25\times 10^9$ half-ideals, `certify_117a.py` takes `(dp_mantissa, dp_total_shift)` from `witness_117a.json` and does **not** recompute $E_0$ in Python. The inequality $E_0 \le e(P)$ rests on our zero-float C engine `dp_simd_v3.c` (unconditional non-strippable `REQUIRE(...)` guards, zero floating-point types or calls).
   - **Provenance note:** The 48m40s 2-thread run producing `E_0` executed on pre-hardening revision `0b74e206fba2af709ea0faa4e825a291d5248f0ddc44115eed3543329a23482a`. Subsequent audit hardening (`974c4252...`) touched only input-validation edge cases (`n < 2`, `n >= 512`, duplicate points), non-strippable `REQUIRE` guards, `int64_t` symmetry center arithmetic, `realloc`/`pthread_create` checks, an optional `--no-mitm` test flag, and comments, leaving the DP transition, ranking, floor-shift, and MITM math loops untouched and bit-identical across all 17 benchmarks in `audit_dp_engine.py`.
   - **Independent C engine audit (`audit_dp_engine.py`, ~18s):** Compiles `dp_simd_v3.c` (`u32` and `u64`) and independent PULL-DFS engine `dp_probe.c` fresh from source (`-O3 -Wall -Wextra -pthread`), runs a single-pass lexical zero-float scan, verifies 10/10 small posets bit-exact against brute-force DP (including `1T == 2T` and `MITM == full`), verifies 5/5 medium posets against `dp_probe.c`, and brackets `[Vig2026]`'s exact CRT counts on $Q_{12}$ and $Q_{13}$ (`u64` relative gap $< 10^{-12}$).
   - As with `[Vig2026]`, independent third-party replay of the $n = 276$ base DP is welcomed; the bound is marked `*` pending external replay.

## Reproduction Commands

```bash
# 1. Run pure-stdlib zero-float downstream verifier (~29s, ~53 MiB RSS)
python3 -B -O -I -S -W error certify_117a.py

# 2. Run independent C engine audit suite (compiles fresh from source, ~18s)
python3 -B -O -W error audit_dp_engine.py

# 3. Full zero-float C replay of E_0 <= e(D*_{86.5}(2,1)) (~49m on 2 threads, ~2.13 GiB RAM)
cc -O3 -Wall -Wextra -pthread dp_simd_v3.c -o dp_v3_32
./dp_v3_32 dstar_86_5_rot21.txt 2 1
```

## Artifact SHA-256 Digests

| File | SHA-256 |
| --- | --- |
| `certify_117a.py` | `fb8b5ae310d61cc5166324832e742cc5a00ca5356323c7ccb4d3321b86a298fc` |
| `witness_117a.json` | `16213ce2d5989eee61d468d0202c607dca6af424eabe827fbd2bef4673e15873` |
| `dp_simd_v3.c` | `974c4252df68faeb1913a07c218193303342db3056e29fab0a2447d90036d4c1` |
| `dp_probe.c` | `84327e939e1d2e8fe488adc71a72373301da7679d1cdc7729482a50dd164a26a` |
| `audit_dp_engine.py` | `0c1e2b0a8aa554ef44428ac669aa1c0a05f433d92515be3b80ac583a9c767c5e` |
| `dstar_86_5_rot21.txt` | `04d659895eb93dabcad661f8f195105ad81ffb19a704929ecd4f539b892d1337` |

## Citation (BibTeX)

```bibtex
@misc{Tir2026-117a,
  author       = {Nakul Tiruviluamala},
  title        = {Zero-Float Lower Bound $C_{117} \ge 1.144403 > 1.1444$ for the Reverse Sidorenko Constant via Gaussian-Rotated Lattice Discs and Five-Interval $Q_3$ Substitution},
  year         = {2026},
  month        = dec,
  note         = {Unrefereed computational certificate and standalone verifiers}
}
```
