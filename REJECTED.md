# Rejected methods, and what they taught

Every reconstruction tried on this generator is recorded here with its measured
failure, because the record is what survives when the code does not. The rule this
file exists for:

> **Scenario names below are historical.** The configs were relabelled on 2026-11-28:
> `C-no_bias`->`B-no_bias`, `E-fast_bath`->`C-fast_bath`, `F-slow_bath`->`D-slow_bath`,
> `G-lowT`->`E-lowT`, `H-highT`->`F-highT`, `K-linear_quad`->`G-linear_quad`;
> `I-weak_coupling` and `J-strong_coupling` were removed. The numbers below keep the
> name the config had when they were measured.
>
> **A rejected method's code may be deleted. Its lesson may not.**
> What was tried, the mechanism of failure, the measured numbers and where they came
> from stay here in full. Nothing that was not authored in this repository is deleted
> on the strength of a failure recorded here.

Numbers are the matrix Frobenius error in percent over the config window unless a
row says otherwise, measured through the production march (`MoriGQMESolver`,
`conv_domain = "time"`), on `A-base_line` / `E-fast_bath` / `CF-verification`.
The surviving method is `bary` (shared barycentric denominator); its numbers are in
`AGENTS.md`.  The fitted shared denominator (`cdfit`) was **retired at the user's
call** -- see the section below, which records that it was *more* accurate than the
survivor on two of three configs.

---

## 1. The continued fraction as a solver

**What it was.** The moment sequence's Jacobi continued fraction: rotate
`nu_n = (-i)^n Omega_n`, build `alpha_n, beta_n` by Stieltjes/Gautschi, and read the
kernel or the correlation from the convergent.

**Why it failed, in two independent ways.**

1. *Conditioning*: the moment-to-recurrence map loses digits like the moment problem
   does. From 25 moments only **5-11 quadrature levels** survive (`usable_levels`),
   and the nodes they supply span `+/-100`, i.e. the whole band rather than the
   region the dynamics occupies.
2. *Resolution*: a finite Gauss rule of a positive measure is a sum of **undamped**
   oscillators. The physical `C(t)` decays because its measure is absolutely
   continuous over an unbounded band; that decay appears only as the node count grows,
   and the node count is exactly what the moments cannot buy.

**Measured.** No terminator: `415 / 456 / 318 %`. With a constant (square-root) tail:
`50.2 / 74.7 / 135 %`. With a linear tail, worse. On exact objects (dressed two-mode
hierarchy, Gaussian): the rule matches the direct propagation at `t = 0.5` to four
digits and misses the revival (`0.89` against `0.36` at `t = 2`).

**The terminator was a real gain and is still not the method**: extending the ladder
by `alpha_n = alpha_L`, `beta_n = beta_L` turns the tail's poles into a square-root
branch point, the density becomes continuous, and the error drops by a factor of five
to thirty (`400 % -> 7-137 %`), with `int rho = 0.9997` and `rho >= 0` on eleven of
twelve scenarios (`K-linear_quad` flags itself: `min rho = -7e-3`). The closed-form
gate was the semicircle, recovered to `6.3e-3` L1.

**What would revive it.** A node count the archived moments cannot supply, i.e.
either many more moments or a functional that measures the band adaptively.

---

## 2. The class verdict that was wrong (kept, because it was a *correction*)

Not a rejected method but the opposite, recorded here because it began as a rejection.

The earlier record said the sequence is not Stieltjes, so no terminator exists and the
route is closed permanently. That is false. The archived moments satisfy
`Omega_n = i^n R_n` with `R_n` real exactly, so in the frequency variable
`nu_n = (-i)^n Omega_n` the Hankel is Hermitian positive semidefinite
(`min eig -3e-17` relative, `0/13` negative) and every `beta_n` is real and positive
at 60 digits, in both projections. The old number came from `numpy.linalg.eigvalsh`
on the **unrotated** Hankel, which is complex *symmetric* and outside that routine's
contract; the "right-half-plane poles" were the mirror image of the same set under the
variable change, since the poles are `s = i*node`.

The code that establishes this is **kept** (`library/mkct_cdfit/jfraction.py`,
`diagnose.py` finding 7, `check_cdfit.py --jfraction`): deleting it would restore a
false claim in the manuscript.

---

## 3. Maximum entropy

**What it was.** `rho = Z^-1 exp(-sum lam_n (omega/W)^n)` on a band, maximising
`-int rho ln rho` subject to the moments: unique, positive by construction, continuous,
and convex to solve. The algorithm worked — the Gaussian is recovered to `4.7e-14`,
the archives converge to `1e-5`, and the band is a domain (`3.6e-7` L1 between
`W = 6` and `W = 20`).

**Why it failed.** The information saturates after about four constraints. The ladder
is `93.5, 45.3, 45.2, 45.4, 45.8, 45.9 %` at `N = 6, 10, 14, 18, 22, 25`: the knob
stops being a convergence parameter and becomes a tuning parameter, which fails the
admissibility rule.

**Measured.** `45.9 / 76.4 / 42.4 %`.

**Implementation note worth keeping**: the exponent must be written in the **scaled**
power `(omega/W)^n`. The raw monomial reaches `W^N` and the moment-orthonormal basis
explodes at the band edge; with either, the Newton diverges near `N ~ 10`
(residuals `1e1` to `1e4`). This was the difference between a working solver and a
silent failure, and it cost several iterations to find.

---

## 4. The other direct reconstructors of `C`

All of these reconstruct the correlation from **its own moments**, with no memory
kernel and no march. They are grouped because they failed for one reason: the moment
set does not determine `C` on this window.

| method | measured | mechanism |
|---|---|---|
| diagonal Pade `[L/L]` | `3.9e3 / 2.2e3 / 5.5e3` | a bad approximant of this sequence, not an arithmetic problem (80-digit repeat changes the 9th digit) |
| ESPRIT / Prony, rank `N/2` | `100 - 350` | `d_n = n! c_n` grows factorially; the Hankel is catastrophically ill conditioned even after growth rescaling |
| Borel-Pade | `92.6 / 63.0 / 427` | the classical cure for an asymptotic series, and still two orders above the gate |
| Wynn epsilon | `1e11 - 6e11` | per-`t` acceleration diverges on this coefficient growth |
| AAA on dense window samples | `33.2 / 66.5 / 42.4` | converges *on the samples*, not on the shipped object; forcing the pole count destroys the apparent gain |
| rational Krylov / multi-point Pade | `26 - 190` (on **exact** objects) | 64 shifted samples over a support of width 12 cannot resolve a density with features of width 1 |

**The ceiling.** Seven independent reconstructors of `C` from its own moments land in
`33 - 93 %`. This is a property of the data: the moments are local jets at one point
and the window is a sixty-fold extrapolation (Taylor radius `0.198` against a
reporting window of `12`). It is why an error below one percent requires the
kernel-then-GQME structure, not a better interpolant.

---

## 5. Sharing the denominator the wrong way

**Clustering the elementwise Pade poles** into a common pole set — i.e. `cdfit`
without its fit — gives `22.9 / 38.2 %` against `0.6 %`. The elementwise denominators
are ill conditioned by construction (`rcond 1e-20`), so their poles are garbage even
when their cluster centres look plausible. **Deriving the poles instead of fitting
them costs a factor of 57.** This is the single strongest piece of evidence that the
fit is not a defect of `cdfit` but the well-conditioned way to place poles.

---

## 6. Bounded-moment spectral methods (Chebyshev / KPM)

**What it was.** `mu_n = <ell|T_n(Mhat)|b>` with `Mhat = (M - a)/sigma`, reconstructed
with Jackson damping: bounded moments, no rational model, one monotone knob.

**What worked.** The moments are genuinely bounded (`max|mu_n| = 1.00` at every order
when the band covers the spectrum) and the convergence is monotone on a Gaussian toy
(`76, 55, 28, 9.9, 2.8 %` at `N = 20, 40, 80, 160, 320`). The conditioning wall that
kills Taylor moments does not exist here.

**Why it still failed.** Resolution is `sigma_spurious / N`. The band must contain the
*operator's* spectrum, not the correlation's support: on the dressed two-mode object
the weight-carrying support is `+/-7.3` while the truncated generator's spectrum is
`+/-31.2`, so `sigma` is set by eigenvalues that carry no weight. Taking the band from
the support instead makes the recurrence diverge (`max|mu_n| = 5.1e5` at `n = 30`,
`3.9e23` at `n = 60`).

**Measured.** `86 %` on the dressed object at `N <= 120`; a percent would need
`N ~ 300 - 1000`.

**What would revive it.** A generator without the spurious high-frequency modes — the
dissipative/orthonormal representation — which lowers `sigma_spurious/support`
(measured `31.2/7.3 = 4.3`) and with it the order needed. That is a new project, not a
tuning of this one.

---

## 7. Shift, scale, and what they cannot do

Not a rejected method, a **lemma** that keeps being rediscovered. With
`M -> (M - a)/sigma` the moments become the Taylor coefficients of the resolvent at
`z = a`: a Mobius change of the spectral variable. Measured on the archived sequence,
shifting by `a = 2` and `a = 2.8` moves every Gauss node by exactly `a` and leaves the
result identical to six significant digits (`135.265 %` at three levels, all three
shifts). So shift and scale buy **conditioning** and never accuracy.

The one class-changing member is `sigma = i`, the rotation that makes the generator
Hermitian. For the Liouvillian the physical shift is `a = i omega_0` (imaginary in
`L`, real in frequency), and the operator that *sifts* to `omega_0` is the resolvent
`(M - a)^-1`, not the shifted power: `(M - a)^n` amplifies the band **edges** unless
`a` is an exact eigenvalue.

---

## 8. What the four cases can and cannot claim

`qhm` is accurate against HEOM. `qah`, `chm`, `cah` have **no reference**:
`reference.py` computes the quantum-harmonic matrix and nothing else. They are drawn,
and their reference-free self-consistency at the deepest depth is
`qah 3.3e-2, chm 9.0e-3, cah 1.1e-1` (`A-base_line`) against the `qhm`
reconstruction's own movement. The anharmonic moment growth is faster
(`|Omega_n|^(1/n)` reaches `16.2` for `qah` against `10.4` for `qhm` at `n = 25`), so
`qah` is the hardest of the four cases. A verdict needs an `extDEOM` reference.

---

## 9. Retired: the fitted shared denominator (`cdfit`)

**Retired on the user's call, not on a measurement.**  This is the one entry in this
file whose numbers do **not** justify its removal: the fitted shared denominator was
**more accurate than the surviving method on two of three configs**.

| config | fitted (`cdfit`) | surviving (`bary`) |
|---|---:|---:|
| A-base_line | **0.580** | 0.615 |
| E-fast_bath | 0.876 | **0.763** |
| CF-verification | **0.282** | 0.368 |

Matrix Frobenius error through the production march.  The reason for the retirement is
architectural: one method instead of two, and a construction with no monomial fit and
no Levenberg polish.  A reader who needs the extra 6 % and 30 % on two configs should
restore it rather than trust this file for it.

**What it was.** The same shared-`q` object the survivor builds, with the denominator
found by a common-denominator **vector fit** on the reporting window (one scalar `q`,
a free numerator per element, Sanathanan-Koerner-iterated least squares), then polished
against the *shipped* misfit; the shipped numerators were the moment Pade equations
`P = q . c`, so the low-order moments were matched exactly.

**The defects that shaped it**, each found by a measurement and kept here because they
are what any future rational reconstruction will hit again:

| symptom | measurement | fix |
|---|---|---|
| the Pade solve returns a poor approximant | direct solve 0.73 % where the minimum-norm least-squares solve gives 40.9 % | solve the square system directly |
| the family blows up at the window end | built in the window variable: 1e31 at `z = 1`; built in `tau` and changed afterwards: exact | build in `tau`, fit in `z` |
| the reconstruction leaves its window | a rational fit means nothing past its interval, and the memory-length estimate reads the sampled array | sample on the interval the march consumes |
| poisoned by the top coefficient | keeping the highest Taylor coefficient costs 0.598 -> 0.726 % | removed by the regime inversion, not by dropping it |
| 100 % error with every step healthy | the engine divides by the scale internally | hand the engine stored moments and stored kernels |
| a plateau-based degree rule is unstable | the shipped misfit is not monotone in the degree | evaluate the ladder, take the smallest within 20 % of the best |
| a free numerator is a poor objective | it reproduces samples to 1e-13 while the shipped numerator misses by 1e11 | only the poles may come from a fit |

**What survives of it** and is still used: the moment algebra
(`kernel_series`, `pade_denominator`, `pade_numerator`) and the march engine, both
kept under `library/mkct_rational/`, because the barycentric reconstruction needs them.

**Where the retired code and its full record live.** The fitted family was merged at
commit `2afe7ff` and removed afterwards, so it is recoverable from history rather than
from the working tree:

```
git show 2afe7ff:source/library/mkct_cdfit/PLAN.md      # the full attempt log
git show 2afe7ff:source/library/mkct_cdfit/fraction.py  # the family itself
git show 2afe7ff:source/library/mkct_cdfit/solver.py    # the convolution engine
git show 2afe7ff:source/library/mkct_cdfit/diagnose.py  # the seven diagnostics
```

with the drivers `cdfit.py`, `cdfit_scan.py`, `check_cdfit.py` beside them at the same
commit. The numbers in the table above were regenerated there with
`python cdfit.py -prefix <name>`, `python cdfit_scan.py -prefix <name>` and
`python check_cdfit.py --unit --engine`. Its per-depth caches
(`corr/xorr_cdfit_orders.npz`) were deleted with it: they held no number that the scan
does not recompute, and the full 20-point curves are in `PLAN.md` at that commit.

## 10. The Cayley moments as a third engine

**What it was.** Instead of the ordinary moments `Omega_n = <A, L^n A>`, use the
moments of the Cayley transform `U_gamma = (L + gamma)(L - gamma)^{-1}`, i.e.
`mu_n = <A, U_gamma^n A>`. Built two independent ways: from the stored moment
sequence, by the `[M-1/M]` Pade resolvent `F(z)` and the binomial identity
`mu_n = sum_k C(n,k) (-2 gamma)^k R_k` with
`R_k = (-1)^{k-1} F^{(k-1)}(gamma)/(k-1)!`; and directly, one shifted solve
`(L - gamma) B_{n+1} = (L + gamma) B_n` per order on the block-sparse Liouvillian.
The dream was a bounded coefficient vector (`|mu_n| <= 1`) and a norm-conserving
time step.

**Why it failed, in two independent ways.**

1. *The conversion is ill conditioned.* A finite set of ordinary moments does not
   determine Cayley moments: the stored sequences reach `|Omega_25| ~ 3e21`, and the
   Hankel system that turns them into `R_k` carries condition `~1e19` (scalar) and
   `~1e59` (operator basis) at `M = 12`. Above `M ~ 8` the digits are gone.
2. *The shifted solves are exact; the spectrum is not.* The bath-string truncation is
   oblique, so the compressed generator is not skew (`||L + L^dag||/||L|| = 1.0`,
   measured at `K = 6` and `K = 10`) and carries spurious eigenvalues with
   `Re lambda > 0`. The Cayley map sends those to `|(lambda + gamma)/(lambda - gamma)| > 1`,
   so the moment sequence grows geometrically and the reconstruction diverges.

**Measured** (`A-base_line`, depth 16, `gamma = 1`, `output/data/A-base_line/cayley_meta.json`
and `output/cayley_report.md`; residuals are the shifted-solve residuals):

| case | residual | `max abs mu` (operator basis) | growth `max abs(w)` | Laguerre error vs HEOM |
|---|---:|---:|---:|---:|
| qhm | 1.4e-13 | 4.6e14 | 10.8 | 6.1e15 % |
| qah | 2.0e-13 | 6.6e14 | 16.8 | 1.0e16 % |
| chm | 3.3e-15 | 2.3e21 | 23.7 | 3.4e22 % |
| cah | 3.8e-03 | 9.8e26 | 46.5 | 1.5e28 % |

A scan of the Cayley scale `gamma = 1, 5, 10, 20, 50` does not help (moments reach
`1e17`-`1e31`), and truncating the reconstruction to the first four moments still
misses HEOM by more than 6. The solver is not at fault -- residuals are at round-off
and the binomial identity is exact to `7e-15` when the shifted inverse moments are
used directly; the *representation* is.

**Lessons that survive.**

* A resolvent evaluated at a finite shift is only as good as the half-plane location
  of the spectrum. Cayley makes the moment problem a trigonometric one (Schur
  parameters bounded by 1), which is the right variable for a dissipative generator --
  and it says precisely why the truncated generator fails: `Re lambda > 0` puts the
  poles outside the unit disc.
* The cure is therefore a representation whose truncation is orthogonal (the
  Hilbert-Schmidt metric, section 12), not an algebraic rewriting.
* Cayley is the right scheme for **imaginary time**, where the propagator is not
  unitary and A-stability is what matters.

**Where the code is.** Commit `82df281` (`feat(cayley)`), kept in history on `main`:
`source/library/mkct_cayley/` (Pade resolvent, binomial transform, reconstructions,
discrete recursion), `source/library/moment/block_sp/block_cayley.py` (the engine),
`source/cayley.py` and `source/check_cayley.py`. The Jacobi recurrence
(`jacobi_coeffs`) was *not* deleted with it: the surviving `cdfit` method needs it, so
it moved to `library/mkct_cdfit/recurrence.py` (the same commit that deleted the
rest).

---

## 11. The thermally dressed hierarchy (the stable variant, still not accurate)

**What it was.** `F_alpha = O_alpha P_alpha(q,p) rho_B` in a thermally dressed,
Hilbert-Schmidt-orthonormal doubled-oscillator basis: because `rho_B^2 ~ rho_B(2 beta)`,
the overlaps are Gaussian averages at **2 beta**, which makes `G = i[H,.]` exactly
anti-Hermitian and the Cayley step a contraction (`~1e-15` norm defect). This is the
variant the supervision notes proposed as the cure for the instability of section 10.

**It is exactly right where it can be checked, and useless at the reference coupling.**

* Exact for the Gaussian bath: two-mode diagonalisation gives `2.4e-2 / 4.4e-3 / 7.9e-4`
  at total degree `K = 4 / 6 / 8`; `C(0) = I` to `1e-10`, `max abs C = 1`, so it is
  bounded, unlike section 10.
* On `A-base_line` the 4x4 matrix at `N = 12, K = 3` is **43 %** off HEOM (25.5 % over
  `t <= 4`); on `I-weak_coupling` (lambda = 0.25) **41 %**. The degree scan is not
  monotone (`N = 8`: 76 / 60 / 69 % for `K = 2 / 3 / 4`).
* The truncated hierarchy relaxes to a **non-thermal** stationary state (population
  0.33/0.47 against HEOM's 0.25/0.75), which is why the long-time curve cannot match.
  Bath resolution is secondary: the discrete-bath dephasing error is `5.9e-2` at `N = 12`.
* Cost: the dimension is `4 C(2N+K, K)` -- `N = 12, K = 4` is 81 900, `K = 6` is 1e8.
  Converging requires both `N` and `K`, and the product is out of reach.

**Lesson.** Stability and accuracy are different properties. The Gaussian dressing buys
the first (exact skewness, exact norm conservation) and not the second: a *total-degree*
cutoff discards exactly the multi-phonon terms that carry long-time memory and detailed
balance. It remains a short-time, few-mode diagnostic.

**Where the code is.** Commit `82df281`:
`source/library/moment/dressed/`, the `-corrmat` mode of `source/dressed.py`, and the
`--dressed` group of `source/check_cayley.py`.

---

## 12. Three compressed representations, and why none of them shipped

All three were attempts to make the truncation orthogonal without paying for the full
basis. Each failed for its own reason; the measurements are the point.

**(a) The Hilbert-Schmidt metric in the collective continuum basis.** Keep the compact
collective-monomial basis, build the Gram `S_ab = <P_a, P_b>_{2 beta}` and the
full-overlap generator `D` (including out-of-basis strings), then solve
`(D - gamma S) b' = (D + gamma S) b`. The Gram is right -- Hermitian and positive,
verified against Fock-space traces, with the row monomials daggered (reversing the mode
order, without which the Gram is not Hermitian) -- and `D` is anti-Hermitian to `~5e-4`
at `K = 5`. But `cond(S) = 3.3e8 / 4.9e12 / 7.4e16` at `K = 4 / 5 / 6`: the
orthogonalisation destroys the skewness (relative defect 0.46 at `K = 4`, 1.0 at `K = 6`)
and the Cayley norm is not conserved. Dead in double precision past `K ~ 5`, and the
reference scenario needs `K = 16`-`25`. Same conditioning wall as section 10, one layer
up.

**(b) Star-to-chain.** The Lanczos tridiagonalisation of the single-excitation matrix
`diag(omega)` from the coupling vector is exact: resolvent, moments and orthonormality
all agree to `~1e-15` for a random bath, and for the reference Ohmic bath it gives
`||c|| = 1.79`, on-site energies `[8.0, 41.7]`, hoppings `[5.3, 12.8]`. This part is
sound and reusable.

**(c) MPS/TEBD on the chain.** The T = 0 kernel is correct -- state overlap with exact
diagonalisation `8.3e-7` at `chi = 64` (`dt = 0.01`, `t = 1`), converging with the bond
dimension (`0.99998522 -> 0.99999917` from `chi = 16` to 64). What was never built is the
finite-temperature layer: a thermofield double is maximally entangled at `beta -> 0`
(bond dimension `d^N`), so the finite-T path must be a vectorised density-matrix (LPTN)
with ket/bra gates. Without it there is no production result, and the rest largely
duplicates `dmrg4oqs`'s tDMRG.

**Lesson.** Each attempt failed at a *different* layer -- conditioning (a), thermal
representation (c) -- and none of them at the algebra, which was verified every time.
That is the diagnostic worth keeping: when a method is exact on small systems and wrong
on the reference scenario, look for the truncation that is not a projection, or for the
temperature that was never built in.

**Where the code is.** Commit `82df281`:
`source/library/moment/{metric,chain,chain_model,mps}.py`, with their checks in
`source/check_cayley.py` (`--unit`, `--dressed`, `--chain`, `--mps`).

## 13. Reproducing these numbers

| numbers | source |
|---|---|
| rotation, guarded Hankel, Gauss rule, positivity | `python check_bary.py --jfraction` |
| the surviving method and the degree/depth ladders | `python bary_scan.py` (both ladders in `bary_scan.md`), `FIG6` (the convergence page) |
| the written archive of the surviving method | `python check_bary.py --bary-prefix <name>` |

The archive-based class tables were produced by a `diagnose.py` that has since been
removed with the fitted family; the closed-form gate above covers the same statements
(`nu` real, `H >= 0`, `beta > 0`, real nodes) on a synthetic measure and on any
sequence passed to it.

The rejected reconstructions were measured with scripts that lived on unmerged
branches; the archives they read (`output/data/<prefix>/moments.*.npz`) are unchanged,
and every construction is described above well enough to rebuild in an afternoon from
that data. That is the deliberate trade: the numbers stay, the code does not.

---

---

## 14. Retired: `source/check.py`, the archive comparator

**What it was.** A script the repository's own author wrote at the start to compare
two moment archives of one prefix: `moments.block_sp.{scl,mat}.npz` against
`moments.symbolic.{scl,mat}.npz`, four cases (`qhm/qah/chm/cah`) times two
projections. It printed the per-order scale-invariant error
`||new - ref||_F / ||ref||_F` and the global one, asserted every order against
`--rtol` (default `1e-5`), asserted that every stored array was `float64` or
`complex128` (catching an `mpf` that leaked out of mpmath as `dtype=object`), and
exited 0/1. It was the only automated pass/fail gate on the moments.

**Why it was retired, at the user's explicit call.** `source/FIG5@stability.py` is
now the tool the project uses. It measures the same quantity, but draws it order by
order, split into the real (even orders) and imaginary (odd orders) content, per case,
with the trend fitted and the per-case maxima printed — and it reads the per-case
archive layout (`.../<case>/moments.<method>.mat.npz`) that the cluster jobs write.

**Measured facts that motivated the retirement.**

| fact | number |
|---|---|
| largest per-order error at the Pade order (25 moments), so the gate passed | ~1.4e-7 (harmonic cases) |
| the same error at 36 moments, quantum-harmonic | **1.7e-4** > `rtol = 1e-5` |
| coverage of the figure | matrix projection, four cases, 1..36 orders |

Its flat tolerance was calibrated for `N = 25`; run on the 36-order archives the
project now delivers it would have printed **FAIL** on double-precision drift, not on
a defect. And it could not read the per-case layout at all. Both are recorded here
rather than left as a surprise for the next reader.

**What survives.** The dtype assertion moved into `FIG5@stability.py`'s `collect()`,
which loads the same archives, so an mpmath leak still fails loudly. What is lost is
the exit-status gate: the agreement is now inspected visually (Fig. 10 of the
manuscript, and the talk's agreement frame) and exercised numerically by the frozen
bundle's selftest (`tools/verify_binary.py`), not asserted by a threshold.

**How to find or regenerate it.** The file lived at `source/check.py` from `f14f298`
to the commit that removed it; `git log --follow -- source/check.py` lists its
history, and `git show <sha>:source/check.py` returns the code. Rebuilding it is an
afternoon: load two archives with `fsutils.load_moments`, compute the per-order
Frobenius relative error, compare to a tolerance. The numbers it used to print are
reproducible from the same archives, which are unchanged.

---

## 15. Closing the kernel reconstruction: two variants, both measured dead

**What it was.** The dialog of 2026-11-24 lists closure as the one open item ("用有
物理内容的尾部取代这个突变截断", the hard cut being `K_{N+1} = 0`). Two independent
readings of "put a physical tail on it" were built and scored on `A-base_line`
(`qhm`, the archive of 2026-11-29), through the **unchanged** production march
(`KernelConvolution` -> `MoriGQMESolver`, `conv_domain = "time"`, `dt = 1e-2`), with
`mre._corrmat_error` against `corrmat_heom.npz`. The same harness reproduces `bary`
at **1.3567 %**, i.e. the recorded 1.362 % for `N = 25`, so the comparison is
apples-to-apples.

**Enabling fact (new, and worth keeping).** The kernel's own series is a *positive
Stieltjes measure*. With `mu_n = i^n n! c_n / c_0` (`c` from
`mkct_rational.algebra.kernel_series`) the rotation defect is `0.00e+00` on all
eight live elements and the Jacobi coefficients are real with **`beta_n > 0` for
12/12 levels at `N = 25`** -- far better than the *correlation's* ladder, which
`jfraction.py` and section 1 of this file already treat as the harder object. The
measured tail is `beta_n ~= 2.46 n^2` and `alpha_n ~= -0.49` (constant).

### 15a. The spectral closure: a constant (Mori) tail on the kernel's ladder

**Construction.** One ladder per live element; the tail beyond the measured
`L` levels replaced by `alpha_n = alpha_inf`, `beta_n = beta_inf`; the resulting
fraction evaluated in closed form on its branch cut,
`Sigma(z) = (z - a - sqrt((z-a)^2 - 4b))/2`, giving the spectral density
`rho(x) = -Im F(x + i0)/pi` and `K1(tau) = tau^m c_m int rho(x) exp(-i x tau) dx`.

**What was right.** The construction is exact where it can be checked: a synthetic
semicircle is recovered to `L1 = 8e-17`, `int rho = 1.0000000`, `min rho >= 0`
everywhere, and the density reproduces **all 23 Taylor coefficients to `5e-12`**
(element `(1,1)`). So the algebra, the rotation, the branch and the normalisation
are not the failure.

**Measured failure.** Marching it gives **22.41 %** against `bary`'s **1.36 %**
(`C(0) = 1` exactly for both). The two kernels agree to
`4.0e-2` relative at low `tau` and diverge at long time: the closure's kernel is
already `4e-10` at `tau = 20` and `1e-13` at `tau = 128`, where `bary`'s envelope
stays around `1e-6`.

**Mechanism, measured rather than guessed.** Inverting each reconstructed kernel to
its own density (`rho = (1/2 pi c_0) int K exp(i x tau) d tau`, `int rho = 1.000`
for both) shows the two spectra carry the same average weight --
`<x^2> ~= 4.95` for both, and both match the 23 moments -- but different *shape*:
`bary`'s has its mass on `0 < x < 1.5` with a **sharp edge near `x ~= 3`**
(mass in `0.1 < x < 1`: 0.359, in `1 < x < 5`: 0.563, above 20: `3e-6`), while the
closure's is smooth and thins out to `|x| ~= 25`. A sharp edge gives an algebraic
long-time kernel; a smooth one dies fast. **The moments do not discriminate the
shape that decides the long-time kernel** -- that is the information ceiling of
section 13, localised at the density's edge.

### 15b. The time-domain chain closure: `K_{N+1} = -kappa K_N`

**What it was.** The notes' own reading ("时域上 closure 会好一些"): march the
auxiliary-kernel chain and replace the hard `K_{N+1} = 0` by a decay of the top
mode, which is the single change the manuscript's instability paragraph
(`eqn:instability`) suggests.

**Measured failure.** It cannot stabilise the chain. Diagonalising the block
companion of `dK_n/dt = K_{n+1} - Omega_n K_1` on the archived `A-base_line` moments
(matrix: `4N = 100`; scalar: `N = 25`), for `kappa = 0, 0.5, 1, 2, 5, 10, 20, 50,
200`:

| `kappa` | 0 | 0.5 | 1 | 2 | 5 | 10 | 20 | 50 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| `max Re lambda` (matrix) | **+8.106** | +8.091 | +8.077 | +8.054 | +8.003 | +7.957 | +7.922 | +7.916 | **+7.914** |
| `#Re > 0` | 49 | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 |

and the scalar chain moves `+8.108 -> +7.927` with `12/25` right-half-plane poles
throughout. `kappa` changes **one** eigenvalue by 2.4 %. The right-half-plane poles
are the roots of the moment series' own denominator, not an artefact of the cut, so
no closure applied at the top of the chain can move them. As a side result this
confirms the manuscript's "half of its eigenvalues have positive real part" on the
current data (49/100, 12/25).

**Lesson.** At this moment budget the closure is not the binding constraint; the
information in `{Omega_n}` is, and it is spent on the bulk of the density, not on
its edge. A closure that could win would have to supply the kernel's long-time
content from physics the moments do not contain -- a different and larger claim.

**How to regenerate.** Two throw-away prototypes (not in the tree):
`tail_full.py` (ladder -> constant tail -> density -> march -> metric, plus the
`bary` comparison in the same harness) and `closure_spectrum.py` (block companion
spectrum versus `kappa`). Both are described above well enough to rebuild in an
afternoon from `output/data/A-base_line/moments.block_sp.mat.npz` and
`corrmat_heom.npz`; `kernel_series` supplies `c_n`, `jacobi_coeffs(..., precise =
True, dps = 60)` the ladder.

---

## 16. Chebyshev / KPM on the current data: the gate fails by two orders

**What it was.** The next method of the queue: recompute the moments as Chebyshev
coefficients of `(L - a)/sigma` by the three-term recurrence (which *is* the
tridiagonalisation) and reconstruct with Jackson damping. Section 6 of this file
measured that route on a dressed two-mode object and found the band set by the
truncated generator's spectrum (`+/-31.2`) rather than by the weight (`+/-7.3`),
i.e. a ratio of 4.3. This entry re-measures the gateway that decides its cost on
the **production** data, before any engine is written.

**Measured (`A-base_line`, `qhm`, block-sparse Liouvillian rebuilt exactly as
`moments.py` builds it: `K_max = 25`, CSR `37184 x 37184`, `nnz = 1 404 160`).**

- the operator's spectral radius, ARPACK `LM`: **`sigma_all = 30.673`**
  (six largest moduli `27.922, 27.922, 28.879, 28.879, 29.676, 30.673`), against
  the moment growth `|Omega_n|^{1/n} = 8.118` at `n = 25`;
- the weight-carrying support of the same functional, from the rotated ladder's
  Gauss nodes and weights (12 levels): `qhm` `|x| in [0.09, 25.70]`, weighted
  `rms = 0.747`, `q95 = 0.866`, `q99 = 2.187`; `chm` `rms = 0.707`,
  `q95 = q99 = 1.474`;
- therefore **`sigma_all / support = 41.1` (`rms`), `35.4` (`q95`), `14.0` (`q99`)**
  -- 3-10x worse than the 4.3 recorded in section 6, on the object that matters.

**The cost, from the resolution formula.** KPM's Jackson-damped resolution in the
scaled variable is `pi/N`, i.e. `sigma pi/N` in the physical one. Reproducing the
`A-base_line` window `T = 32` needs `delta_omega <~ 1/T`, hence
`N >= pi * sigma_all * T = 3084` Chebyshev moments, against a budget of 25.

**The second wall, which is the fatal one.** `Omega_n` is exact only while
`K_max >= d n`, so `N = 3084` moments require `K_max = 3084`. The string basis is
counted by total degree, so its block count grows like `K^2` (2324 blocks at
`K = 25`); at `K = 3084` that is `~3e7` blocks and `~5e8` rows (derived from the
measured `K = 25` count and the `O(K^2)` counting, not measured), three orders
above the present `1.4e6` nonzeros.

**Verdict.** Not a tuning problem. The band ratio *and* the truncation depth both
scale with the order the window demands, so the route is closed at this generator
until there is a representation whose truncation is orthogonal (section 12) or whose
spurious high-frequency modes carry no weight -- which is a new representation, not
a new order.

**How to regenerate.** One throw-away script (`cheb_gate.py`): build the model as
`moments.py` does (`spin_boson`, `parse_coeffs`, `memory_cache`,
`BlockLiouvillian.build(K_max, Nmax, Hsp, V, poly_coeffs, theta, quantum = True,
beta = beta)`), take `eigs(csr, k = 6, which = "LM")`, and compare with the Gauss
quadrature of `frequency_moments(Omega)`.

---

## 17. The single-ratio reconstruction (notes section 9): the hypothesis is false

**What it was.** The dialog of 2026-11-24 proposes reconstructing the kernel from one
number-like object: adjacent moments fix a ratio `R`,
`Omega_{n+1} = -Omega_n R` and `K_{n+1} = -K_n R`, with **the same `R`** for both
sets, and the notes flag it correctly as "a structural hypothesis that needs a
numerical test". This entry is that test.

**The trap, and why the first look is misleading.** Fitting one `4x4` `R` by least
squares to **all** 24 transitions and predicting the next moment gives `1.1e-3`
(`qhm`), `2.5e-4` (`qah`), `1.1e-6` (`chm`) -- which reads as success. It is a
one-step-ahead interpolation on a smooth sequence, and it says nothing about the
relation. Fitting on the early part and predicting the rest is the honest test.

**Measured (`A-base_line`, matrix channel, `Omega_1..Omega_25`).** With `R` fitted on
the first `nfit` transitions and used to predict the rest:

| `nfit` | spectrum of `R` | extrapolated rel. error, `Omega_{nfit+2}..Omega_25` |
|---|---|---|
| 6 | `+-4.647i`, `0`, `0` | 0.37 - 0.91 |
| 9 | `+-7.108i`, `0`, `0` | 0.20 - 1.85 |
| 12 | `+-12.881i`, `0`, `0` | 0.13 - 0.71 |
| 16 | `+-16.015i`, `0`, `0` | 0.07 - 0.68 |

So the sequence is **not** a single geometric mode: `R` keeps only a two-dimensional
oscillatory pair (its other two eigenvalues are exactly zero), and every fit
extrapolates at 7-90 % error. Two further measurements close it:

- the kernel coefficients do **not** share the moment ratio: with `R` from the moments,
  `|c_{n+1} + c_n R| / |c_{n+1}|` is `38 - 197` for `n = 1..9`, i.e. the notes'
  "one `R` for both sets" fails by two orders;
- the implied kernel `K1(tau) = c_0 exp(-R tau)` is **undamped** (the eigenvalues are
  pure imaginary), and marching it diverges: errors above `1e70 %` at every fit depth,
  against `bary`'s 1.36 %.

**What survives.** The parity structure the notes also state -- `Omega_n = i^n R_n`
with `R_n` real -- is exact and is what made the scalar ratios alternate between two
branches (`qhm` `Omega_11`: `-7.69i, -35.60i, -8.60i, -40.00i, ...`). Any future
statement of a ratio relation has to be made on the parity-reduced sequence
(`nu_n = (-i)^n Omega_n`), never on `Omega_n` directly.

**How to regenerate.** One throw-away script (`ratio_full.py`): `fit_R` stacks
`seq[n+1] = -seq[n] R` into a least-squares problem, the extrapolation loop reports
`||-Omega_n R - Omega_{n+1}|| / ||Omega_{n+1}||`, and `KernelConvolution` with
`K1 = c_0 V exp(-Lambda tau) V^-1` gives the march.

---

## 18. The unit-circle (Cayley) functional: infeasible on the assembled generator

**What it was.** The remaining item of the 2026-11-24 dialog: move the spectral
variable to the unit circle, `U = (L - gamma)(L + gamma)^-1`, `mu_n = phi . U^n x_0`,
whose moments are bounded (`|mu_n| <= 1`) iff every weight-carrying eigenvalue has
`Re lambda < 0`.  The measurement was to be made **directly** -- one shifted solve per
order on the current block-sparse Liouvillian -- rather than through section 10's
binomial transform, which is ill conditioned by construction (`cond 1e19`).

**What was established first, and is worth keeping.** The functional was rebuilt from
scratch and validated against the archive before anything was solved: the scalar
projection of `A-base_line`/`qhm` (`A = Pauli x`, `sigma_0 = |0><0|`, state started
from `vec(A)`, covector from `A sigma_0`) reproduces the stored
`Omega_1..Omega_25` to **`4.2e-9`** (median `2.7e-15`).  Two traps cost that
validation: the initial state is `vec(A)`, **not** `vec(A sigma_0)`; and
`key_order(key) = len(key[0]) + len(key[1])` counts **factors**, not total power, so a
"sum of powers" parity filter silently returns the wrong covector (relative errors
`1e3`-`1e7` on the moments while `Omega_1` still matches exactly).

**Measured, on the current operator (CSR `37184 x 37184`, `nnz = 1 404 160`,
`K_max = 25`, `gamma = 8.118`):**

| step | result |
|---|---|
| `eigs(L, k = 6, which = "LR")` | **no convergence** (301 iterations, 3/6 converged) |
| `splu(L + gamma I)` | **did not complete in 1500 s** (killed) |

Both are consequences of the same non-normality that section 15b and section 16
measured from other directions: the operator's bulk has `||L||_F = 1.6e24`, its
Hermitian and anti-Hermitian parts have equal Frobenius norms, and ARPACK cannot
reach the rightmost spectrum of it.  So the fresh `max_n |mu_n|` was **not obtained**,
and this entry does not claim one.

**What the verdict rests on.** Section 10's recorded measurement on the same object
(old convention, depth 16, `gamma = 1`, operator basis): `max|mu| = 4.6e14` with
moment growth `10.8`.  A growth of `10.8` at `gamma = 1` means weight-carrying modes
with `|(lambda-1)/(lambda+1)| = 10.8`, i.e. `Re lambda > 0` -- the bounded-moments
property the dialog asks for does not hold.  The route is therefore closed on
**two** grounds: the recorded unboundedness, and the present infeasibility of even
setting the functional up.

**Consequence that reaches beyond this item.** Every resolvent-based construction on
this generator needs the same kind of large sparse solve: the Cayley moments here,
and the Hilbert-Schmidt metric of section 12a, which is a solve of
`(D - gamma S) b' = (D + gamma S) b`.  At `37184 x 37184` with a `1e24` dynamic range
that solve is not currently practical, so section 12a is blocked at the
*implementation* layer as well as at `cond(S)`.

**How to regenerate.** Two throw-away scripts: `unit_stage1.py` (build the scalar
functional and the archive check) and `unit_stage2.py` (ARPACK, `splu`, the Cayley
recursion; log to a file, since the factorisation outlives a foreground timeout).
A cheaper restart, if anyone wants the number: equilibrate the operator by a diagonal
similarity before factorising, and solve `(L + gamma)` iteratively (GMRES) per order
with a stated tolerance -- 25 solves, ~30-50 min, at the cost of an accuracy floor
exactly where the answer is decided.

---

## 19. Raising the moment budget: it is not the lever, and the engine stops near 53

**What it was.** The proposal of 2026-12-01: the block-sparse engine reaches high order,
so generate more moments on the cluster and retry the reconstructions of sections 15-18.
Measured on `A-base_line`/`qhm` at `N = 25` (production), 36 and 46 (regenerated under
the current convention; the N=46 archive reproduces the production 25 moments to
`3.7e-9` relative, median `1.2e-13`, so it is the same model at a larger basis).

**Measured (bary, best degree over a full sweep `L = 14..31`, same march, `dt = 1e-2`):**

| `N` | Jacobi levels | best `L` | matrix Frobenius error |
|---:|---:|---:|---:|
| 25 | 12 | 14 | 1.3567 % |
| 36 | 17 | 20 | **1.0966 %** |
| 42 | 21 | 22 | 1.5821 % |
| 46 | 22 | 25 | 1.1629 % |

**It is not monotone -- it wanders.** 25 -> 36 improves 19 %, 36 -> 42 loses 44 %, 42 -> 46
recovers, and the best value over the whole range is `1.0966 %` at `N = 36`.  So the error is
a **plateau in the 1.1-1.6 % band** whose position depends on the budget by more than the gain
any budget supplies.  The optimal degree tracks `L ~ 0.55 N` and the ladder keeps its V shape
at every budget, so the "no interior optimum" admissibility criterion is never met.

**The methods that were supposed to need higher order did not improve either:**

| levels | 12 | 17 | 22 |
|---|---|---|---|
| closure (constant tail) | 22.41 % | 19.31 % | **diverges** (`1e100 %`) |
| gauss / diagonalise | -- | `4.9e7 %` | diverges |

So the closure is *structurally* unstable once the ladder is long, not starved of
information: the branch-cut construction with a constant tail has no stable regime at
`L = 22`.

**Mechanism.** The moment sequence carries a bounded amount of usable information and
the rest is conditioning: the correlation's Hankel has numerical rank 4-8 with condition
`1.4e36` at `N = 36`, and the *kernel's* sequence is no better (rank 7 -> 4, condition
`9.9e9 -> 2.8e35` from N=16 to 36). A linear inversion is spent by `N ~ 18`; the
nonlinear fit reaches `~1.1 %` and stops there.

**The engine's ceiling (same measurement).** The bath-string basis grows `x1.21` per
order -- 9 296 strings at `K_max = 25`, 99 133 at 36, 313 065 at 42 -- and the peak RSS
is 34.8 GiB at `K_max = 46` for 17.5 min. A `-nmax 64` job was OOM-killed at 156 GiB
after 23 min, at level 62 with `6.6e6` strings. On a 160 GiB node the ceiling is
`K ~ 53`. **Wall time is not the binding constraint** (the original N=46 estimate of
~3 h was 10x too pessimistic); memory is.

**Lesson.** The budget of 25 already sits at the precision of the moment-to-kernel map.
36 buys 19 % and 46 gives it back, so "generate more moments" is not a route to a better
method here -- it is a route to a larger basis, more conditioning and a slightly worse
number.

**All seven scenarios (measured 2026-12-22).**  The same ladder was run for A-F at N = 42
(A/C also N = 46) and G at N = 21/29, `-case qhm`, best degree of a ladder around
`L = 0.55 N`; the first 25 moments of every archive reproduce production exactly
(`max rel diff 0.0`).  Best matrix Frobenius error N = 25 / 42 (%): A 1.075 / 1.115,
B 0.612 / 0.699, C 1.231 / 0.884, D 1.142 / 1.071, E 0.919 / 1.115, F 0.379 / 0.618;
G N = 21 1.082, N = 29 1.444 (dt = 1e-2).  The optimal degree at N = 42 is `L = 22-23`
for every linear scenario, independent of parameters.  Two controls rule out the obvious
outsources: a tightened linear HEOM bath (Nr = 6, separate = False, fit tlist 0-400;
bath-fit max relative error `3.3e-4` A, `2.5e-3` C) shifts the stored reference by only
0.158 / 0.338 % Frobenius (0.096 / 0.241 % population), and 50-digit mpmath Pade samples
agree with the double samples to `2.2e-15` (perturbing moments at `1e-15` leaves the kernel
at `1e-15`).  So the 0.4-1.5 % floor is the moment-to-kernel rational reconstruction, not
the moment count or the reference; `N = 25` is already saturated (robust universal minimum
about 24-25), no parameter-sensitive moment-count rule exists, and deeper moments are not
the lever.  Archives: `output/data/<prefix>_n{21,42,46}/` (gitignored).

**How to regenerate.** `highn_test.py` (bary sweep + closure + gauss through the unchanged
march) on any `moments.block_sp.mat.npz`; the archives are
`output/data/A-base_line_n36/` and `..._n46/` (gitignored). The cluster scripts were
`moments -prefix A-base_line -case qhm -nmax {36,46} -outdir ... -nproc 1 -njobs 64`
on the frozen bundle, from `/tmp`.

---

## 20. Multi-shift functionals: a conditioning gain that does not address the obstacle

**What it was.** The last lever that is not "a longer single sequence": moments at several
shifts of the generator, `nu_n(a) = phi (L - a)^n x0`, combined into one approximation.  The
appeal is that they are **free** -- `(L - a)^n x0` is a linear recombination of the same
Krylov vectors, so no new basis and no cluster time.

**Measured (scalar and 4x4 matrix channels agree; `N = 25`, `A-base_line`/`qhm`).**  A
*single* shift changes nothing: every single-shift Hankel has the same numerical rank as
`a = 0` (5) and a comparable condition -- exactly the lemma of section 7, shift buys
conditioning and never accuracy.  *Combining* shifts does help the description:

| shifts | rank @1e-12 | condition |
|---|---|---|
| `a = 0` | 5 | 1.1e20 |
| `0, 2` | 6 | 2.5e18 |
| `0, 2, 8.118` | 7 | 3.7e17 |
| `0, +-2, +-8.118` | 8 | **1.1e16** |

Four decades of conditioning and three extra numerically independent constraints, in both
channels.

**Why it is still not the route.**  The shifts describe the *same* resolvent -- a Taylor
expansion at another point is a linear combination of the moments at `a = 0` -- so this is a
better-conditioned *representation* of the same information, which is precisely the mechanism
that already makes section 12's shared fitted denominator work.  The reconstruction family it
enables is the multi-point / rational-Krylov approximation of section 4, and that section
measured its failure at `26 - 190 %` **on exact objects**, with a stated mechanism:
"64 shifted samples over a support of width 12 cannot resolve a density with features of
width 1".  The obstacle is *resolution*, and conditioning is the one thing this lever fixes.

**The operator side is exhausted by construction.**  An operator-pair moment is
`<phi_i, L^n phi_j>`; the four elementary matrices span the `2x2` space, so the 4x4 moment
matrix already covers every pair.  There is no fifth functional of this kind to add.

**Verdict.**  The information ceiling is real and no re-representation of the same data
reaches it.  Recorded so the next reader does not rediscover the conditioning gain and
mistake it for a way through.

**How to regenerate.** `shift_info.py` (scalar, from the saved `L_scalar.npz` + `func.npz`)
and `shift_matrix.py` (the 4x4 functional, rebuilt from the block-sparse Liouvillian); both
iterate `(L - a)` directly, so no binomial transform is involved.

## 21. The exact quartic residual hierarchy: correct, and x2.36 too wide per order

**What was tried.** Replacing the Gaussian (Hartree) closure of the quartic bath by an *exact*
hierarchy that keeps the cubic residual. A bath factor becomes one normally ordered monomial per
oscillator, `F = sum_j c_j w_j^n q_j^a p_j^b`; a term is an ordered product of such factors; the bath
Liouvillian is the Leibniz sum over them and raises the spectral weight by exactly one, because every
term of `H_j` is proportional to `w_j`; and the thermal average is the single-oscillator average in
the quartic equilibrium, exact in `a`, matched factor-to-factor in the continuum (`c^2` survives,
`c^3` vanishes as the bath densifies). Quantum (commutator) and classical (Poisson bracket with a
frozen factor for the `-V{.,U}` contraction). The code was `library/moment/anharm_kernels.py` and
`library/moment/anharm_mode.py`, with `check_anharm.py --kernels/--algebra/--residual/
--convergence/--split` as its harness; it is in the history of the branch that added it, commits
`9d53649`…`92e1531`.

**The measurements it produced, which are worth keeping.** It is *correct*: at `a = 0` it reproduces
the stored `qhm`/`chm` archives to `1.4e-15` / `1.9e-16` in both projections; against an exact bath
of 32 quartic modes the continuum truncation is `3.5e-4 / 5.8e-4 / 3.9e-4` at `Omega_2/3/4` and
shrinks with the mode count; the single-mode action matches an exact Fock commutator to `6.9e-15` and
a sympy Poisson bracket exactly. It also *quantified the closure*: the exact quartic Liouvillian in a
Gaussian reference state reproduces the Hartree archive to `2.2e-16` over `Omega_1`-`Omega_4`, so the
closure is the right dynamics in the wrong state; that state error is `5.0 %` at `Omega_4` and
`21.3 %` at `Omega_6` for the reference `a`, and `15.7 %` / `77.3 %` at `a = 0.8` — **4.5x to 15.6x
the anharmonic effect the closure reports**, because the discarded residual and the Gaussian variance
move the moments in opposite directions.

**Why it was rejected: the basis, not the engine.** A term is an *ordered* product of factors, so
each application multiplies the monomial variants and the left/right insertion orders. Measured key
counts (`A-base_line`, qah): **655 at N = 8, 20 211 at N = 12, 623 489 at N = 16** — a factor **2.36
per moment order**, against the harmonic block engine's 1.21 (9 296 keys at N = 25). N = 25 is
~`3e9` keys, which no node holds; two 12 h cluster jobs (4 cores, 200 GB) produced no archive, the
first killed by a 10 GB default memory request that read as an algorithmic ceiling, the second by its
own 12 h wall at 14.7 GB.

**The escapes, all measured and all rejected.** A per-factor degree cap is worth **1.2x** (511 096
keys at N = 16 with `a+b <= 3` against 623 489 uncapped) — the quartic interaction does not push
degrees high, so the cap is not where the multiplicity lives. Canonicalising the factor order buys
**43x** (14 342 keys at N = 16, growth 1.58 per order, i.e. ~9e5 keys at N = 25) and is **wrong**:
it shifts the moments by `1.2, 1.1, 4.2, 2.0, 26, 8.8` (relative, from `Omega_3` on), because the
order inside a pair is the same-index commutator, `<q p> = i/2` against `<p q> = -i/2`. The
hypothesis that a signed canonical form could stand in fails: at N = 10, the 3 639 ordered keys
collapse to 614 multisets, but only **339 of 614** appear with their full set of `m!` orderings, so
the reachable set is not symmetric under permutation and the antisymmetric parts do not cancel in a
sum over orderings. Assembling the transitions once into a CSR matrix (`anharm_moments_sparse`,
reusing `BathStringBasis` and `BlockLiouvillian` unchanged, both projections agreeing with the dict
reference to `1e-16`) is only **1.4x serial, 2x on eight cores**: it was never the loop.

**How to regenerate.** Restore the two modules and the harness from the branch history and run
`python check_anharm.py --residual --split --convergence` from `./source`; the key-count table comes
from `BathStringBasis(N, N, apply_fn=...)` with the residual `apply_L`. At **N <= 8 the whole harness
runs in about two seconds**, so a low-order validation tool is cheap — the rejected thing is its use
as a 25-moment regenerator, not its correctness.

## 22. The "unknown" `sum_k c_k f(w_k)` of the quartic bath: it is zero, not unknown

**What was proposed.** A note from a collaborator (`bibliography/09-anharmonicity/
anharmonic_quartic.tex`) writes the quartic bath in the single-oscillator basis
`Y_m^{a,b} = sum_j c_j w_j^m q_j^a p_j^b` and closes the moment algebra there. Every term the two
bath Liouvillians generate stays one sum over the modes, which is the right basis (the quartic vertex
`sum_j w_j q_j^4` cannot be written as a product of linear modes, which is why section 21's
ordered-product hierarchy doubled per order). It then stops at one object it calls unknown: the
off-diagonal (`k != l`) part of an inner product is a sum of a *single* power of the coupling,
`I' = sum_k c_k f(w_k)`, while the spectral density only fixes squares,
`J(w) = (pi/2) sum_k c_k^2 delta(w - w_k)`. The suggested escape was to assume `c_k > 0` and write
`c_k = sqrt(2 J(w_k) dw/pi)`.

**Why `I'` never appears.** Two independent reasons, both measurable:

1. *It has no continuum limit.* With `c_k^2 = (2/pi) J(w_k) dw` a single power sums to
   `~dw^{-1/2}` and diverges as the bath densifies, while `c^2` converges and `c^4` dies as `dw`.
   Measured (Ohmic, Legendre nodes on `[0, 60 w_C]`, `f = 1/(1+w)`):

   | `N` | `sum c f` | `sum c^2 f` | `sum c^4 f` |
   |---:|---:|---:|---:|
   | 16 | 0.64543 | 0.68979 | 1.0144 |
   | 64 | 1.24963 | 0.66478 | 0.27385 |
   | 512 | 3.51466 | 0.664779 | 0.03448 |

   So the `sqrt(J)` prescription *creates* the divergent object rather than evaluating it: an odd
   power of the coupling is not "unknown", it is not there. (Both columns scale exactly as
   `sqrt(N)` and `1/N`; `sum c^2 f` is stable to seven digits from `N = 64` on.)
2. *Parity and factorisation kill it term by term.* The bath state factorizes over the modes and
   `x = sum_k c_k q_k` is linear, so `q_j` has zero mean and every surviving index pattern pairs the
   couplings two at a time. In the `Y` basis each term carries exactly one coupling from its single
   system-bath vertex, and its moment is `sum_k c_k^2 w_k^m <q_k^a p_k^b q_k>`: the `k != l` piece of
   the author's general two-`Y` product vanishes because one factor is `<q_l> = 0`.

**The algebra in the note is wrong in four places.** Derived from McCoy and checked against the
explicit Fock-space commutator (interior of a truncated space, `lam = 0.37`, every monomial with
`a+b <= 6`): **worst relative error 1.0e-13**. The note's general formulas omit the descendant
branches:

```
iL_0 Y_m^{a,b} =  a Y_{m+1}^{a-1,b+1} - (i/2) a(a-1) Y_{m+1}^{a-2,b}
                - b Y_{m+1}^{a+1,b-1} + (i/2) b(b-1) Y_{m+1}^{a,b-2}
iL_1 Y_m^{a,b} = -lam b Y_{m+1}^{a+3,b-1} + (3i/2) lam b(b-1) Y_{m+1}^{a+2,b-2}
                + lam b(b-1)(b-2) Y_{m+1}^{a+1,b-3} - 6i lam C(b,4) Y_{m+1}^{a,b-4}
```

(the `a-2` and `b-2` branches are what the note's double sums were reaching for; its `iL_1` has only
the first term, and its `iL_0` has a spurious `m` inside a coefficient). Both branches raise `m` by
exactly one, so `m = n` at order `n` — which is why the note's demonstration table, listing thirteen
terms all labelled `m = 8` at the sixth order with `O(1e-6)` corrections where the verified algebra
gives eight terms at `m = 6` with `O(lam * 10)` coefficients, cannot be right either.

**What replaced it.** `library/moment/yterm/` (section "the `Y` engine" in `AGENTS.md`): the exact
quartic equilibrium, the corrected algebra, and the continuum pairing rule. Verified: the algebra
against the Fock commutator (`1e-13`), the moment sequence against exact Fock evolution of
`i[H, .]` (`6e-16` … `3e-11` for orders 0-8 at four `(w, beta, lam)` points), and the whole engine at
`lam = 0` against the stored `qhm` archive (`1e-5` before the composite `J` rule was fitted, `2e-5`
was the rule's own error). Measured key counts: **91 `Y` terms at N = 25** (max `a+b = n+1`, growth
1.08 per order) against 655 / 20 211 / 623 489 / ~`3e9` for section 21's basis.

**How to regenerate.** `python check_y.py --algebra --merge --table --kernels` (seconds) and
`python check_y.py --archive A-base_line` (the stored-archive gate); the coupling-count table is
`python check_y.py --count`.

---

## 23. The Padé top-coefficient "fix": not necessary (scale rule instead)

`deriv_Kn_recursive` leaves its highest Taylor coefficient `m` undivided by `m!`. The
mathematically clean repair (`fixed`: divide every coefficient `0..m`) was implemented in a
read-only probe and measured on all seven configs, both variants, at six scales per config
(`270` rows; preserved moments rescaled exactly in memory, because `Omega[k] ~ s^(k+1)`):

- Both variants are **scale-invariant** in error (the QHM error is the same to printed
  precision over the scale grid; the two differ in the kernel by `17 %` on `qhm` and `3.9 %`
  on `chm` at the same pair).
- `fixed(m, n) == as-is(m+1, n+1)` at every pair measured:
  A `1.714 %`, B `2.677 %`, C `0.965 %`, D `1.018 %`, E `1.593 %`, F `0.680 %`,
  G `1.207 %` (the as-is value equals the corrected value one order lower per side).
- The classical-channel `LinAlgError` is **not** caused by the missing factorial. It comes
  from the absolute moment magnitude: at `s = 0.25`, `A`'s stored order-25 moments reach
  `1e23` (`1e34` for `qah`) and `E`'s `1e39`; lowering `s` to the parameter-only
  `scale = 0.04 / wC` removes the failure for both variants and every case (and every
  admissible `(m, n)` pair; even `fixed` builds at the old scale).

**Decision (2026-12-19):** the factorial normalisation is left as-is (as `AGENTS.md` records);
the scale rule alone makes all four cases build on all configs, keeps the published order
mapping and numbers, and needs no scan regeneration. The probe is reproducible from the
`scale` rule and `check_scale.py`; if the scan is ever regenerated for another reason, the
fix can be paired with `fixed` pairs shifted by `+1/+1` (equivalently a fresh pair scan).
