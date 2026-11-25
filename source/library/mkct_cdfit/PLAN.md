# cdfit: the common-denominator rational family

Working plan and design record for the continued-fraction reconstruction of the
MKCT memory kernel `K_1(t)`: what was measured, what was rejected and why.
The physics lives in `.opencode/skills/SKILL.md` §11; the repository rules in
`AGENTS.md`.

## The object

One parameter, the number of moments consumed `N_mom`.  The kernel is one
rational function of the **time** variable, shared by the whole 4x4 kernel:

    K_1(tau) = P(tau) / q(tau),   deg q = L,  deg P = M,  L + M = N_mom - 2,
                                  L >= M  (the denominator is the long one)

with **one** scalar denominator `q` (every element shares the pole set) and one
matrix numerator `P` whose entries are the Padé equations, `P = q . c` truncated
at `M`, where `c_n = K_1^(n)(0)/n!`.  `tau = t/rescale` is the rescaled time the
solver works in: the moments arrive carrying `Omega_n = rescale**n Omega_n^phys`,
so the series built here is the stored kernel
`K_stored(tau) = rescale**2 K_phys(rescale tau)`.

It is never a fraction per element, never a contour integral, never a mode sum.

## The series convention (decided)

The family is built from the **corrected** Taylor vector: `kernel_series` divides
every entry by its factorial, which `deriv_Kn_recursive` cannot do for the last
one (it leaves `K^(m)(0)`, and that defect is load-bearing for the published Padé
scan).  The recorded `pade_scan.py` baselines therefore do not describe this
family, so they were **regenerated** under the same convention: `cdfit_scan.py
--baseline` writes the reference pair scan — same grid, same metric, same window
— to `output/cdfit_baseline_results.json` and `output/cf_baseline.md`, and
`FIG6@cdfit_conv.py -scan PATH` reads it (the default stays the production cache, so
the existing figure is unchanged; verified: identical extracted text,
`md5 ebdcfc22…`).

Depth currency: a CF row at `N_mom` uses `N_mom - 2` Taylor coefficients, a Padé
pair with `Nmax` uses `Nmax - 1`, so the matching pair depth is `Nmax = N_mom - 1`.

## The corrected-series baseline (measured)

`python cdfit_scan.py --baseline -prefix CF-verification A-base_line`

| config | best pair | Nmax | error (%) | diagonal `[m/m]` (Nmax) |
|---|---|---:|---:|---|
| `CF-verification` | (12, 6) | 20 | 0.1798 | 17.72 (6), 10.53 (8), 6.52 (10), 4.10 (12), 2.58 (14), 1.64 (16), 1.08 (18), 0.775 (20), 0.618 (22), 0.598 (24) |
| `A-base_line` | (14, 9) | 25 | 0.6341 | 8.2e6 (6), 1.5e6 (8), 104.7 (10), 101.9 (12), 4027 (14), 109 (16), 89.0 (18), 86.9 (20), 100.2 (22), 39 (24) |

Against the production conventions recorded in the skill (`0.18 %` / `0.6578 %` at
the same pairs, diagonal `33.8 … 0.62` and `98.0, 8.2e6, …`): the corrected
series reproduces the same *best* pairs and the same diagonal, shifted by one
order — exactly the relation the notes predicted (`fixed(m,n) ≈ as-is(m-1,n-1)`).

**The good pairs have a denominator longer than the numerator** (`14/9` at 25
moments, `12/6` at 20).  That is the structural fact the whole construction turns
on.

## The construction

1. **Samples.**  The elementwise family at the same denominator degree as the
   fraction, `M = n_coef - 1 - L`, evaluated on a Chebyshev grid over
   `[0, tau_ref]`, `tau_ref = tfout/rescale`.  It is built in `tau`, never in the
   window variable: the monomial coefficients there are `tau_ref**n` times larger
   and the family blows up by `1e31` at the far end (measured).
2. **Common denominator.**  A vector fit: one scalar `q` and a *free* numerator of
   degree `M` per element, so the linearised problem `q K_ij - p_ij = 0` has
   enough freedom for an improper kernel, solved by least squares with
   Sanathanan-Koerner reweighting by `1/|q_prev|` and per-element amplitude
   scaling.  The fit only *places the poles*; it is never the shipped numerator.
3. **Polish.**  The free-numerator residual is not the objective: a free numerator
   reproduces samples to `1e-13` while the moment numerator misses by `1e11`.  The
   denominator is refined by a Levenberg-Marquardt fit of the **shipped** misfit
   (`P = q . c` truncated), which is what the solver actually runs.
4. **Degree.**  The shipped misfit over the proper regime
   `L = ceil((n_coef-1)/2) … n_coef-3` is recorded for every depth; the chosen
   degree is the smallest within `MISFIT_MARGIN = 1.2` of the best.  The ladder is
   read in full because the misfit is not monotone in the degree.
5. **Self-report.**  `convergence_state` compares two depths: the change of the
   reconstructed matrix on the window, the movement of the pole set, and the
   growth instrument's verdict (`terminator(growth(...))`).  No reference solution
   is involved.

## Defects found and fixed (each measured)

1. **The regime.**  Taking "the numerator eats the rest of the series" with `L`
   running *up from 1* forces `M > L`, where the denominator's last equations are
   noise-dominated and the window fills with poles.  Every construction measured
   in that regime failed (`1e3 … 1e140 %`).  With `L >= M` the same machinery gives
   `0.60 %` and `0.26 %`.
2. **The Padé solve must be direct.**  `numpy.linalg.lstsq` truncates the
   (deliberately ill-conditioned) denominator system and returns a different, much
   worse approximant: `0.73 %` against `40.9 %` at `CF-verification`, `N_mom = 25`.
3. **The sample source must be built in `tau`** (see above), not in `z = tau/tau_ref`.
4. **A free numerator is not an objective** (defect 3 of the construction).
5. **The kernel arm.**  The engine samples `[0, tfout]`, the interval the march
   needs; a rational fit has no meaning past its window and
   `estimate_memory_length` reads the sampled array.
6. **Unit contract.**  `MKCT_solver` carries the *stored* moments and
   `MoriGQMESolver.init` divides `Omega` by `rescale` and `Kt` by `rescale**2` in
   place; handing over physical values rescales the frequency matrix by `1/s` and
   produces ~100 % errors that look like a bad approximant.
7. **`scipy.pade(c, m, n)`** returns a numerator of degree `m` and a denominator of
   degree `n`; the scan's pair `(m, n)` is passed as `pade(c, n, m)`.  Swapping them
   turns the good family into a wandering one.

## Result against the gates (measured, full depth)

| config, `N_mom = 25` | cdfit | diagonal (same depth) | envelope (best pair so far) | verdict |
|---|---:|---:|---:|---|
| `A-base_line` | **0.6004 %** | 39.0 % | 0.6578 % | (b) pass: beats the envelope |
| `E-fast_bath` | **0.8407 %** | 81.2 % | 0.7409 % | beats the diagonal by 100x; 13 % short of the envelope |
| `CF-verification` | **0.2561 %** | 0.5978 % | 0.1798 % | (a) pass on the diagonal (the 0.62 % bar); 0.18 % target not reached |

The envelope is what the two-parameter scan buys when it is allowed to look at the
answer; the CF family reaches it on `A-base_line`, comes within 13 % on
`E-fast_bath`, and stays 1.4x above it on `CF-verification` while beating the
diagonal by 2.3x there.

`python cdfit_scan.py -prefix CF-verification A-base_line` gives the whole curve
(`output/cdfit_scan_results.json`, `.md`).  The tail of each curve:

    CF-verification, N_mom 15..25:  3.04, 2.42, 1.80, 1.44, 0.647, 0.457, 0.515,
                                    0.162, 0.199, 0.271, 0.256  %
    A-base_line,     N_mom 17..25:  16.0, 17.7, 5.03, 2.27, 2.68, 1.67, 1.15,
                                    1.12, 0.600  %

Accuracy rises with `N_mom` along the tail on both configs, with noise, and the
last two depths are the best of each curve.  `converged` is `false` at every
depth: the self-witness requires the reconstructed matrix to move by less than
`1e-3` between consecutive depths and the achieved movement is `1e-2`-ish, and the
chosen degree still jumps (3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 8, 9, 10, 12, 12,
12, 14, 14 on `A-base_line`).  That is the honest report at these depths, not a
bug; the deltas are in the JSON so the reader can see the sequence settling.

Both are one shared denominator for the whole 4x4 kernel, both report their own
degree (14) and shipped misfit (`6.9e-4`, `1.4e-2`), and both keep `C(0) = I`
(defect `0.0e+00`).

## Files

| file | contents |
|---|---|
| `fraction.py` | `kernel_series`, `growth`/`terminator`, `pade_denominator`/`pade_numerator`, `elementwise_kernel`, `window_samples`, `pole_fit`, `polish_denominator`, `shipped_misfit`, `fit_denominator`, `degree_floor`/`degree_ceiling`, `choose_degree`, `build_fraction`, `Fraction`, `fraction_from_moments`, `convergence_state`, `active`/`active_pairs` |
| `solver.py` | `CFConvolution` (the `GQMEConvolution` signature, `conv_domain = 'time'` only) beside the prototype kept for `diagnose.py` |
| `cdfit_scan.py` | the CF scan (`--baseline` regenerates the reference curves) |
| `check_cdfit.py` | `--unit`, `--engine`, `--prefix` |

`python check_cdfit.py --unit --engine` → 20 / 20 (synthetic three-pole kernel: poles
to `8.5e-12`, Padé equations to `6.0e-15`, reconstruction to `3.9e-12`);
`--prefix CF-verification` → 3 / 3.

## Rejected: the direct moment-only route (measured)

> **Correction (2026-11-23).**  The *class* part of this rejection — "the moment Hankel is
> indefinite, so no Herglotz terminator exists, the failure is the class" — is withdrawn.  The
> archived moments satisfy `Omega_n = i^n R_n` with `R_n` real, so in the frequency variable
> `nu_n = (-i)^n Omega_n` the Hankel is Hermitian positive semidefinite (`min eig -3e-17`
> relative) and every `beta_n` is real and positive at 60 digits.  The indefinite number came from
> `eigvalsh` applied to the unrotated Hankel, which is complex *symmetric* and outside that
> routine's contract, and the right-half-plane poles were the mirror image of the same set under
> the variable change.  The route is still not the production method, but for the measured reason
> — conditioning and resolution (`jf_scan.py`: 264-505 % on the scalar autocorrelation, and a
> finite Gauss rule cannot represent the decay) — and the real J-fraction lives in
> `jfraction.py`.  The measurements below stand; only the sentence that attributes them to
> positivity is retracted.

What the memo calls the intended construction — the truncated hierarchy / block
J-fraction, one shared pole set by construction — was implemented and measured.
`K_1(tau) = [exp(M tau) v]_1` with `M` the hierarchy from the moments and `v` the
stacked `K_n(0)`: no fit, no optimiser, one pole set (the spectrum of `M`).

**The semigroup, evaluated with `scipy.linalg.expm`** (scaling and squaring, so no
residues are formed and the memo's eigendecomposition overflow cannot be blamed):

| depth | `A-base_line` | `CF-verification` | max Re lambda |
|---:|---:|---:|---:|
| 9 | 7.6e59 % | inf | +3.15 |
| 13 | 2.6e89 % | inf | +4.90 |
| 17 | 1.9e119 % | inf | +6.65 |
| 21 | 2.2e149 % | inf | +8.40 |
| 25 | inf | inf | +10.15 |

The truncation is not a dissipative approximation: it carries eigenvalues in the
**right half-plane**, growing with depth (+3.1 to +10.2 on the reference
scenario), so `exp(M tau)` grows like `exp(10*40)` over the window while the true
kernel decays (`max|K|` reaches `1e187`).  Any t-domain evaluation of that object
inherits it; the evaluator is not the obstacle.

**The stable half kept** (the invariant subspace with `Re lambda < 0`,
orthonormalised by SVD, block exponentiated; the invariance defect and the
projection weight printed so a failure is attributable):

| depth | `CF-verification` | weight | defect | `A-base_line` |
|---:|---:|---:|---:|---:|
| 9 | 40.8 % | 0.96 | 1e-15 | 7.4e58 % |
| 17 | 14.6 % | 1.00 | 1e-14 | nan |
| 25 | **5.45 %** | 1.00 | 1e-14 | nan (`|K(0)| = 1.7e11`) |

On the verification model this **converges with depth** — a genuine direct result
— but lands at 5.45 %, twenty times worse than the fitted route's 0.256 %.  On the
reference scenario the stable subspace is not a usable representation: the
invariance defect grows from `1e-12` to `1e-6` and the projected initial condition
blows up to `1e11`.

**The tail terminator** (the abrupt `K_{N+1} = 0` replaced by a modelled tail: the
moment sequence extended by `p` moments whose growth `r_n = |Omega_n|^(1/n)`
follows a linear fit of the measured tail, phase of the last moment reused), with
the stated stop condition *E < 1 % on `CF-verification` at depth 25*:

| extension | geometric | growth-fitted |
|---|---:|---:|
| +2 | 4.37 % | 4.57 % |
| +4 | 5.00 % | 5.32 % |
| +6 | 5.68 % | 6.06 % |

`A-base_line` stays `nan` with `max Re lambda` `+10.3 … +12.5`.  The best result,
4.37 %, is **four times above the stop condition**, so the experiment closed there
and no work was spent on the reference scenario.  The terminator shifts the answer
by a few percent, not by the factor of twenty that would make it competitive.

**Why no terminator can exist: the class mismatch.**  The J-fraction/Pade
machinery carries its stability guarantee from positivity: a Stieltjes
(Herglotz) moment sequence has a positive-semidefinite moment Hankel and keeps
every convergent pole on the negative real axis.  The MKCT kernel is not such a
sequence, and this is measured, not asserted (`diagnose.py`, finding 7):

| config, depth 25 | scalar RHP/total | matrix RHP/total | max Re lambda | moment Hankel |
|---|---:|---:|---:|---|
| `CF-verification` | 12 / 24 | 24 / 96 | +21.29 | min eig `-4.2e-2` (2/12 scalar, 4/48 matrix negative) |
| `A-base_line` | 12 / 24 | 49 / 96 | +33.87 | `-2.4e-2` scalar, `-2.7e-1` matrix |

The right-half-plane poles are therefore not a truncation artefact that a tail
could repair — they are what the sequence is.  A terminator would have to turn a
non-Herglotz sequence into a Herglotz one, which no choice of the last level can
do.  This is the structural reason the route is closed, and it is stronger than
the three measurements above: those show the implementations failing, this shows
the class is wrong for the method.

**Verdict.**  The moment-only route is dead for this generator: the truncated
hierarchy is not dissipative, the stable half is either coarse (verification
model) or unusable (reference scenario), and a modelled tail does not repair
either.  What ships is therefore a **common-denominator rational fit** with fitted
poles — the numerators are the moment Pade equations, the poles are not — and the
tag is now `cdfit`.  The claim "one parameter" survives; the claim "continued
fraction" does not.

## Delivered

| piece | state |
|---|---|
| `fraction.py`, `solver.py` (`CFConvolution`), `check_cdfit.py` | done, 20 / 20 + 3 / 3 |
| `cdfit.py`, `mkct.py -method cdfit` | done; writes `corrmat_cdfit.npz` (`C(0)` defect `0.0e+00`) |
| `corrmat.METHODS` + `FIG3.METHOD_LS` | `cdfit` registered; `FIG0`/`FIG4` draw it, and the manuscript's `compare@` float deliberately does **not** include it |
| figures | `corrmat-cdfit@A-base_line.pdf` (`FIG0`), `cdfit@A-base_line.pdf` (`FIG4`), `cdfit_conv@A-base_line.pdf` (`FIG6`), copied to `context/figures/` |
| `cdfit_scan.py --baseline`, `FIG6 -scan` | done, like-for-like reference curves |
| `-nmax N` on `cdfit.py`, `mkct.py -method cdfit`, `check_cdfit.py --prefix` | done: the single parameter, the number of moments consumed |
| `FIG7@cdfit_bench.py` → `cdfit_bench@<prefix>.pdf` | done: the 1-D analogue of `FIG2@pade_conv.py` — the correlations at a few depths beside the error curve, the selected depths starred |
| CI | `cf` path filter, `need_env` term and job running `check_cdfit.py --unit --engine` |
| guides | `AGENTS.md` (drivers, `mkct_cdfit/` bullet, CF pitfalls, workflow, CI) and `SKILL.md` §11a; the general rule went to the machine-global `repo-rules` |

The figure name is `cdfit_conv@`, not `cf@`: `FIG4@robustness.py` names every
per-method figure `<method>@<prefix>.pdf` and the CF method is registered as
`cf`, so the two collided (both wrote `cf@A-base_line.pdf` until it was renamed).

## Next

The moment-only route is **closed** (above): no further work there.  What remains:

1. The **binary rule** is the one item not done: it needs a commit and a push
   (`CI` green on `main`, then the `bin-<sha7>` release and
   `tools/fetch-binaries.sh moments` with its numeric check), and committing is
   the owner's call.  `tools/verify_binary.py` also exercises the moment engines
   only, so a CF leg for the frozen bundle is a follow-up, not claimed.
2. The two time steps differ by design: `cdfit_scan.py` scores at `dt = 1e-2` (the Pade scan's
   convention, so the curves are comparable) while `cdfit.py` runs at `mkct.py`'s `DT = 1e-3`; the same
   depth therefore scores `0.580 %` through the driver and `0.600 %` in the scan on
   `A-base_line`.  Quote whichever matches the claim.
3. The 0.256 % → 0.18 % gap on `CF-verification` survives a **real** denominator:
   measured, the real and complex forms tie (`0.2561 %` each, shipped misfit
   `1.37e-2`), so the conjugate-union hypothesis was wrong and the limit is the
   single denominator of degree 14 rather than its symmetry.
4. `E-fast_bath` is `13 %` above its envelope (`0.841` against `0.741`) while the
   diagonal is `81 %`: the degree rule is what to tune, not the family.
