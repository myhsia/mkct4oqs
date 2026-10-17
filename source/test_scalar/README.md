# test_scalar — scalar moments (block-sparse Liouvillian)

Self-contained demonstration that `../src_block_sparse` computes scalar bath
moments for the two-level spin-boson model with coupling
`H_SB = V (a0 + a1 q + a2 q^2 + ...)` (linear `H_SB = V q` by default).

## Files
| file | purpose |
|---|---|
| `params.yaml`  | physics parameters (Omega, Delta, beta, lambd, scale, wD), `Nmax_Omega`, `depth`, `poly_coeffs` |
| `run.py`       | **block-sparse path**: `block_moments` (Wick expectations + scipy CSR matvec) |
| `run_legacy.py`| legacy `jcp2025` sparse-dictionary path (`poly_moments`), for comparison |
| `check.py`     | compares `moments.dat` against `reference/moments.dat` |
| `reference/moments.dat` | validated 27-order reference (from `99-production/00-spin_boson_linear`) |

## Run
```bash
python run.py            # -> moments.dat   (default: Nmax = 22)
python check.py          # PASS / FAIL      (expect exact agreement)
```

Optional:
```bash
python run.py --nmax 6 --depth 12    # faster smoke test with a custom truncation
python run_legacy.py                 # legacy jcp2025 (writes moments.dat too)
python run_legacy.py -njobs 4
```

## Truncation and coupling (`params.yaml`)

- **`depth`** — bath-string truncation `K_max`, the maximum total order of the
  retained normally ordered strings. Resolution order is
  `--depth` (CLI) → `params['depth']` → `deg*Nmax_Omega` (`deg = len(poly_coeffs)-1`).
- **`poly_coeffs`** — the coupling polynomial `H_SB = V (a0 + a1 q + a2 q^2 + ...)`
  in numpy order; `[1, 0]` is linear. A single application of the Liouvillian
  raises the string order by at most `deg`, so the first `Nmax_Omega` moments are
  exact once `K_max >= deg*Nmax_Omega` (which is the default when `depth` is
  omitted). For quadratic coupling, raise both accordingly, e.g. `[0.1, 1.0, 0.0]`
  with `depth >= 2*Nmax_Omega`.

The Liouvillian build and the bath expectation values show up as two tqdm bars
(`building block-sparse L`, `wick expectation values`). Results are cached under
`./cache/<param-hash>/` (joblib), keyed on the physics parameters.
