# test_tensor — tensorial moments (block-sparse Liouvillian)

Self-contained demonstration that `../src_block_sparse` computes the tensorial
(matrix) moments for the matrix-MKCT model with coupling
`H_SB = V (a0 + a1 q + a2 q^2 + ...)` (linear `H_SB = V q` by default), and the
natural Liouville-space basis (the four matrix units `E_ij`) as initial
condition.

## Files
| file | purpose |
|---|---|
| `params.yaml`  | physics parameters (Omega, Delta, beta, lambd, scale, wD), `Nmax_Omega`, `depth`, `poly_coeffs` |
| `run.py`       | **block-sparse path**: `block_tensor_moments` (Wick expectations + scipy CSR matvec) |
| `run_legacy.py`| legacy `jcp2025` sparse-dictionary path (17's tensorial `poly_moments`) |
| `check.py`     | compares `moments.dat` against `reference/moments.dat` |
| `reference/moments.dat` | validated 27-order reference (from `17-matrix_mkct_formalism/main`) |

## Run
```bash
python run.py            # -> moments.dat   (default: Nmax = 22)
python check.py          # PASS / FAIL      (expect ~1e-12 vs reference)
```

Optional:
```bash
python run.py --nmax 6 --depth 12    # faster smoke test with a custom truncation
python run_legacy.py -njobs 4        # legacy jcp2025 (writes moments.dat too)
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

Each order is a `dim x dim = 4x4` matrix flattened to 16 complex numbers per
line. The build and expectation phases show up as two tqdm bars
(`building block-sparse L`, `wick expectation values`). Results are cached under
`./cache/<param-hash>/` (joblib), keyed on the physics parameters.

`run_legacy.py` needs the sibling project `../../17-matrix_mkct_formalism/src`;
`run.py` and `check.py` do not.
