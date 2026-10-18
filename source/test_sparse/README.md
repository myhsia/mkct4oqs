# block-sparse moments — scalar and tensorial (block-sparse Liouvillian)

Self-contained demonstrations that `../library/block_sparse` computes bath
moments for the two-level spin-boson model with coupling
`H_SB = V (a0 + a1 q + a2 q^2 + ...)` (linear `H_SB = V q` by default), from
one block-sparse Liouvillian (Wick expectation values + a global scipy CSR
matrix for `x <- L x`). The two projections are separate runners:

- `run_scl.py` — **scalar moments** `Omega_n`, from the initial condition
  `mu sigma_0` (`block_moments`);
- `run_mat.py` — **tensorial (matrix) moments** `Omega_n[j, i]`, with the
  natural Liouville-space basis (the four matrix units `E_ij`) as initial
  condition (`block_tensor_moments`).

Both write the canonical moments archive `moments_<case>.{scl,mat}.npz` — the
same `fsutils` schema the former symbolic method emits (key `moments`, native
shape `(N,)` for the scalar projection and `(N, d, d)` for the matrix one) — so
the MKCT driver can read either method unchanged.

## Files

| file | purpose |
|---|---|
| `scalar.yaml`    | scalar parameters (Omega, Delta, beta, lambd, scale, wD), `Nmax_Omega`, `depth`, `poly_coeffs` |
| `tensorial.yaml` | tensorial parameters (same keys) |
| `run_scl.py`     | **scalar block-sparse path**: `block_moments` → `moments_<case>.scl.npz` |
| `run_mat.py`     | **tensorial block-sparse path**: `block_tensor_moments` → `moments_<case>.mat.npz` |
| `run_scl_legacy.py` | legacy `jcp2025` sparse-dictionary scalar `poly_moments`, for comparison |
| `run_mat_legacy.py` | legacy `jcp2025` tensorial `poly_moments` (17's tree), for comparison |
| `check.py`       | compares the produced npz against `reference/moments.{scl,mat}.npz` |
| `reference/moments.{scl,mat}.npz` | validated 27-order reference (scalar from `99-production/00-spin_boson_linear`, tensorial from `17-matrix_mkct_formalism/main`) |
| `reference/moments.{scl,mat}.dat` | the original text reference the npz was converted from |

## Run

Scalar:
```bash
python run_scl.py    # -> moments_qhm.scl.npz   (default: Nmax = 22, case = qhm)
```

Tensorial:
```bash
python run_mat.py    # -> moments_qhm.mat.npz   (default: Nmax = 22, case = qhm)
```

Then compare the produced npz against the reference npz (`--projection
scl|mat|both`, default both):
```bash
python check.py      # PASS / FAIL  (expect ~1e-12 vs reference)
```

Optional:
```bash
python run_scl.py --nmax 6 --depth 12    # faster smoke test with a custom truncation
python run_scl.py --case qhm --dir ../output/moments/A-base_line
                                         # write straight into a MKCT prefix
```

The `run_scl_legacy.py` / `run_mat_legacy.py` comparison runners are kept from
the pre-merge layout (they still expect a sibling `run.py` and
`src_block_sparse`); the block-sparse runners and `check.py` are self-contained.

## Truncation and coupling (`scalar.yaml` / `tensorial.yaml`)

- **`depth`** — bath-string truncation `K_max`, the maximum total order of the
  retained normally ordered strings. Resolution order is
  `--depth` (CLI) → `params['depth']` → `deg*Nmax_Omega` (`deg = len(poly_coeffs)-1`).
- **`poly_coeffs`** — the coupling polynomial `H_SB = V (a0 + a1 q + a2 q^2 + ...)`
  in numpy order; `[1, 0]` is linear. A single application of the Liouvillian
  raises the string order by at most `deg`, so the first `Nmax_Omega` moments are
  exact once `K_max >= deg*Nmax_Omega` (which is the default when `depth` is
  omitted). For quadratic coupling, raise both accordingly, e.g. `[0.1, 1.0, 0.0]`
  with `depth >= 2*Nmax_Omega`.

## Output format

`moments_<case>.{scl,mat}.npz` (`fsutils.save_moments` / `load_moments`), key
`moments`, native shape `(N,)` (scalar) or `(N, d, d)` (tensorial; `d = 4` for
the matrix units). This matches the former symbolic moments, so `mkct.py` reads
it unchanged; `--dir` can point the output at `output/moments/<prefix>/`. Note
the demo's yaml defines its own model and scale, so writing into a project
prefix mixes conventions — the values are demo-only. The reference npz is the
same schema, converted from the validated `reference/moments.{scl,mat}.dat`.

The Liouvillian build and the bath expectation values show up as two tqdm bars
(`building block-sparse L`, `wick expectation values`). Results are cached under
`./cache/<param-hash>/` (joblib), keyed on the physics parameters.
