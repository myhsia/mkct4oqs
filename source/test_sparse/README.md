# block-sparse moments — reference data

The block-sparse moment driver is the top-level `../run.py` (mirroring
`../moments.py`).  It runs the four cases (quantum/classical x harmonic/
anharmonic, i.e. `qhm`/`qah`/`chm`/`cah`) for both projections from the configs
`../config/scalar.yaml` (scalar projection, `block_moments`) and
`../config/tensorial.yaml` (tensorial projection, `block_tensor_moments`),
writing `../output/moments/<prefix>/moments_<case>.{scl,mat}.npz` (the
canonical `fsutils` schema).  Validate with `../check.py`.

This directory holds the validated reference data used by `../check.py`:

| file | purpose |
|---|---|
| `reference/moments.scl.npz` | validated 27-order scalar (qhm) reference (from `99-production/00-spin_boson_linear`) |
| `reference/moments.mat.npz` | validated 27-order tensorial (qhm) reference (from `17-matrix_mkct_formalism/main`) |
| `reference/moments.{scl,mat}.dat` | the original text references the npz were converted from |

## Run (from `source/`)

```bash
python run.py                    # both prefixes, four cases each (Nmax = Pade_m + Pade_n + 2)
python check.py                  # qhm vs reference (first 22 validated orders)
python check.py --cross-check    # four cases vs symb_moments (nmax = 6)
```
