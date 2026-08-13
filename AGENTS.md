# Guard Rules

The following directories, files, and patterns MUST NOT be read or accessed under any circumstances:

- `.github/`
- `.gitignore`
- `*.log`
- `.git/`
- `**/__pycache__/`
- `**/output/`
- `**/00-example_thirdparty/`
- `**/*_legacy/`

Additionally, `./bibliography/` and all its subdirectories except for `./bibliography/aurora_minimal/` must NOT be read or accessed:

- `bibliography/` (deny all)
- `bibliography/aurora_minimal/` (allow — this is the sole exception)

Additionally, `./output/` and all its subdirectories except for `./output/data/` must NOT be read or accessed:

- `output/` (deny all)
- `output/data/` (allow — this is the sole exception)

Additionally, `./context/` and all its subdirectories except for `./context/drafts/` must NOT be read or accessed:

- `context/` (deny all)
- `context/drafts/` (allow — this is the sole exception)

Any tool that reads files (`read`, `glob`, `grep`, `bash` with file-reading commands) must respect these restrictions.
