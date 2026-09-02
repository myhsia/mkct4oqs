# Guard Rules

The following directories, files, and patterns MUST NOT be read or accessed under any circumstances:

- `.github/`
- `*.log`
- `.git/`
- `**/__pycache__/`
- `**/*_legacy/`

Additionally, `./output/` and all its subdirectories except for `./output/data/` and `./output/moments/` must NOT be read or accessed:

- `output/` (deny all)
- `output/data/` (allow — this is one exception)
- `output/moments/` (allow — this is another exception)

Any tool that reads files (`read`, `glob`, `grep`, `bash` with file-reading commands) must respect these restrictions.

## Environment

1. A conda virtual environment `mkct` has been created with the packages in `./source/requirements.txt` installed.