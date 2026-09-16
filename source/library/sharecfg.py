import copy, os, yaml


def _apply_relative(value, base):
    if not isinstance(value, str) or base is None:
        return value
    s = value.strip()
    if len(s) < 2 or s[0] not in "*/+-":
        return value
    try:
        factor = float(s[1:])
    except ValueError:
        return value
    if s[0] == "*":
        return base * factor
    if s[0] == "/":
        return base / factor
    if s[0] == "+":
        return base + factor
    return base - factor


def _merge(base, override):
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = _apply_relative(value, merged.get(key))
    return merged


def load_config(prefix: str, config_dir: str = "./config"):
    with open(os.path.join(config_dir, prefix + ".yaml"), "r") as f:
        override = yaml.safe_load(f)
    base_name = override.pop("base", None)
    if base_name is None:
        return override
    base_name = os.path.splitext(str(base_name))[0]
    with open(os.path.join(config_dir, base_name + ".yaml"), "r") as f:
        params = yaml.safe_load(f)
    return _merge(params, override)


def parse_xlims(raw_xlims, reorder: bool = True):
    """Normalize YAML ``xlims`` into ``[[x_lo, x_hi], x_step, ...]``.

    When ``reorder`` is true and two windows are given, the two groups are
    swapped so that ``xlims[0]`` is the larger (later) window, i.e.
    ``xlims[0][1]`` is the maximum time (used for the calculation range).
    """
    xlims = [tuple(x) if isinstance(x, list) else x for x in raw_xlims]
    if reorder and len(xlims) == 4:
        xlims = [xlims[2], xlims[3], xlims[0], xlims[1]]
    return xlims
