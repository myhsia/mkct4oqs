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
