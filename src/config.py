from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_config_paths(config: dict) -> dict:
    """Resolve local asset paths against the project root and keep Ultralytics aliases."""
    for key in ("model", "data", "distill_model"):
        value = config.get(key)
        if not isinstance(value, str) or not value or "://" in value:
            continue
        path = Path(value).expanduser()
        project_path = PROJECT_ROOT / path
        if path.is_absolute() or path.parent != Path(".") or project_path.exists():
            config[key] = str(project_path)
    return config
