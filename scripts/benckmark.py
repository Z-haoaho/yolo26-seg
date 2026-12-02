import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="模型基准测试")
    parser.add_argument("--cfgs", required=True, type=Path, help="基准测试配置文件路径")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.cfgs
    if not config_path.is_file():
        parser.error(f"找不到基准测试配置文件：{config_path}")

    sys.path.insert(0, str(PROJECT_ROOT))
    from ultralytics.cfg import cfg2dict

    from src.benchmark import benchmark
    from src.config import resolve_config_paths

    config = cfg2dict(config_path)
    for key in ("model", "data"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            parser.error(f"请在基准测试配置中填写 {key}：{config_path}")

    benchmark(**resolve_config_paths(config))


if __name__ == "__main__":
    main()
