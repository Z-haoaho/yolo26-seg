import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="知识蒸馏")
    parser.add_argument("--cfgs", required=True, type=Path, help="知识蒸馏配置文件路径")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.cfgs
    if not config_path.is_file():
        parser.error(f"找不到知识蒸馏配置文件：{config_path}")

    sys.path.insert(0, str(PROJECT_ROOT))
    from src.distill import feature_distill

    feature_distill(config_path)


if __name__ == "__main__":
    main()
