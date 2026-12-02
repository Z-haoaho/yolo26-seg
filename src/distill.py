from pathlib import Path

from ultralytics import YOLO
from ultralytics.cfg import cfg2dict

from src.config import resolve_config_paths


def feature_distill(config_path: Path) -> None:
    """特征蒸馏

    通过 YAML 配置文件控制特征蒸馏

    Args:
        config_path: YAML 配置文件路径
    """

    config = resolve_config_paths(cfg2dict(config_path))
    model = YOLO(config.pop("model"))
    model.train(**config)
