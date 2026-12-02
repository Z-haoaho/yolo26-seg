from pathlib import Path

from ultralytics import YOLO
from ultralytics.cfg import cfg2dict

from src.config import resolve_config_paths


def fine_tuning(config_path: Path) -> None:
    """微调训练

    通过 YAML 配置文件控制微调训练

    Args:
        config_path: YAML 配置文件路径
    """

    config = resolve_config_paths(cfg2dict(config_path))
    model = YOLO(config.pop("model"))
    model.train(**config)
