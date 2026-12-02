from pathlib import Path

from ultralytics import YOLO
from ultralytics.cfg import cfg2dict

from src.config import PROJECT_ROOT, resolve_config_paths


def hyparamers_tune(config_path: Path) -> None:
    """超参数调优

    通过 YAML 配置文件控制超参数调优

    Args:
        config_path: YAML 配置文件路径
    """

    config = cfg2dict(config_path)
    train_cfg_path = PROJECT_ROOT / config["train_cfg"]

    train_args = cfg2dict(train_cfg_path)
    train_args.update(config.get("overrides", {}))
    resolve_config_paths(train_args)

    model = YOLO(train_args.pop("model"))
    model.tune(
        use_ray=False,
        iterations=config["iterations"],
        space=config["space"],
        **train_args,
    )
