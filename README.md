# 基于高分辨率 RGB 图像的葡萄密集实例分割

基于高分辨率 RGB 图像的葡萄粒级实例分割实验项目。训练压缩优化模型以准确高效地完成 巨峰（`Kyoho`）、阳光玫瑰（`ShineMuscat`） 和 夏黑（`SummerBlack`） 三个不同品种的实例分割。

## 评价指标

核心评价指标：Mask mAP50-95 和 Seep CPU ONNX
可视化：固定 `test\Kyoho_10.jpg` 和 `test\SummerBlack_20.jpg` 和 `test\SummerBlack_18.jpg` 三张不同品种图片进行推理可视化对比

### 主题：葡萄实例分割模型优化（仅目前实验，还有未完成实验暂不展示；详细指标、配置信息见 `runs/`）

#### 评价指标

| ID  | 实验名称              | Mask mAP50-95（%） | Box mAP50-95（%） |
| --- | --------------------- | ------------------ | ----------------- |
| 01  | baseline              | 26.4               | 37.6              |
| 02  | baseline-tile         | 89.3（+62.9）      | 89.3（+51.7）     |
| 03  | baseline-tile-tune    | 91.1（+1.8）       | 90.6（+1.3）      |
| 04  | baseline-tile-tune-kd | 91.3（+0.2）       | 90.6（+0.0）      |

## 环境准备与目录结构

### 依赖库安装

| 依赖库        | 版本         |
| ------------- | ------------ |
| Python        | 3.10         |
| PyTorch       | 2.11.0+cu128 |
| torchvision   | 0.26.0+cu128 |
| Opencv-python | 5.0.0.93     |
| Ultralytics   | 8.4.215      |
| TensorBoard   | 2.21.0       |
| LabelMe       | 6.3.1        |
| Torch-Pruning | 1.6.1        |
| ONNX          | 1.23.2       |
| ONNX Runtime  | 1.23.2       |

安装 Poetry 2.x 后，在项目根目录执行以下命令。已有 Python 3.10 项目环境时，可以直接激活该环境。Poetry 从 PyTorch 的 CUDA 12.8 源获取 PyTorch 和 torchvision，其余依赖使用 PyPI。

```powershell
conda create -n image-seg-yolo python=3.10
conda activate image-seg-yolo
poetry install
```

### 准备数据和权重

将葡萄数据集放到 `assets/data/grapes/`，按 `images/{train,val,test}` 和 `labels/{train,val,test}` 组织。将训练配置需要的预训练权重放到 `assets/weights/`。

训练、蒸馏、调优和 benchmark 配置中的本地模型、权重和数据配置路径以项目根目录为基准。数据集 YAML 中的 `train`、`val`、`test` 路径以该 YAML 所在目录为基准。

`assets/` 和 `runs/` 由 Git 忽略。克隆后要先准备数据和权重。运行默认 benchmark 前，先生成配置指定的 `best.pt`，或将配置中的 `model` 改为已有权重。

### 最小目录结构

```text
├── assets/                                          # 资产层
│   ├── data/<数据集名称>/                            # 数据库
│   │   ├── images/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── labels/
│   │       ├── train/
│   │       ├── val/
│   │       └── test/
│   │
│   ├── weights/                                     # 预训练权重库
│   │   └── yolo26s-seg.pt
│   │
│   └── exps/                                        # 实验库
│       └── segment/
│           └── <主题名称>/
│               └── <实验ID>_<实验名称>/
│
├── cfgs/                                            # 配置层
│   ├── dataset/                                     # 数据集配置
│   │   ├── default.yaml
│   │   └── <数据集ID>_<数据集名称>.yaml
│   │
│   ├── distill/                                     # 模型蒸馏配置
│   │   ├── default.yaml
│   │   └── <实验ID>_<实验名称>.yaml
│   │
│   ├── fine_tuning/                                 # 模型微调配置
│   │   ├── default.yaml
│   │   └── <实验ID>_<实验名称>.yaml
│   │
│   ├── hyparamers_tune/                             # 超参数调优配置
│   │   ├── default.yaml
│   │   └── <实验ID>_<实验名称>.yaml
│   │
│   └── prune/                                       # 模型剪枝配置
│       ├── default.yaml
│       └── <实验ID>_<实验名称>.yaml
│
├── runs/                                            # 产出层
│   └── segment/
│       └── <主题名称>/
│           └── <实验ID>_<实验名称>/
│
├── scripts/                                         # 执行层
│   ├── benckmark.py
│   ├── distill.py
│   ├── fine_tuning.py
│   ├── hyparamers_tune.py
│   └── prune.py
│
├── src/                                             # 逻辑层
│   ├── __init__.py
│   ├── benchmark.py
│   ├── distill.py
│   ├── fine_tuning.py
│   ├── hyparamers_tune.py
│   └── prune.py
│
├── benchmarks.log
├── .gitignore
├── pyproject.toml
└── README.md
```

| 目录                   | 层级   | 职责               | 内容                                       |
| ---------------------- | ------ | ------------------ | ------------------------------------------ |
| [`assets/`](assets/)   | 资产层 | 项目资产持久化存储 | 原始数据、预训练权重文件                   |
| [`scripts/`](scripts/) | 执行层 | 命令行入口         | 知识蒸馏、微调、超参数调优、剪枝、基准测试 |
| [`src/`](src/)         | 逻辑层 | 逻辑实现           | 知识蒸馏、微调、超参数调优、剪枝、基准测试 |
| [`cfgs/`](cfgs/)       | 配置层 | 具体实验配置       | 知识蒸馏、微调、超参数调优、剪枝、基准测试 |
| [`runs/`](runs/)       | 产出层 | 临时存储实验产出   | 模型训练、超参数优化、模型压缩、...        |

## 实验运行示例

### 微调

```powershell
python scripts/fine_tuning.py --cfgs cfgs/fine_tuning/default.yaml
```

### 超参数调优

```powershell
python scripts/hyparamers_tune.py --cfgs cfgs/hyparamers_tune/default.yaml
```

### 知识蒸馏

#### 有教师模型权重

```powershell
python scripts/distill.py --cfgs cfgs/distill/default.yaml
```

#### 无教师模型权重

Step-1: 微调训练教师模型

```powershell
python scripts/fine_tuning.py --cfgs cfgs/fine_tuning/teacher-grapes.yaml
```

Step-2: 配置教师权重，进行知识蒸馏

```powershell
python scripts/distill.py --cfgs cfgs/distill/default.yaml
```

### 基准测试

```powershell
python scripts/benckmark.py --cfgs cfgs/benchmark/default.yaml
```
