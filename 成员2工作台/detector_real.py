"""把同学1（成员1算法）的 Detector 接到工作台的统一接口上。

同学1 的接口：Detector.load() 一次，然后 model.detect(rgb, method, threshold_scale, min_area)，
图像按 RGB 传入，返回 Detection 对象（label=good/defect，boxes 用 width/height/area_px，耗时 milliseconds）。
工作台约定：BGR 传入，返回字典（label=缺陷/正常，boxes 用 w/h/area，耗时 time_ms）。这里只做转换，不改算法。

成员1算法 目录依次查找 ../成员1算法、../00_队友备份/解压/成员1算法；也可用环境变量 C05_MEMBER1_DIR 指定。
"""
import os
import sys
from pathlib import Path

import cv2

_HERE = Path(__file__).resolve().parent
_CANDIDATES = [Path(os.environ["C05_MEMBER1_DIR"])] if "C05_MEMBER1_DIR" in os.environ else [
    _HERE.parent / "成员1算法",                          # 队友目录：代码/ 与 成员1算法/ 并列
    _HERE.parent / "00_队友备份" / "解压" / "成员1算法",  # 本机：备份解压位置
]
MEMBER1_DIR = next((d for d in _CANDIDATES if (d / "detector.py").exists()), None)
if MEMBER1_DIR is None:
    raise FileNotFoundError("找不到同学1的 detector.py，已查找：" + "；".join(map(str, _CANDIDATES))
                            + "。可用环境变量 C05_MEMBER1_DIR 指定")
sys.path.insert(0, str(MEMBER1_DIR))

import detector as _m1  # noqa: E402  同学1 的模块

# 界面显示名 → 同学1 的方法名。前两项是任务书要求的传统 / 学习型对照，第三项是同学1 的默认主方法
METHOD_MAP = {
    "传统差分（灰度+Sobel）": "traditional",
    "深度特征（冻结 ResNet-18）": "resnet18",
    "瓶口配准与环带检测（ResNet-18）": _m1.RIM_METHOD,
}
METHODS = list(METHOD_MAP)
DEFAULT_AREA = _m1.DEFAULT_AREA
VERSION = _m1.ALGORITHM_VERSION

_model = None


def _load():
    global _model
    if _model is None:  # 模型只加载一次；Streamlit 每次重跑脚本时模块不会重新导入
        _model = _m1.Detector.load()
    return _model


def detect(image, method, thr_scale=1.0, min_area=DEFAULT_AREA):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    r = _load().detect(rgb, METHOD_MAP[method], float(thr_scale), int(min_area))
    boxes = [{"id": b["id"], "x": b["x"], "y": b["y"], "w": b["width"], "h": b["height"],
              "area": b["area_px"]} for b in r.boxes]
    return {
        "label": "缺陷" if r.label == "defect" else "正常",
        "score": float(r.score),
        "heatmap": r.heatmap,
        "mask": r.mask,
        "boxes": boxes,
        "time_ms": float(r.milliseconds),
        "threshold": float(r.threshold),
        "algorithm_version": r.algorithm_version,
    }
