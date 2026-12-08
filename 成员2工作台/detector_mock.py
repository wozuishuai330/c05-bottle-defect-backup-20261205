"""占位检测函数（同学2 开发界面用，等同学1交付后替换）。

接口约定（分工报告表4）：
    detect(image, method, thr_scale, min_area) -> dict
输入
    image     : 原图，numpy 数组，BGR，形状 (H, W, 3)
    method    : "传统差分" 或 "深度特征"
    thr_scale : 阈值倍率，1.0 = 用校准得到的默认阈值
    min_area  : 最小缺损面积，单位是原图像素
输出（字典）
    label     : "缺陷" 或 "正常"
    score     : 整图异常分数（热图最大值）
    heatmap   : 和原图同尺寸的 float32 热图，越大越异常
    mask      : 和原图同尺寸的 uint8 掩膜，缺陷=255，正常=0
    boxes     : [{"id", "x", "y", "w", "h", "area"}]，原图坐标，左上角为 (0, 0)
    time_ms   : 从拿到原图到产生结果的耗时（毫秒）
"""
import time
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "数据" / "MVTec_AD" / "bottle"
_TEMPLATE = None  # 正常模板，第一次调用时生成，之后复用
METHODS = ["传统差分", "深度特征"]
METHOD_MAP = {"传统差分": "trad", "深度特征": "deep"}
DEFAULT_AREA = 200


def _get_template(n=30):
    """取前 n 张正常训练图的平均灰度，作为"正常瓶口长什么样"的模板。"""
    global _TEMPLATE
    if _TEMPLATE is None:
        files = sorted((DATA / "train" / "good").glob("*.png"))[:n]
        grays = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE).astype(np.float32) for f in files]
        _TEMPLATE = np.mean(grays, axis=0)
    return _TEMPLATE


def mask_to_boxes(mask, min_area):
    """在掩膜里找连通区域，去掉太小的，返回剩下的掩膜和框列表。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    boxes = []
    for i in range(1, n):  # 0 号是背景
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        keep[labels == i] = 255
        boxes.append({"id": len(boxes) + 1, "x": int(x), "y": int(y),
                      "w": int(w), "h": int(h), "area": int(area)})
    return keep, boxes


def detect(image, method="传统差分", thr_scale=1.0, min_area=200):
    t0 = time.perf_counter()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tpl = _get_template()
    if tpl.shape != gray.shape:  # 尺寸不同就把模板缩放到原图大小
        tpl = cv2.resize(tpl, (gray.shape[1], gray.shape[0]))

    diff = np.abs(gray - tpl)                       # 和正常模板差多少
    ksize = 9 if method == "传统差分" else 21        # 占位：两种"方法"只是平滑程度不同
    heatmap = cv2.GaussianBlur(diff, (ksize, ksize), 0) / 255.0

    base_thr = 0.25                                 # 占位默认阈值，真实值由同学1用校准集定
    mask = (heatmap > base_thr * thr_scale).astype(np.uint8) * 255
    mask, boxes = mask_to_boxes(mask, min_area)

    return {
        "label": "缺陷" if boxes else "正常",
        "score": float(heatmap.max()),
        "heatmap": heatmap.astype(np.float32),
        "mask": mask,
        "boxes": boxes,
        "time_ms": (time.perf_counter() - t0) * 1000,
    }
