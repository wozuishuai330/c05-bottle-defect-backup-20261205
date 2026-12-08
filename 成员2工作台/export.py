"""导出与重新打开核对。

导出包（zip）内容：
    original.png   原图（用于重新打开时按坐标表重画框核对）
    overlay.png    原图 + 定位框和编号
    mask.png       预测掩膜，缺陷 255、正常 0，与原图同尺寸
    heatmap.png    伪彩色热图叠加
    regions.csv    区域表：id,x,y,w,h,area,cx,cy（原图像素，原点左上角）
    params.json    运行参数、判定、耗时、算法来源、IoU 等
"""
import io
import json
import zipfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from viz import blend, draw_boxes, heatmap_color

VERSION = "workbench-0.7"
CSV_COLS = ["id", "x", "y", "w", "h", "area", "cx", "cy"]


def regions_table(boxes):
    df = pd.DataFrame(boxes, columns=["id", "x", "y", "w", "h", "area"])
    df["cx"] = df["x"] + df["w"] // 2
    df["cy"] = df["y"] + df["h"] // 2
    return df[CSV_COLS]


def _png(img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def build_export(image, result, params, iou_value=None):
    """返回 zip 的字节内容。"""
    h, w = image.shape[:2]
    meta = {
        "工作台版本": VERSION,
        "导出时间": datetime.now().isoformat(timespec="seconds"),
        **params,
        "图像宽": w, "图像高": h,
        "判定": result["label"],
        "异常分数": round(float(result["score"]), 6),
        "区域数": len(result["boxes"]),
        "处理时间_ms": round(float(result["time_ms"]), 2),
        "单图IoU": None if iou_value is None else round(iou_value, 4),
        "坐标约定": "原图像素，原点左上角 (0,0)，x 向右，y 向下；框为 [x, x+w-1]×[y, y+h-1]",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("original.png", _png(image))
        z.writestr("overlay.png", _png(draw_boxes(image, result["boxes"])))
        z.writestr("mask.png", _png(result["mask"]))
        z.writestr("heatmap.png", _png(blend(image, heatmap_color(result["heatmap"]))))
        z.writestr("regions.csv", regions_table(result["boxes"]).to_csv(index=False))
        z.writestr("params.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return buf.getvalue()


def verify_export(data):
    """重新打开导出包并逐项核对。返回 (检查列表[(项目, 是否通过, 说明)], 内容字典)。"""
    checks = []
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return [("打开导出包", False, "不是有效的 zip 文件")], {}
    need = ["original.png", "overlay.png", "mask.png", "regions.csv", "params.json"]
    missing = [n for n in need if n not in z.namelist()]
    if missing:
        return [("文件齐全", False, f"缺少 {missing}")], {}
    checks.append(("文件齐全", True, "、".join(need)))

    read = lambda n, flag: cv2.imdecode(np.frombuffer(z.read(n), np.uint8), flag)
    original, overlay = read("original.png", cv2.IMREAD_COLOR), read("overlay.png", cv2.IMREAD_COLOR)
    mask = read("mask.png", cv2.IMREAD_GRAYSCALE)
    meta = json.loads(z.read("params.json").decode("utf-8"))
    df = pd.read_csv(io.BytesIO(z.read("regions.csv")))
    W, H = meta["图像宽"], meta["图像高"]

    sizes = {n: im.shape[:2] for n, im in [("原图", original), ("叠加图", overlay), ("掩膜", mask)]}
    ok = all(s == (H, W) for s in sizes.values())
    checks.append(("原图尺寸", ok, f"参数记录 {W}×{H}；" + "，".join(f"{k} {s[1]}×{s[0]}" for k, s in sizes.items())))

    ok = list(df["id"]) == list(range(1, len(df) + 1)) and len(df) == meta["区域数"]
    checks.append(("编号连续且与区域数一致", ok, f"CSV {len(df)} 行，参数记录 {meta['区域数']} 个区域"))

    inside = ((df.x >= 0) & (df.y >= 0) & (df.x + df.w <= W) & (df.y + df.h <= H)).all()
    has_px = all((mask[r.y:r.y + r.h, r.x:r.x + r.w] > 0).any() for r in df.itertuples())
    checks.append(("坐标在图内且框内确有掩膜像素", bool(inside and has_px), "逐框检查"))

    redraw = draw_boxes(original, df[["id", "x", "y", "w", "h", "area"]].to_dict("records"))
    diff = int(np.count_nonzero(np.any(redraw != overlay, axis=2)))
    checks.append(("按 CSV 坐标重画框与导出叠加图一致", diff == 0, f"不一致像素 {diff} 个"))
    return checks, {"meta": meta, "table": df, "overlay": overlay, "mask": mask}
