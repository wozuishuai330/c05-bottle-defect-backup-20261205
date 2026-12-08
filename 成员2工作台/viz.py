"""可视化工具：画定位框和编号、局部放大、热图、掩膜与标注叠加、单图 IoU。
界面显示和导出共用这里的函数，保证两边画出来的一样。"""
import cv2
import numpy as np

BOX_COLOR = (0, 0, 255)      # BGR：红色，定位框
HIGHLIGHT = (0, 255, 255)    # 黄色，当前放大的框
GT_COLOR = (0, 255, 0)       # 绿色，人工标注轮廓


def draw_boxes(image, boxes, highlight=None):
    """在原图副本上画框和编号；highlight 为选中的编号，画成黄色加粗。坐标都是原图像素。"""
    out = image.copy()
    h, w = out.shape[:2]
    t = max(2, round(min(h, w) / 300))  # 线宽随图像大小变化，900 像素的图线宽 3
    for b in boxes:
        color, th = (HIGHLIGHT, t + 2) if b["id"] == highlight else (BOX_COLOR, t)
        x, y, bw, bh = b["x"], b["y"], b["w"], b["h"]
        cv2.rectangle(out, (x, y), (x + bw - 1, y + bh - 1), color, th)
        ty = y - 6 if y > 30 else y + 28  # 编号写在框外左上角；太靠上就写进框里
        cv2.putText(out, str(b["id"]), (x, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    t * 0.4, color, th, cv2.LINE_AA)
    return out


def crop_zoom(image, box, pad=40, size=360):
    """以框为中心向外多取 pad 像素裁剪，放大到边长 size。返回 (放大图, 裁剪范围)。"""
    h, w = image.shape[:2]
    x0, y0 = max(0, box["x"] - pad), max(0, box["y"] - pad)
    x1, y1 = min(w, box["x"] + box["w"] + pad), min(h, box["y"] + box["h"] + pad)
    crop = image[y0:y1, x0:x1]
    scale = size / max(crop.shape[:2])
    zoom = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    # 放大后再画细框：框坐标先减裁剪起点，再乘缩放倍数
    p0 = (round((box["x"] - x0) * scale), round((box["y"] - y0) * scale))
    p1 = (round((box["x"] + box["w"] - x0) * scale) - 1, round((box["y"] + box["h"] - y0) * scale) - 1)
    cv2.rectangle(zoom, p0, p1, HIGHLIGHT, 2)
    return zoom, (x0, y0, x1, y1)


def heatmap_color(heatmap):
    """热图转伪彩色（蓝=低，红=高）。按本图最小、最大值拉伸，只看相对高低。"""
    hm = heatmap.astype(np.float32)
    lo, hi = float(hm.min()), float(hm.max())
    norm = np.zeros_like(hm) if hi - lo < 1e-12 else (hm - lo) / (hi - lo)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)


def blend(image, layer, alpha=0.5):
    return cv2.addWeighted(image, 1 - alpha, layer, alpha, 0)


def overlay_mask_gt(image, mask, gt=None):
    """预测掩膜涂成半透明红色；有人工标注时再画绿色轮廓。"""
    out = image.copy()
    red = out.copy()
    red[mask > 0] = BOX_COLOR
    out = blend(out, red, 0.45)
    if gt is not None:
        contours, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, GT_COLOR, max(2, round(min(image.shape[:2]) / 300)))
    return out


def iou(mask, gt):
    """单图定位 IoU = 交集面积 / 并集面积。标注里没有缺陷像素时返回 None（不计算）。"""
    p, g = mask > 0, gt > 0
    if not g.any():
        return None
    return float((p & g).sum() / (p | g).sum())
