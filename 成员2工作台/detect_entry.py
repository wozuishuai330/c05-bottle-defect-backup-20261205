"""检测统一入口：界面和批量实验都从这里调用，保证两边用的是同一个函数。

detector_real.py 把同学1（成员1算法）的 Detector 转成工作台接口；加载失败（找不到目录、缺 torch）
时改用 detector_mock.py 占位算法，并在界面上写明原因。
"""
import numpy as np

try:
    import detector_real as _impl
    SOURCE = f"同学1 算法（{_impl.VERSION}，目录 {_impl.MEMBER1_DIR.name}）"
    IS_MOCK, FALLBACK_REASON = False, ""
except (ImportError, FileNotFoundError) as e:
    # 没有 detector_real.py、找不到同学1目录或缺依赖（如 torch）时改用占位算法，并在界面上写明原因
    import detector_mock as _impl
    SOURCE = "占位算法（detector_mock.py，仅供界面联调，结果不作数）"
    IS_MOCK = True
    FALLBACK_REASON = "" if getattr(e, "name", None) == "detector_real" else f"未能加载真实算法：{e}"

_detect = _impl.detect
METHODS = list(getattr(_impl, "METHODS", ["传统差分", "深度特征"]))
DEFAULT_AREA = int(getattr(_impl, "DEFAULT_AREA", 200))
METHOD_TAG = {m: getattr(_impl, "METHOD_MAP", {}).get(m, f"m{i + 1}") for i, m in enumerate(METHODS)}
BOX_KEYS = {"id", "x", "y", "w", "h", "area"}


def run_detection(image, method, thr_scale, min_area):
    """调用检测函数，并检查返回值是否符合接口约定；不符合时抛出写明原因的错误。"""
    r = _detect(image, method, float(thr_scale), int(min_area))
    h, w = image.shape[:2]
    problems = []
    for k in ("label", "score", "heatmap", "mask", "boxes", "time_ms"):
        if k not in r:
            problems.append(f"缺少字段 {k}")
    if not problems:
        if r["heatmap"].shape[:2] != (h, w):
            problems.append(f"热图尺寸 {r['heatmap'].shape[:2]} 与原图 {(h, w)} 不同")
        if r["mask"].shape[:2] != (h, w):
            problems.append(f"掩膜尺寸 {r['mask'].shape[:2]} 与原图 {(h, w)} 不同")
        for b in r["boxes"]:
            if not BOX_KEYS <= set(b):
                problems.append(f"框缺少字段：{BOX_KEYS - set(b)}")
                break
            if b["x"] < 0 or b["y"] < 0 or b["x"] + b["w"] > w or b["y"] + b["h"] > h:
                problems.append(f"框 {b['id']} 超出原图范围")
    if problems:
        raise ValueError("检测函数返回值不符合接口约定：" + "；".join(problems))
    r["mask"] = np.where(r["mask"] > 0, 255, 0).astype(np.uint8)  # 统一成 0/255
    return r
