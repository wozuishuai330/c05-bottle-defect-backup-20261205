"""C05 瓶口缺陷检测工作台（同学2）。启动：streamlit run app.py"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from detect_entry import DEFAULT_AREA, FALLBACK_REASON, IS_MOCK, METHOD_TAG, METHODS, SOURCE, run_detection
from export import VERSION, build_export, regions_table, verify_export
from viz import blend, crop_zoom, draw_boxes, heatmap_color, iou, overlay_mask_gt

st.set_page_config(page_title="瓶口缺陷检测工作台", layout="wide")
st.title("瓶口缺陷检测工作台")
to_rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)  # OpenCV 是 BGR，网页显示要 RGB

# ---------- 侧边栏 ----------
st.sidebar.caption(f"算法来源：{SOURCE}")
uploaded = st.sidebar.file_uploader("本地导入瓶口图像", type=["png", "jpg", "jpeg", "bmp"])
gt_file = st.sidebar.file_uploader("人工标注掩膜（可选，用于叠加核对和 IoU）", type=["png", "bmp"])
method = st.sidebar.radio("检测方法", METHODS)
thr_scale = st.sidebar.slider("阈值倍率", 0.5, 3.0, 1.0, 0.1,
                              help="1.0 为校准默认阈值；调大则更严格，报警更少")
min_area = st.sidebar.number_input("最小缺损面积（原图像素）", 1, 200000, DEFAULT_AREA, 10,
                                   help="面积小于此值的候选区域被丢弃")
run = st.sidebar.button("运行检测", type="primary")
st.sidebar.caption(f"工作台版本 {VERSION}")

tab_detect, tab_verify = st.tabs(["检测", "核对导出结果"])

# ---------- 核对导出结果 ----------
with tab_verify:
    st.write("导入本工作台导出的 zip，核对原图尺寸、编号和坐标是否一致。")
    pkg = st.file_uploader("导出包（.zip）", type=["zip"], key="pkg")
    if pkg is not None:
        checks, content = verify_export(pkg.getvalue())
        for name, ok, note in checks:
            (st.success if ok else st.error)(f"{'通过' if ok else '不通过'}｜{name}：{note}")
        if content:
            c1, c2 = st.columns(2)
            c1.image(to_rgb(content["overlay"]), caption="导出的叠加图", width="stretch")
            c2.image(content["mask"], caption="导出的掩膜", width="stretch")
            st.dataframe(content["table"], hide_index=True, width="stretch")
            st.json(content["meta"])

# ---------- 检测 ----------
with tab_detect:
    if IS_MOCK:
        st.warning("当前使用占位算法，只用于界面联调，结果不作数。" + (f"原因：{FALLBACK_REASON}" if FALLBACK_REASON else ""))
    if uploaded is None:
        st.info("请在左侧导入一张俯视瓶口图像（PNG、JPG 或 BMP）。")
        st.stop()

    raw = uploaded.getvalue()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)  # 解码失败返回 None
    if image is None:
        st.error(f"无法读取「{uploaded.name}」：文件可能已损坏，或不是有效的图像。请换一张图。")
        st.stop()
    h, w = image.shape[:2]
    st.caption(f"文件：{uploaded.name}　尺寸：{w}×{h} 像素")

    # 人工标注：尺寸必须与原图一致，否则不使用
    gt = None
    if gt_file is not None:
        g = cv2.imdecode(np.frombuffer(gt_file.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            st.error(f"标注「{gt_file.name}」无法读取，已忽略。")
        elif g.shape[:2] != (h, w):
            st.error(f"标注尺寸 {g.shape[1]}×{g.shape[0]} 与原图 {w}×{h} 不符，已忽略。请确认标注与图像对应。")
        else:
            gt = g

    # 文件内容指纹：不同文件夹里可能都有 000.png，只比文件名会认错图
    img_id = hashlib.md5(raw).hexdigest()
    params = {"文件": uploaded.name, "文件MD5": img_id, "方法": method,
              "阈值倍率": float(thr_scale), "最小面积": int(min_area), "算法来源": SOURCE}

    if run:
        try:
            with st.spinner("检测中…（首次运行要加载模型，约需几秒）"):
                st.session_state["result"] = run_detection(image, method, thr_scale, min_area)
            st.session_state["params"] = params
        except Exception as e:  # 算法出错时在界面上说明，而不是整页崩溃
            st.error(f"检测失败：{e}")
            st.stop()

    result, used = st.session_state.get("result"), st.session_state.get("params")
    if result is None or used["文件MD5"] != img_id:
        st.image(to_rgb(image), caption="原图", width=520)
        st.info("设置好方法和参数后，点击左侧「运行检测」。")
        st.stop()
    if used != params:
        st.warning("参数已改动，当前显示的是上一次的结果，请重新点击「运行检测」。")

    boxes = result["boxes"]
    iou_value = iou(result["mask"], gt) if gt is not None else None

    # 指标
    m = st.columns(5)
    m[0].metric("判定", result["label"])
    m[1].metric("异常分数", f"{result['score']:.3f}")
    m[2].metric("缺陷区域数", len(boxes))
    m[3].metric("处理时间", f"{result['time_ms']:.0f} ms")
    if gt is None:
        m[4].metric("单图 IoU", "无标注")
    elif iou_value is None:
        m[4].metric("单图 IoU", "标注无缺陷")
    else:
        m[4].metric("单图 IoU", f"{iou_value:.3f}")
    st.caption(f"本次参数：方法={used['方法']}，阈值倍率={used['阈值倍率']}，"
               f"最小面积={used['最小面积']} 像素；{used['算法来源']}")

    # 视图切换 + 局部放大
    views = ["原图 + 定位框", "异常热图", "预测掩膜", "原图"]
    if gt is not None:
        views.insert(1, "掩膜与人工标注叠加")
    left, right = st.columns([3, 2])
    view = left.radio("显示", views, horizontal=True)
    pick = right.selectbox("局部放大：区域编号", [b["id"] for b in boxes]) if boxes else None

    if view == "原图 + 定位框":
        shown, cap = draw_boxes(image, boxes, highlight=pick), "红框为定位区域，黄色为当前放大的区域"
    elif view == "掩膜与人工标注叠加":
        shown, cap = overlay_mask_gt(image, result["mask"], gt), "红色为预测掩膜，绿色轮廓为人工标注"
    elif view == "异常热图":
        shown, cap = blend(image, heatmap_color(result["heatmap"])), "蓝→红表示异常程度由低到高（按本图拉伸）"
    elif view == "预测掩膜":
        shown, cap = cv2.cvtColor(result["mask"], cv2.COLOR_GRAY2BGR), "白色为缺陷候选"
    else:
        shown, cap = image, "原图"
    left.image(to_rgb(shown), caption=cap, width="stretch")

    if boxes:
        box = next(b for b in boxes if b["id"] == pick)
        zoom, (x0, y0, x1, y1) = crop_zoom(image, box)
        right.image(to_rgb(zoom), caption=f"区域 {pick}：原图范围 x {x0}–{x1}，y {y0}–{y1}")
    else:
        right.info("未检出面积达到下限的缺陷区域。")

    # 坐标表
    st.subheader("定位区域（原图像素，原点左上角，x 向右、y 向下）")
    table = regions_table(boxes).rename(columns={
        "id": "编号", "x": "左上x", "y": "左上y", "w": "宽", "h": "高",
        "area": "面积(像素)", "cx": "中心x", "cy": "中心y"})
    st.dataframe(table, hide_index=True, width="stretch")

    # 导出
    stem = Path(uploaded.name).stem
    tag = METHOD_TAG.get(used["方法"], "det")
    st.download_button("导出检测结果（叠加图、掩膜、热图、区域 CSV、运行参数）",
                       build_export(image, result, used, iou_value),
                       file_name=f"{stem}_{tag}_result.zip", mime="application/zip")
