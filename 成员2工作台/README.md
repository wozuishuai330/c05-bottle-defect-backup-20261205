# C05 瓶口缺陷检测　成员 2 工作台与定位

Streamlit 网页工作台。导入俯视瓶口图，切换三种方法、调阈值倍率和最小面积，查看判定、定位框编号、局部放大、热图和掩膜；导入人工标注后显示单图 IoU；导出结果 ZIP，并可在“核对导出结果”页重新打开、逐项核对。检测直接调用成员 1 的 `Detector.detect`，不改算法。

## 启动

保持 `成员2工作台`、`成员1算法`、`数据` 三个文件夹并列。

Windows 双击本目录的 `启动工作台.cmd`，浏览器打开 http://localhost:8501 。缺依赖时在本目录建立 64 位 Python 3.11 虚拟环境：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux：

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

`成员1算法` 不在并列位置时，设环境变量 `C05_MEMBER1_DIR` 指向它。

## 先用一张图核对

1. 导入 `数据/MVTec_AD/bottle/test/broken_small/000.png`，人工标注掩膜选 `ground_truth/broken_small/000_mask.png`。
2. 阈值倍率 1.0、最小面积 160，依次选三种方法点“运行检测”。单图 IoU 应为 0.103、0.397、0.420，与成员 1 README 一致。
3. 最小面积改为 800 再运行，传统差分判为正常，另两种仍报缺陷。
4. 点“导出检测结果”，到“核对导出结果”页导入该 ZIP，五项核对应全部通过。

## 与成员 1 接口的对应

`detector_real.py` 只做格式转换：BGR→RGB；`good/defect`→正常/缺陷；`width/height/area_px`→`w/h/area`；`milliseconds`→`time_ms`。

| 界面名称 | 成员 1 方法名 |
|---|---|
| 传统差分（灰度+Sobel） | `traditional` |
| 深度特征（冻结 ResNet-18） | `resnet18` |
| 瓶口配准与环带检测（ResNet-18） | `rim_resnet18` |

`detect_entry.run_detection` 是界面与批量脚本共用的入口，并检查返回值：热图、掩膜须与原图同尺寸，框不越界。找不到 `成员1算法` 或缺 torch 时改用 `detector_mock.py` 占位算法，界面黄条写明原因，此时结果不作数。

## 界面功能（任务书表 3）

| 功能 | 位置 |
|---|---|
| 导入图像，坏图说明原因 | 侧边栏“本地导入” |
| 原图 / 热图 / 掩膜 / 标注叠加切换 | 检测页“显示” |
| 切换方法 | 侧边栏“检测方法” |
| 两个参数 | 阈值倍率、最小缺损面积；改参未重跑会提示 |
| 判定、定位框编号、局部放大、处理时间、单图 IoU | 检测页；标注尺寸与原图不符时提示并忽略 |
| 导出并重新打开 | “导出检测结果”得到 ZIP；“核对导出结果”页逐项核对尺寸、编号、坐标，并按 CSV 重画框与叠加图逐像素比对 |

导出 ZIP：`original.png`、`overlay.png`、`mask.png`、`heatmap.png`、`regions.csv`（id,x,y,w,h,area,cx,cy，原图像素，左上角为 (0,0)）、`params.json`。

`测试用例/` 含两张坏图和一个类型不对的文件，供输入校验。

## 文件

| 文件 | 作用 |
|---|---|
| `app.py` | 界面 |
| `detect_entry.py` | 统一检测入口与返回值检查 |
| `detector_real.py` | 成员 1 算法适配 |
| `detector_mock.py` | 占位算法（仅联调） |
| `viz.py` | 画框、局部放大、热图、标注叠加、IoU |
| `export.py` | 导出与重新打开核对 |

本机验证环境：Python 3.11、Streamlit 1.67.0、OpenCV 5.1.0、NumPy 2.4.6、PyTorch 2.9.0、Torchvision 0.24.0（macOS，CPU）。代码由 AI 辅助编写，本人运行核对。
