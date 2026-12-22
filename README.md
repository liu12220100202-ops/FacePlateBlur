# 人脸与车牌自动打码工具 · Face & Plate Anonymizer

本地离线运行的视频自动隐私打码工具（面向 Premiere Pro / 剪映 / Vlog 街拍预处理），纯 ONNX 推理，无需 GPU，无需安装 PyTorch 或 Ultralytics。

## 核心功能

1. **多人脸柔和模糊 / 马赛克**（OpenCV YuNet `face_detection_yunet_2023mar.onnx`）
   - 实时逐帧预览，绿框标记待打码人脸
   - 支持**顶部忽略线 `min-y`**（直接在预览画面拖动黄线跳过天空/屋顶误检）与最小尺寸过滤
2. **人脸 + 车牌同时打码**（YOLOv8n ONNX `license_plate_yolov8n.onnx`，思路参考 [`varungupta31/dashcam_anonymizer`](https://github.com/varungupta31/dashcam_anonymizer)）
   - 可独立开启「打码车牌」或与「打码人脸」同时开启，适合街边 / 公路 / 路口镜头
   - 车牌区域采用圆角矩形羽化模糊/马赛克，预览橙框标记 `车牌`
3. **保留主角脸，只模糊路人**（OpenCV SFace ReID + IOU 轨迹防抖，思路参考 [`mitsoul/deface-with-selective-face-blurring`](https://github.com/mitsoul/deface-with-selective-face-blurring)）
   - 支持直接点击「**截取当前帧主角**」弹出缩略图选择器，或「**导入参考图**」（建议补拍正脸 + 侧脸）
   - 结合 `IOU` 轨迹保持（`keep-hold`），主角转头瞬间也不易闪糊；蓝框标记 `主角` 与余弦相似度
4. **深色 / 浅色双主题切换**
   - 右上角一键切换「☀ 浅色」/「🌙 深色」，偏好自动记住

## 使用方式

### A. 单文件傻瓜版（推荐）
直接到本仓库 **Releases** 页面下载 **`FacePlateBlur.exe`**，**双击即可运行**。
- 已内置全部 AI 模型（YuNet / SFace / YOLOv8n）与 `ffmpeg` 编码器
- **无需安装 Python、无需解压、无需配置环境变量**，开箱即用
- 拖入视频或文件夹 → 预览调参 → 点「开始打码」即可

> 首次双击时程序会在后台解压自身运行库，约需等待 2～5 秒窗口即会出现。

### B. 源码运行
```bash
pip install -r requirements.txt
python blur_faces_gui.py
```
也可双击 `启动人脸打码可视化工具.bat` 无黑窗启动。

### C. 命令行（CLI）
```bash
# 仅人脸打码
python blur_faces.py input.mp4

# 人脸 + 车牌同时打码
python blur_faces.py input.mp4 --plates

# 仅车牌打码
python blur_faces.py input.mp4 --plate-only --plate-score 0.30

# 保留主角脸（可传多张参考图），只打码路人，同时打码车牌
python blur_faces.py vlog.mp4 --plates --keep-face me_front.jpg me_side.jpg --reid-thresh 0.36

# 批量处理整个文件夹，使用马赛克
python blur_faces.py D:\clips_folder --plates --mosaic
```

## 目录与模型说明
```
├── blur_faces.py                       # 核心检测 / ReID / 模糊 / 编码引擎与 CLI
├── blur_faces_gui.py                   # PySide6 可视化桌面端（深色 / 浅色双主题）
├── face_detection_yunet_2023mar.onnx   # OpenCV Zoo YuNet 人脸与 5 点关键点模型 (~230 KB)
├── models/
│   ├── face_recognition_sface_2021dec.onnx  # OpenCV Zoo SFace 人脸特征模型 (~37 MB, Apache-2.0)
│   └── license_plate_yolov8n.onnx           # YOLOv8n 车牌检测 ONNX 模型 (~12 MB)
├── assets/
│   └── check.svg                       # 界面勾选图标
├── 启动人脸打码可视化工具.bat           # 源码双击无黑窗启动器
├── 拖入视频自动人脸打码.bat             # CLI 拖入批处理脚本
└── build_package.spec                  # PyInstaller 打包配置
```

## 自行打包 `.exe`
将 Windows 静态版 `ffmpeg.exe` 放到 `bin\ffmpeg.exe`（可选；不放则运行时使用系统 `PATH` 中的 `ffmpeg`），然后执行：
```bash
pip install pyinstaller
pyinstaller --noconfirm build_package.spec
```
产物为单个独立文件 `dist\FacePlateBlur.exe`。

## 致谢与参考
- [varungupta31/dashcam_anonymizer](https://github.com/varungupta31/dashcam_anonymizer) — 人脸 + 车牌联动匿名化思路
- [mitsoul/deface-with-selective-face-blurring](https://github.com/mitsoul/deface-with-selective-face-blurring) — 保留目标主角、模糊路人的选择性打码思路
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo) — YuNet / SFace 官方 ONNX 模型
- [joker5914/yolov8n-license-plate](https://huggingface.co/joker5914/yolov8n-license-plate) — 轻量化 YOLOv8n 车牌检测 ONNX 权重（实测可在 1080p 日本街景中准确检出 38×21 px 远景车牌且无列车/建筑误检）

## 贡献者 / Contributors
- **YUAN** ([@liu12220100202-ops](https://github.com/liu12220100202-ops))
