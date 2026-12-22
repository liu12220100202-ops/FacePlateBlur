# FacePlateBlur

本地视频人脸与车牌打码工具。使用 ONNX Runtime 和 OpenCV 在 CPU 上运行，支持 GUI 预览和命令行批处理。

## 功能

- **人脸打码**（YuNet）：柔和模糊或马赛克，支持在预览图拖动黄线过滤顶部区域（`min-y`）
- **车牌打码**（YOLOv8n ONNX）：可单独开启，也可与人脸打码同时使用
- **保留指定主角**（SFace + IOU 轨迹保持）：截取当前帧或导入参考图，保留目标人脸，模糊其余人脸
- **双主题界面**：支持深色 / 浅色切换

## 使用

### 可执行文件（Windows 64 位）

在 **Releases** 页面获取 `FacePlateBlur.exe`，双击运行。已内置 ONNX 模型与 `ffmpeg`，不依赖 Python 环境；首次启动解压运行库约 3–6 秒。

### 源码运行

```bash
pip install -r requirements.txt
python blur_faces_gui.py
```

也可以直接运行 `启动人脸打码可视化工具.bat`。

### 命令行

```bash
# 人脸打码
python blur_faces.py input.mp4

# 人脸 + 车牌
python blur_faces.py input.mp4 --plates

# 仅车牌
python blur_faces.py input.mp4 --plate-only --plate-score 0.30

# 保留主角，模糊其余人脸与车牌
python blur_faces.py vlog.mp4 --plates --keep-face me_front.jpg me_side.jpg --reid-thresh 0.36

# 批量处理目录（马赛克）
python blur_faces.py D:\clips_folder --plates --mosaic
```

## 目录结构

```text
├── blur_faces.py                       # 检测、识别、模糊与导出引擎 / CLI
├── blur_faces_gui.py                   # PySide6 桌面端
├── face_detection_yunet_2023mar.onnx   # YuNet 人脸检测模型
├── models/
│   ├── face_recognition_sface_2021dec.onnx  # SFace 人脸特征模型 (Apache-2.0)
│   └── license_plate_yolov8n.onnx           # YOLOv8n 车牌检测模型
├── assets/
│   └── check.svg
├── 启动人脸打码可视化工具.bat
├── 拖入视频自动人脸打码.bat
└── build_package.spec                  # PyInstaller 单文件打包配置
```

## 自行打包

将静态版 `ffmpeg.exe` 放到 `bin\ffmpeg.exe`（不放则调用系统 `PATH` 中的 `ffmpeg`），执行：

```bash
pip install pyinstaller
pyinstaller --noconfirm build_package.spec
```

输出文件为 `dist\FacePlateBlur.exe`。

## 参考

- [varungupta31/dashcam_anonymizer](https://github.com/varungupta31/dashcam_anonymizer)
- [mitsoul/deface-with-selective-face-blurring](https://github.com/mitsoul/deface-with-selective-face-blurring)
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo)
- [joker5914/yolov8n-license-plate](https://huggingface.co/joker5914/yolov8n-license-plate)
