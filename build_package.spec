# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "face_detection_yunet_2023mar.onnx"), "."),
    (str(ROOT / "models" / "face_recognition_sface_2021dec.onnx"), "models"),
    (str(ROOT / "models" / "license_plate_yolov8n.onnx"), "models"),
    (str(ROOT / "assets" / "check.svg"), "assets"),
]

# Bundle compact static ffmpeg.exe if present so the single .exe works zero-setup.
ffmpeg_exe = ROOT / "bin" / "ffmpeg.exe"
if ffmpeg_exe.exists():
    datas.append((str(ffmpeg_exe), "bin"))

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "ultralytics",
    "scipy",
    "matplotlib",
    "pandas",
    "PIL",
    "tkinter",
    "unittest",
    "pytest",
    "PyQt5",
    "PyQt6",
    "flask",
    "fastapi",
    "uvicorn",
    "jupyter",
    "IPython",
    "notebook",
]

a = Analysis(
    [str(ROOT / "blur_faces_gui.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=["onnxruntime", "onnxruntime.capi._pybind_state", "blur_faces"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

# True single-file standalone executable (no _internal folder, no separate ffmpeg install).
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="FacePlateBlur",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
)
