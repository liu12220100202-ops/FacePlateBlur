# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "face_detection_yunet_2023mar.onnx"), "."),
    (str(ROOT / "models" / "face_recognition_sface_2021dec.onnx"), "models"),
    (str(ROOT / "models" / "license_plate_yolov8n.onnx"), "models"),
    (str(ROOT / "assets" / "check.svg"), "assets"),
]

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

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FacePlateBlur",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="FacePlateBlur",
)
