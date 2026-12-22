"""Visual desktop UI for local video anonymization.

Features:
  - Face blur / mosaic (OpenCV YuNet)
  - License plate blur / mosaic (YOLOv8n ONNX via onnxruntime)
  - Selective protagonist keep / bystander blur (OpenCV SFace ReID + IOU track hold)
  - Dark & Light UI themes (persisted across launches)
  - Live frame preview, draggable min-y ignore line, face thumbnail picker, batch queue

Launch:
  python blur_faces_gui.py
  python blur_faces_gui.py clip.mp4 D:\\clips_folder
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

# Ensure sibling blur_faces module is importable regardless of cwd.
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import blur_faces as bf

DEFAULTS = {
    "blur_faces": True,
    "plates": False,
    "keep_target": False,
    "score": 0.42,
    "plate_score": 0.30,
    "reid_thresh": 0.36,
    "keep_hold": 12,
    "strength": 0.70,
    "hold": 1,
    "min_y": 0.0,
    "min_size": 12,
    "mosaic": False,
    "crf": 15,
}

THEMES = {
    "dark": {
        "bg": "#121418",
        "panel": "#1a1d24",
        "input": "#111318",
        "border": "#2b313e",
        "border_strong": "#556178",
        "btn_bg": "#242934",
        "btn_hover": "#2f3645",
        "btn_pressed": "#1d222b",
        "btn_disabled_bg": "#181b21",
        "btn_disabled_fg": "#5d6676",
        "text": "#e8edf5",
        "muted": "#9aa4b2",
        "accent": "#3b7cff",
        "accent_hover": "#518cff",
        "accent_disabled_bg": "#273552",
        "accent_disabled_fg": "#7e8eab",
        "danger": "#d14343",
        "danger_hover": "#e45252",
        "sel_bg": "#253652",
        "hover_bg": "#212631",
        "groove": "#2b3240",
        "handle": "#eef2f8",
        "canvas_bg": "#0b0d10",
        "canvas_dash": "#313847",
        "tag_bg": (18, 21, 26, 215),
        "shade": (0, 0, 0, 115),
        "status_pending": "#9aa4b2",
        "status_running": "#4f8eff",
        "status_done": "#2ec27e",
        "status_cancelled": "#f59e0b",
        "status_error": "#ff5c5c",
        "ok_text": "#2ec27e",
        "warn_text": "#f59e0b",
        "keep_color": "#38bdf8",
        "plate_color": "#f59e0b",
        "face_color": "#2ec27e",
        "ign_color": "#b4becd",
    },
    "light": {
        "bg": "#f2f4f8",
        "panel": "#ffffff",
        "input": "#f7f9fc",
        "border": "#d5dce6",
        "border_strong": "#8f9bb0",
        "btn_bg": "#eef1f6",
        "btn_hover": "#e2e7f0",
        "btn_pressed": "#d5dce8",
        "btn_disabled_bg": "#f3f5f8",
        "btn_disabled_fg": "#9aa4b5",
        "text": "#1b2330",
        "muted": "#5c687a",
        "accent": "#2563eb",
        "accent_hover": "#1d4ed8",
        "accent_disabled_bg": "#cbd8f6",
        "accent_disabled_fg": "#6e86bd",
        "danger": "#dc2626",
        "danger_hover": "#b91c1c",
        "sel_bg": "#dbeafe",
        "hover_bg": "#edf2f9",
        "groove": "#d1d8e4",
        "handle": "#ffffff",
        "canvas_bg": "#e4e8ef",
        "canvas_dash": "#b5bfcf",
        "tag_bg": (255, 255, 255, 232),
        "shade": (15, 23, 42, 85),
        "status_pending": "#5c687a",
        "status_running": "#2563eb",
        "status_done": "#15803d",
        "status_cancelled": "#b45309",
        "status_error": "#dc2626",
        "ok_text": "#15803d",
        "warn_text": "#b45309",
        "keep_color": "#0284c7",
        "plate_color": "#ea580c",
        "face_color": "#16a34a",
        "ign_color": "#64748b",
    },
}

STATUS_LABELS = {
    "pending": "待处理",
    "running": "处理中",
    "done": "已完成",
    "cancelled": "已取消",
    "error": "失败",
}


def get_check_icon_path() -> str:
    return bf.find_resource("assets/check.svg").as_posix()


def build_stylesheet(theme_name: str) -> str:
    t = THEMES[theme_name]
    chk = get_check_icon_path()
    return f"""
QMainWindow, QWidget {{
    background-color: {t["bg"]};
    color: {t["text"]};
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}}
QScrollArea, QScrollArea > QWidget > QWidget {{
    background: transparent;
    border: none;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background: {t["border_strong"]};
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QGroupBox {{
    background-color: {t["panel"]};
    border: 1px solid {t["border"]};
    border-radius: 10px;
    margin-top: 11px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: {t["text"]};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    background-color: {t["panel"]};
}}
QFrame#infoBar, QFrame#timelineBar, QFrame#runBar {{
    background-color: {t["panel"]};
    border: 1px solid {t["border"]};
    border-radius: 9px;
}}
QFrame#subPanel {{
    background-color: {t["input"]};
    border: 1px solid {t["border"]};
    border-radius: 7px;
}}
QListWidget {{
    background-color: {t["input"]};
    border: 1px solid {t["border"]};
    border-radius: 6px;
    padding: 4px;
    outline: none;
}}
QListWidget::item {{
    padding: 6px 8px;
    border-radius: 5px;
    margin-bottom: 2px;
}}
QListWidget::item:selected {{
    background-color: {t["sel_bg"]};
    color: {t["text"]};
}}
QListWidget::item:hover:!selected {{
    background-color: {t["hover_bg"]};
}}
QListWidget#refsList::item {{
    padding: 4px;
    margin: 2px;
    border-radius: 6px;
}}
QPushButton {{
    background-color: {t["btn_bg"]};
    border: 1px solid {t["border"]};
    border-radius: 6px;
    padding: 5px 11px;
    color: {t["text"]};
}}
QPushButton:hover {{
    background-color: {t["btn_hover"]};
    border-color: {t["border_strong"]};
}}
QPushButton:pressed {{
    background-color: {t["btn_pressed"]};
}}
QPushButton:disabled {{
    color: {t["btn_disabled_fg"]};
    background-color: {t["btn_disabled_bg"]};
    border-color: {t["border"]};
}}
QPushButton#primaryBtn {{
    background-color: {t["accent"]};
    border: 1px solid {t["accent"]};
    color: #ffffff;
    font-weight: 600;
    padding: 9px 16px;
    font-size: 14px;
}}
QPushButton#primaryBtn:hover {{
    background-color: {t["accent_hover"]};
}}
QPushButton#primaryBtn:disabled {{
    background-color: {t["accent_disabled_bg"]};
    border-color: {t["accent_disabled_bg"]};
    color: {t["accent_disabled_fg"]};
}}
QPushButton#stopBtn {{
    background-color: {t["danger"]};
    border: 1px solid {t["danger"]};
    color: #ffffff;
    font-weight: 600;
    padding: 9px 16px;
    font-size: 14px;
}}
QPushButton#stopBtn:hover {{
    background-color: {t["danger_hover"]};
}}
QPushButton#segBtn {{
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: 500;
}}
QPushButton#segBtn:checked {{
    background-color: {t["accent"]};
    border-color: {t["accent"]};
    color: #ffffff;
    font-weight: 600;
}}
QPushButton#themeBtn {{
    padding: 4px 10px;
    font-size: 12px;
}}
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {t["input"]};
    border: 1px solid {t["border"]};
    border-radius: 5px;
    padding: 3px 6px;
    color: {t["text"]};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {t["accent"]};
}}
QSlider::groove:horizontal {{
    height: 5px;
    background: {t["groove"]};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {t["accent"]};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: {t["handle"]};
    border: 2px solid {t["accent"]};
}}
QSlider::handle:horizontal:disabled {{
    background: {t["btn_disabled_fg"]};
    border-color: {t["border"]};
}}
QProgressBar {{
    background-color: {t["input"]};
    border: 1px solid {t["border"]};
    border-radius: 6px;
    height: 16px;
    text-align: center;
    font-size: 11px;
    color: {t["text"]};
}}
QProgressBar::chunk {{
    background-color: {t["accent"]};
    border-radius: 5px;
}}
QCheckBox {{
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {t["border_strong"]};
    background-color: {t["input"]};
}}
QCheckBox::indicator:checked {{
    background-color: {t["accent"]};
    border-color: {t["accent"]};
    image: url("{chk}");
}}
QLabel {{
    background: transparent;
}}
QLabel#muted {{
    color: {t["muted"]};
    font-size: 12px;
}}
QSplitter::handle {{
    background: transparent;
    width: 6px;
}}
"""


def _prefs_path() -> Path:
    base = Path(os.environ.get("APPDATA", Path.home()))
    return base / "FacePlateBlur" / "prefs.json"


def load_prefs() -> dict:
    p = _prefs_path()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"theme": "dark"}


def save_prefs(data: dict) -> None:
    p = _prefs_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def bgr_to_qpixmap(bgr: np.ndarray, max_side: int = 0) -> QPixmap:
    h, w = bgr.shape[:2]
    qimg = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format.Format_BGR888).copy()
    pix = QPixmap.fromImage(qimg)
    if max_side > 0 and max(w, h) > max_side:
        pix = pix.scaled(max_side, max_side, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return pix


def crop_face_thumb(frame: np.ndarray, box: tuple[float, float, float, float], size: int = 84) -> np.ndarray:
    H, W = frame.shape[:2]
    x, y, w, h = box
    cx, cy = x + w * 0.5, y + h * 0.5
    side = max(w, h) * 1.45
    x1, y1 = max(0, int(cx - side * 0.5)), max(0, int(cy - side * 0.5))
    x2, y2 = min(W, int(cx + side * 0.5)), min(H, int(cy + side * 0.5))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def fmt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:05.2f}"


class FacePickerDialog(QDialog):
    """Visual thumbnail picker to choose the protagonist face from current video frame."""

    def __init__(self, frame: np.ndarray, rows: list[np.ndarray], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("选择要保留的主角人脸")
        self.selected_indices: list[int] = []
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        tip = QLabel("点击画面中你要保留（不打码）的人脸（可多选不同角度）：")
        tip.setWordWrap(True)
        layout.addWidget(tip)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setSpacing(10)

        self._checks: list[tuple[int, QPushButton]] = []
        cols = 4
        # Sort left-to-right then largest first so order feels natural
        indexed = sorted(enumerate(rows), key=lambda item: float(item[1][2]) * float(item[1][3]), reverse=True)
        for pos, (orig_idx, r) in enumerate(indexed):
            box = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
            thumb = crop_face_thumb(frame, box, size=92)
            btn = QPushButton()
            btn.setCheckable(True)
            btn.setObjectName("segBtn")
            btn.setIcon(QIcon(bgr_to_qpixmap(thumb)))
            btn.setIconSize(QSize(84, 84))
            btn.setFixedSize(98, 98)
            btn.setToolTip(f"人脸 #{pos + 1} · {int(box[2])}×{int(box[3])} px · 置信度 {float(r[14]):.2f}")
            grid.addWidget(btn, pos // cols, pos % cols)
            self._checks.append((orig_idx, btn))

        scroll.setWidget(grid_host)
        scroll.setMaximumHeight(340)
        layout.addWidget(scroll)

        btns = QHBoxLayout()
        btns.addStretch()
        btn_cancel = QPushButton("取消")
        btn_ok = QPushButton("加入主角参考")
        btn_ok.setObjectName("primaryBtn")
        btn_cancel.clicked.connect(self.reject)
        btn_ok.clicked.connect(self._accept)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_ok)
        layout.addLayout(btns)

    def _accept(self) -> None:
        self.selected_indices = [idx for idx, btn in self._checks if btn.isChecked()]
        if not self.selected_indices:
            QMessageBox.information(self, "提示", "请至少点选一张人脸。")
            return
        self.accept()


class BatchWorker(QThread):
    item_status = Signal(int, str, str)  # row, status_key, detail
    progress = Signal(int, int, str)  # current, total, label
    finished_all = Signal(int, int, bool, str)  # done_count, total, cancelled, last_out_dir

    def __init__(self, jobs: list[tuple[int, Path, Path]], params: dict, ref_features: list[np.ndarray]):
        super().__init__()
        self.jobs = jobs
        self.params = dict(params)
        self.ref_features = list(ref_features)
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:
        done = 0
        total_jobs = len(self.jobs)
        last_dir = ""
        stage_names = {"detect": "检测目标", "render": "渲染打码", "encode": "H.264 编码"}

        for idx, (row, src, dst) in enumerate(self.jobs):
            if self._cancel:
                self.item_status.emit(row, "cancelled", "已取消")
                continue

            self.item_status.emit(row, "running", "准备中")
            ns = argparse.Namespace(**self.params)

            def on_prog(stage: str, cur: int, tot: int, _idx: int = idx, _name: str = src.name) -> None:
                if stage == "detect":
                    frac = 0.45 * (cur / max(1, tot))
                elif stage == "render":
                    frac = 0.45 + 0.45 * (cur / max(1, tot))
                else:
                    frac = 0.94
                overall = int(round(((_idx + frac) / max(1, total_jobs)) * 1000))
                txt = f"[{_idx + 1}/{total_jobs}] {_name} · {stage_names.get(stage, stage)}"
                txt += f" {cur}/{tot}" if stage != "encode" else "..."
                self.progress.emit(overall, 1000, txt)

            try:
                res = bf.process_video(
                    src, dst, ns,
                    on_progress=on_prog,
                    should_cancel=self.is_cancelled,
                    ref_features=self.ref_features,
                )
                if res is None or self._cancel:
                    self.item_status.emit(row, "cancelled", "已取消")
                else:
                    done += 1
                    last_dir = str(dst.parent)
                    parts = []
                    if self.params.get("blur_faces", True):
                        parts.append(f"脸 {res['avg_faces']}")
                    if res.get("avg_kept", 0) > 0:
                        parts.append(f"保留 {res['avg_kept']}")
                    if self.params.get("plates", False):
                        parts.append(f"牌 {res['avg_plates']}")
                    self.item_status.emit(row, "done", " · ".join(parts) if parts else "完成")
            except Exception as exc:
                self.item_status.emit(row, "error", str(exc))

        self.progress.emit(1000 if done == total_jobs else 0, 1000, "")
        self.finished_all.emit(done, total_jobs, self._cancel, last_dir)


class PreviewCanvas(QWidget):
    min_y_dragged = Signal(float)
    files_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 300)
        self._theme = THEMES["dark"]
        self._image: QImage | None = None
        self._img_rect = QRectF()
        self._min_y = 0.0
        self._show_boxes = True
        self._face_blur_boxes: list[tuple[float, float, float, float]] = []
        self._face_keep_boxes: list[tuple[float, float, float, float]] = []
        self._face_keep_scores: list[float] = []
        self._plate_boxes: list[tuple[float, float, float, float]] = []
        self._ignored_boxes: list[tuple[float, float, float, float]] = []
        self._frame_size: tuple[int, int] = (1, 1)
        self._dragging_line = False
        self._drag_hover = False
        self._drop_hover = False

    def set_theme(self, theme_name: str) -> None:
        self._theme = THEMES[theme_name]
        self.update()

    def set_frame(
        self,
        bgr: np.ndarray | None,
        face_blur: list[tuple[float, float, float, float]] | None = None,
        face_keep: list[tuple[float, float, float, float]] | None = None,
        keep_scores: list[float] | None = None,
        plate_blur: list[tuple[float, float, float, float]] | None = None,
        ignored: list[tuple[float, float, float, float]] | None = None,
    ) -> None:
        if bgr is None:
            self._image = None
            self._face_blur_boxes = []
            self._face_keep_boxes = []
            self._face_keep_scores = []
            self._plate_boxes = []
            self._ignored_boxes = []
        else:
            h, w = bgr.shape[:2]
            self._frame_size = (w, h)
            self._image = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format.Format_BGR888).copy()
            self._face_blur_boxes = face_blur or []
            self._face_keep_boxes = face_keep or []
            self._face_keep_scores = keep_scores or []
            self._plate_boxes = plate_blur or []
            self._ignored_boxes = ignored or []
        self.update()

    def set_overlay_options(self, min_y: float, show_boxes: bool) -> None:
        self._min_y = min_y
        self._show_boxes = show_boxes
        self.update()

    def _compute_image_rect(self) -> QRectF:
        if self._image is None or self._image.isNull():
            return QRectF()
        pad = 12.0
        avail_w = max(1.0, self.width() - pad * 2)
        avail_h = max(1.0, self.height() - pad * 2)
        iw, ih = float(self._image.width()), float(self._image.height())
        scale = min(avail_w / iw, avail_h / ih)
        rw, rh = iw * scale, ih * scale
        return QRectF((self.width() - rw) / 2.0, (self.height() - rh) / 2.0, rw, rh)

    def _line_y(self, rect: QRectF) -> float:
        return rect.top() + rect.height() * self._min_y

    def _near_min_y_line(self, pos: QPointF) -> bool:
        if self._image is None or self._img_rect.isEmpty():
            return False
        if not (self._img_rect.left() <= pos.x() <= self._img_rect.right()):
            return False
        return abs(pos.y() - self._line_y(self._img_rect)) <= 10.0

    def _draw_badge(self, p: QPainter, x: float, y: float, text: str, fg: QColor, rect: QRectF) -> None:
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text) + 10
        th = fm.height() + 4
        by = y - th - 2
        if by < rect.top() + 2:
            by = y + 2
        bx = max(rect.left() + 2, min(rect.right() - tw - 2, x))
        tag = QRectF(bx, by, tw, th)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(*self._theme["tag_bg"]))
        p.drawRoundedRect(tag, 4, 4)
        p.setPen(fg)
        p.drawText(tag, Qt.AlignmentFlag.AlignCenter, text)

    def paintEvent(self, _event) -> None:
        t = self._theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        p.fillRect(self.rect(), QColor(t["canvas_bg"]))

        if self._drop_hover:
            p.setPen(QPen(QColor(t["accent"]), 2, Qt.PenStyle.DashLine))
            p.drawRoundedRect(self.rect().adjusted(6, 6, -6, -6), 10, 10)

        if self._image is None or self._image.isNull():
            self._img_rect = QRectF()
            box = self.rect().adjusted(36, 36, -36, -36)
            p.setPen(QPen(QColor(t["accent"] if self._drop_hover else t["canvas_dash"]), 2, Qt.PenStyle.DashLine))
            p.drawRoundedRect(box, 12, 12)
            p.setPen(QColor(t["muted"]))
            f = QFont(self.font())
            f.setPointSize(11)
            p.setFont(f)
            exts = " / ".join(sorted(bf.VIDEO_EXTS))
            p.drawText(
                box,
                Qt.AlignmentFlag.AlignCenter,
                f"拖入视频文件或文件夹到此处\n\n支持格式：{exts}\n支持「人脸 / 车牌 / 保留主角脸只打路人」",
            )
            return

        rect = self._compute_image_rect()
        self._img_rect = rect
        p.drawImage(rect, self._image)

        fw, fh = self._frame_size
        sx = rect.width() / max(1, fw)
        sy = rect.height() / max(1, fh)

        if self._min_y > 0.001:
            ly = self._line_y(rect)
            p.fillRect(QRectF(rect.left(), rect.top(), rect.width(), ly - rect.top()), QColor(*t["shade"]))
            line_color = QColor("#ffb020" if (self._drag_hover or self._dragging_line) else t["plate_color"])
            p.setPen(QPen(line_color, 2, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(rect.left(), ly), QPointF(rect.right(), ly))
            self._draw_badge(p, rect.left() + 8, ly - 4, f"忽略上方 {int(round(self._min_y * 100))}%（可拖动）", line_color, rect)
        elif self._drag_hover or self._dragging_line:
            p.setPen(QPen(QColor(t["plate_color"]), 2, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(rect.left(), rect.top() + 1), QPointF(rect.right(), rect.top() + 1))

        if self._show_boxes:
            p.setBrush(Qt.BrushStyle.NoBrush)

            # Ignored detections (dashed muted)
            p.setPen(QPen(QColor(t["ign_color"]), 1.2, Qt.PenStyle.DashLine))
            for (x, y, w, h) in self._ignored_boxes:
                p.drawRect(QRectF(rect.left() + x * sx, rect.top() + y * sy, w * sx, h * sy))

            # Bystander / blurred faces (green)
            p.setPen(QPen(QColor(t["face_color"]), 1.8))
            for (x, y, w, h) in self._face_blur_boxes:
                p.drawRect(QRectF(rect.left() + x * sx, rect.top() + y * sy, w * sx, h * sy))

            # License plates (amber + badge)
            plate_col = QColor(t["plate_color"])
            for (x, y, w, h) in self._plate_boxes:
                r = QRectF(rect.left() + x * sx, rect.top() + y * sy, w * sx, h * sy)
                p.setPen(QPen(plate_col, 2.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(r)
                self._draw_badge(p, r.left(), r.top(), "车牌", plate_col, rect)

            # Protagonist kept faces (cyan/blue + score badge)
            keep_col = QColor(t["keep_color"])
            for i, (x, y, w, h) in enumerate(self._face_keep_boxes):
                r = QRectF(rect.left() + x * sx, rect.top() + y * sy, w * sx, h * sy)
                p.setPen(QPen(keep_col, 2.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(r)
                sc = self._face_keep_scores[i] if i < len(self._face_keep_scores) else 0.0
                self._draw_badge(p, r.left(), r.top(), f"主角 {sc:.2f}", keep_col, rect)

        p.setPen(QPen(QColor(t["border"]), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(rect)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._near_min_y_line(event.position()):
            self._dragging_line = True
            self.setCursor(Qt.CursorShape.SizeVerCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging_line and not self._img_rect.isEmpty():
            ratio = max(0.0, min(0.95, (event.position().y() - self._img_rect.top()) / max(1.0, self._img_rect.height())))
            self._min_y = ratio
            self.min_y_dragged.emit(round(ratio, 2))
            self.update()
            event.accept()
            return
        near = self._near_min_y_line(event.position())
        if near != self._drag_hover:
            self._drag_hover = near
            self.setCursor(Qt.CursorShape.SizeVerCursor if near else Qt.CursorShape.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging_line and event.button() == Qt.MouseButton.LeftButton:
            self._dragging_line = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            self._drop_hover = True
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, _event) -> None:
        self._drop_hover = False
        self.update()

    def dropEvent(self, event: QDropEvent) -> None:
        self._drop_hover = False
        self.update()
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()


class MainWindow(QMainWindow):
    def __init__(self, initial_paths: list[Path] | None = None):
        super().__init__()
        self.setWindowTitle("人脸与车牌自动打码工具 · Face & Plate Anonymizer")
        self.resize(1290, 810)
        self.setAcceptDrops(True)

        self._prefs = load_prefs()
        self._theme_name = self._prefs.get("theme", "dark")
        if self._theme_name not in THEMES:
            self._theme_name = "dark"

        self._queue: list[dict] = []
        self._worker: BatchWorker | None = None
        self._last_out_dir = ""

        # Lazy-loaded models
        self._detector = None
        self._detector_size = (0, 0)
        self._plate_detector: bf.PlateDetector | None = None
        self._face_matcher: bf.FaceMatcher | None = None

        # Protagonist reference entries: [{"label": str, "feat": np.ndarray, "thumb": QPixmap}]
        self._refs: list[dict] = []

        # Preview state
        self._cap: cv2.VideoCapture | None = None
        self._cap_path: Path | None = None
        self._cap_fps = 30.0
        self._cap_frames = 0
        self._cap_size = (0, 0)
        self._cur_frame_idx = 0
        self._cur_frame_bgr: np.ndarray | None = None
        self._face_cache: dict[tuple[int, float], object] = {}
        self._plate_cache: dict[tuple[int, float], list] = {}
        self._hold_compare = False

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(25)
        self._preview_timer.timeout.connect(self._render_preview)

        self._build_ui()
        self._connect_signals()
        self.apply_theme(self._theme_name, persist=False)
        self._sync_target_panels()

        missing = []
        if not bf.get_face_model_path().exists():
            missing.append(f"YuNet 人脸模型：{bf.get_face_model_path()}")
        if not bf.get_sface_model_path().exists():
            missing.append(f"SFace 主角识别模型：{bf.get_sface_model_path()}")
        if not bf.get_plate_model_path().exists():
            missing.append(f"YOLOv8n 车牌模型：{bf.get_plate_model_path()}")
        if missing:
            QMessageBox.warning(self, "部分模型文件缺失", "以下模型未找到，对应功能暂不可用：\n\n" + "\n".join(missing))

        if shutil.which(bf.get_bin("ffmpeg")) is None and not Path(bf.get_bin("ffmpeg")).exists():
            self.lbl_status.setText("未检测到 ffmpeg，导出时需安装 ffmpeg 或放入 ffmpeg/ 目录")

        if initial_paths:
            self.add_paths(initial_paths)

    # ---------- UI Construction ----------

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        # Left side: info header + preview canvas + timeline
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(8)

        info_bar = QFrame()
        info_bar.setObjectName("infoBar")
        ib = QHBoxLayout(info_bar)
        ib.setContentsMargins(12, 6, 10, 6)
        ib.setSpacing(8)
        self.lbl_video_info = QLabel("未加载视频 · 拖入视频或点击右侧“添加视频”")
        self.lbl_video_info.setObjectName("muted")
        self.lbl_stats = QLabel("")
        self.lbl_stats.setStyleSheet("font-weight: 600; font-size: 12px;")
        self.chk_boxes = QCheckBox("显示框")
        self.chk_boxes.setChecked(True)
        self.chk_original = QCheckBox("原图")
        self.btn_hold_orig = QPushButton("按住看原图")
        self.btn_hold_orig.setToolTip("按住或按空格键切换原图/打码对比")
        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("themeBtn")
        self.btn_theme.setToolTip("切换深色 / 浅色界面主题")
        ib.addWidget(self.lbl_video_info, 1)
        ib.addWidget(self.lbl_stats)
        ib.addWidget(self.chk_boxes)
        ib.addWidget(self.chk_original)
        ib.addWidget(self.btn_hold_orig)
        ib.addWidget(self.btn_theme)
        ll.addWidget(info_bar)

        self.canvas = PreviewCanvas()
        ll.addWidget(self.canvas, 1)

        timeline = QFrame()
        timeline.setObjectName("timelineBar")
        tl = QHBoxLayout(timeline)
        tl.setContentsMargins(10, 6, 10, 6)
        tl.setSpacing(8)
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(36)
        self.btn_prev.setStyleSheet("padding: 4px 0px;")
        self.btn_prev.setToolTip("上一帧 (←)")
        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(36)
        self.btn_next.setStyleSheet("padding: 4px 0px;")
        self.btn_next.setToolTip("下一帧 (→)")
        self.sld_frame = QSlider(Qt.Orientation.Horizontal)
        self.sld_frame.setRange(0, 0)
        self.sld_frame.setEnabled(False)
        self.lbl_time = QLabel("00:00.00 / 00:00.00  ·  帧 0/0")
        self.lbl_time.setObjectName("muted")
        self.lbl_time.setMinimumWidth(190)
        self.lbl_time.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tl.addWidget(self.btn_prev)
        tl.addWidget(self.btn_next)
        tl.addWidget(self.sld_frame, 1)
        tl.addWidget(self.lbl_time)
        ll.addWidget(timeline)

        # Right side: scrollable controls + pinned bottom run bar
        right = QWidget()
        right.setMinimumWidth(346)
        right.setMaximumWidth(420)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel_host = QWidget()
        pl_root = QVBoxLayout(panel_host)
        pl_root.setContentsMargins(0, 0, 6, 0)
        pl_root.setSpacing(8)
        scroll.setWidget(panel_host)
        rl.addWidget(scroll, 1)

        # 1. File queue
        grp_q = QGroupBox("文件队列（支持拖拽）")
        ql = QVBoxLayout(grp_q)
        ql.setSpacing(6)
        self.list_queue = QListWidget()
        self.list_queue.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list_queue.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_queue.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list_queue.setMinimumHeight(96)
        self.list_queue.setMaximumHeight(150)
        ql.addWidget(self.list_queue)
        qb = QHBoxLayout()
        qb.setSpacing(6)
        self.btn_add_files = QPushButton("添加视频")
        self.btn_add_dir = QPushButton("添加文件夹")
        self.btn_remove = QPushButton("移除")
        self.btn_clear = QPushButton("清空")
        for b in (self.btn_add_files, self.btn_add_dir, self.btn_remove, self.btn_clear):
            b.setStyleSheet("padding: 5px 8px;")
        qb.addWidget(self.btn_add_files)
        qb.addWidget(self.btn_add_dir)
        qb.addWidget(self.btn_remove)
        qb.addWidget(self.btn_clear)
        ql.addLayout(qb)
        pl_root.addWidget(grp_q)

        # 2. Targets & Modes (Faces / Plates / Keep Protagonist)
        grp_m = QGroupBox("打码对象与智能模式")
        self.grp_modes = grp_m
        ml = QVBoxLayout(grp_m)
        ml.setSpacing(8)

        target_row = QHBoxLayout()
        target_row.setSpacing(8)
        self.btn_target_faces = QPushButton("打码人脸")
        self.btn_target_faces.setObjectName("segBtn")
        self.btn_target_faces.setCheckable(True)
        self.btn_target_faces.setChecked(DEFAULTS["blur_faces"])
        self.btn_target_faces.setToolTip("使用 YuNet 检测并模糊视频中的人脸")
        self.btn_target_plates = QPushButton("打码车牌")
        self.btn_target_plates.setObjectName("segBtn")
        self.btn_target_plates.setCheckable(True)
        self.btn_target_plates.setChecked(DEFAULTS["plates"])
        self.btn_target_plates.setToolTip("使用 YOLOv8n ONNX 检测并模糊街边车辆车牌（可与人脸同时开启）")
        target_row.addWidget(self.btn_target_faces, 1)
        target_row.addWidget(self.btn_target_plates, 1)
        ml.addLayout(target_row)

        # Plate options sub-panel
        self.panel_plate_opts = QFrame()
        self.panel_plate_opts.setObjectName("subPanel")
        po_l = QVBoxLayout(self.panel_plate_opts)
        po_l.setContentsMargins(8, 8, 8, 8)
        po_l.setSpacing(4)
        self.sld_plate_score, self.spn_plate_score = self._add_float_param(
            po_l, "车牌置信度 (plate)", 0.10, 0.85, DEFAULTS["plate_score"], 0.01, "越低越容易捕捉远景小车牌（默认 0.30）"
        )
        ml.addWidget(self.panel_plate_opts)

        # Selective protagonist keep toggle + sub-panel
        self.chk_keep_target = QCheckBox("保留主角脸不打码（只模糊路人）")
        self.chk_keep_target.setToolTip("Vlog 自拍模式：基于 SFace 人脸识别 + 轨迹防抖，保留主角清晰")
        ml.addWidget(self.chk_keep_target)

        self.panel_keep_opts = QFrame()
        self.panel_keep_opts.setObjectName("subPanel")
        ko_l = QVBoxLayout(self.panel_keep_opts)
        ko_l.setContentsMargins(8, 8, 8, 8)
        ko_l.setSpacing(6)

        self.lbl_ref_hint = QLabel("尚未添加主角人脸，请从当前帧截取或导入参考图")
        self.lbl_ref_hint.setObjectName("muted")
        self.lbl_ref_hint.setWordWrap(True)
        ko_l.addWidget(self.lbl_ref_hint)

        self.list_refs = QListWidget()
        self.list_refs.setObjectName("refsList")
        self.list_refs.setFlow(QListWidget.Flow.LeftToRight)
        self.list_refs.setViewMode(QListWidget.ViewMode.IconMode)
        self.list_refs.setIconSize(QSize(52, 52))
        self.list_refs.setGridSize(QSize(68, 80))
        self.list_refs.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list_refs.setMovement(QListWidget.Movement.Static)
        self.list_refs.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_refs.setWrapping(False)
        self.list_refs.setFixedHeight(92)
        self.list_refs.setVisible(False)
        ko_l.addWidget(self.list_refs)

        rb = QHBoxLayout()
        rb.setSpacing(6)
        self.btn_pick_frame_face = QPushButton("截取当前帧主角")
        self.btn_add_ref_img = QPushButton("导入参考图")
        self.btn_del_ref = QPushButton("删除")
        for b in (self.btn_pick_frame_face, self.btn_add_ref_img, self.btn_del_ref):
            b.setStyleSheet("padding: 4px 7px; font-size: 12px;")
        rb.addWidget(self.btn_pick_frame_face, 1)
        rb.addWidget(self.btn_add_ref_img)
        rb.addWidget(self.btn_del_ref)
        ko_l.addLayout(rb)

        self.sld_reid, self.spn_reid = self._add_float_param(
            ko_l, "主角相似度阈值 (reid)", 0.20, 0.70, DEFAULTS["reid_thresh"], 0.01, "越低越不容易误模糊主角（侧脸/逆光建议调低）"
        )
        self.sld_keep_hold, self.spn_keep_hold = self._add_int_param(
            ko_l, "主角防抖帧 (keep-hold)", 0, 30, DEFAULTS["keep_hold"], " 帧", "主角转头瞬间维持保留状态，防止闪糊"
        )
        ml.addWidget(self.panel_keep_opts)
        pl_root.addWidget(grp_m)

        # 3. Effect & Parameters
        grp_p = QGroupBox("打码效果与参数")
        self.grp_params = grp_p
        pl = QVBoxLayout(grp_p)
        pl.setSpacing(7)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("打码方式"))
        mode_row.addStretch()
        self.btn_blur = QPushButton("柔和模糊")
        self.btn_blur.setObjectName("segBtn")
        self.btn_blur.setCheckable(True)
        self.btn_blur.setChecked(True)
        self.btn_mosaic = QPushButton("马赛克")
        self.btn_mosaic.setObjectName("segBtn")
        self.btn_mosaic.setCheckable(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.btn_blur)
        self.mode_group.addButton(self.btn_mosaic)
        mode_row.addWidget(self.btn_blur)
        mode_row.addWidget(self.btn_mosaic)
        pl.addLayout(mode_row)

        self.row_face_score = QWidget()
        fs_l = QVBoxLayout(self.row_face_score)
        fs_l.setContentsMargins(0, 0, 0, 0)
        fs_l.setSpacing(4)
        self.sld_score, self.spn_score = self._add_float_param(
            fs_l, "人脸置信度 (score)", 0.10, 0.95, DEFAULTS["score"], 0.01, "越低越容易检出侧脸、远景小脸"
        )
        pl.addWidget(self.row_face_score)

        self.sld_strength, self.spn_strength = self._add_float_param(
            pl, "打码强度 (strength)", 0.15, 1.50, DEFAULTS["strength"], 0.05, "模糊半径 / 马赛克颗粒倍率"
        )
        self.sld_hold, self.spn_hold = self._add_int_param(
            pl, "时域保持 (hold)", 0, 8, DEFAULTS["hold"], " 帧", "前后补帧保持打码，防止闪烁漏帧"
        )
        self.sld_miny, self.spn_miny = self._add_int_param(
            pl, "顶部忽略线 (min-y)", 0, 95, int(DEFAULTS["min_y"] * 100), "%", "跳过上方天空/屋顶误检（也可拖动预览黄线）"
        )
        self.sld_minsize, self.spn_minsize = self._add_int_param(
            pl, "最小尺寸 (min-size)", 6, 200, DEFAULTS["min_size"], " px", "忽略小于此像素的目标框"
        )
        self.sld_crf, self.spn_crf = self._add_int_param(
            pl, "输出画质 (CRF)", 10, 28, DEFAULTS["crf"], "", "H.264 编码质量，越小越清晰（Pr 推荐 15）"
        )

        reset_row = QHBoxLayout()
        self.lbl_legend = QLabel("绿=人脸  蓝=主角  橙=车牌  灰=忽略")
        self.lbl_legend.setObjectName("muted")
        self.btn_reset = QPushButton("恢复默认")
        self.btn_reset.setStyleSheet("padding: 4px 10px; font-size: 12px;")
        reset_row.addWidget(self.lbl_legend)
        reset_row.addStretch()
        reset_row.addWidget(self.btn_reset)
        pl.addLayout(reset_row)
        pl_root.addWidget(grp_p)

        # 4. Output settings
        grp_o = QGroupBox("输出设置")
        self.grp_out = grp_o
        ol = QVBoxLayout(grp_o)
        ol.setSpacing(6)
        orow = QHBoxLayout()
        self.txt_out_dir = QLineEdit()
        self.txt_out_dir.setPlaceholderText("默认：单文件同目录 / 文件夹 blurred/")
        self.btn_pick_out = QPushButton("选择目录")
        self.btn_reset_out = QPushButton("默认")
        orow.addWidget(self.txt_out_dir, 1)
        orow.addWidget(self.btn_pick_out)
        orow.addWidget(self.btn_reset_out)
        ol.addLayout(orow)
        self.btn_open_out = QPushButton("打开输出目录")
        ol.addWidget(self.btn_open_out)
        pl_root.addWidget(grp_o)
        pl_root.addStretch()

        # Pinned bottom run bar
        run_bar = QFrame()
        run_bar.setObjectName("runBar")
        rbl = QVBoxLayout(run_bar)
        rbl.setContentsMargins(10, 8, 10, 8)
        rbl.setSpacing(6)
        self.lbl_status = QLabel("就绪")
        self.lbl_status.setObjectName("muted")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        run_row = QHBoxLayout()
        self.btn_start = QPushButton("开始打码")
        self.btn_start.setObjectName("primaryBtn")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("stopBtn")
        self.btn_stop.setVisible(False)
        run_row.addWidget(self.btn_start, 1)
        run_row.addWidget(self.btn_stop, 1)
        rbl.addWidget(self.lbl_status)
        rbl.addWidget(self.progress_bar)
        rbl.addLayout(run_row)
        rl.addWidget(run_bar)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([910, 360])

    def _add_float_param(
        self, layout: QVBoxLayout, title: str, lo: float, hi: float, val: float, step: float, tip: str
    ) -> tuple[QSlider, QDoubleSpinBox]:
        scale = 100
        row = QHBoxLayout()
        lbl = QLabel(title)
        lbl.setToolTip(tip)
        spn = QDoubleSpinBox()
        spn.setRange(lo, hi)
        spn.setSingleStep(step)
        spn.setDecimals(2)
        spn.setValue(val)
        spn.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spn.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spn.setFixedWidth(68)
        spn.setToolTip(tip)
        row.addWidget(lbl)
        row.addStretch()
        row.addWidget(spn)

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(int(round(lo * scale)), int(round(hi * scale)))
        sld.setValue(int(round(val * scale)))
        sld.setToolTip(tip)

        sld.valueChanged.connect(lambda v: spn.setValue(v / scale))
        spn.valueChanged.connect(lambda v: sld.setValue(int(round(v * scale))))
        layout.addLayout(row)
        layout.addWidget(sld)
        return sld, spn

    def _add_int_param(
        self, layout: QVBoxLayout, title: str, lo: int, hi: int, val: int, suffix: str, tip: str
    ) -> tuple[QSlider, QSpinBox]:
        row = QHBoxLayout()
        lbl = QLabel(title)
        lbl.setToolTip(tip)
        spn = QSpinBox()
        spn.setRange(lo, hi)
        spn.setValue(val)
        spn.setSuffix(suffix)
        spn.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spn.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spn.setFixedWidth(68)
        spn.setToolTip(tip)
        row.addWidget(lbl)
        row.addStretch()
        row.addWidget(spn)

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(lo, hi)
        sld.setValue(val)
        sld.setToolTip(tip)

        sld.valueChanged.connect(spn.setValue)
        spn.valueChanged.connect(sld.setValue)
        layout.addLayout(row)
        layout.addWidget(sld)
        return sld, spn

    def _connect_signals(self) -> None:
        self.btn_theme.clicked.connect(self._toggle_theme)
        self.canvas.files_dropped.connect(self.add_paths)
        self.canvas.min_y_dragged.connect(lambda r: self.spn_miny.setValue(int(round(r * 100))))

        self.btn_add_files.clicked.connect(self._on_add_files)
        self.btn_add_dir.clicked.connect(self._on_add_dir)
        self.btn_remove.clicked.connect(self._on_remove_selected)
        self.btn_clear.clicked.connect(self._on_clear_queue)
        self.list_queue.currentRowChanged.connect(self._on_select_row)

        self.btn_prev.clicked.connect(lambda: self._step_frame(-1))
        self.btn_next.clicked.connect(lambda: self._step_frame(1))
        self.sld_frame.valueChanged.connect(self._on_frame_slider)

        self.chk_boxes.toggled.connect(self._schedule_preview)
        self.chk_original.toggled.connect(self._schedule_preview)
        self.btn_hold_orig.pressed.connect(lambda: self._set_hold_compare(True))
        self.btn_hold_orig.released.connect(lambda: self._set_hold_compare(False))

        self.btn_target_faces.toggled.connect(self._on_target_changed)
        self.btn_target_plates.toggled.connect(self._on_target_changed)
        self.chk_keep_target.toggled.connect(self._on_target_changed)

        self.btn_pick_frame_face.clicked.connect(self._on_pick_frame_face)
        self.btn_add_ref_img.clicked.connect(self._on_add_ref_image)
        self.btn_del_ref.clicked.connect(self._on_remove_ref)

        for widget in (self.btn_blur, self.btn_mosaic):
            widget.toggled.connect(self._schedule_preview)
        for spn in (
            self.spn_score,
            self.spn_plate_score,
            self.spn_reid,
            self.spn_keep_hold,
            self.spn_strength,
            self.spn_hold,
            self.spn_miny,
            self.spn_minsize,
            self.spn_crf,
        ):
            spn.valueChanged.connect(self._schedule_preview)

        self.btn_reset.clicked.connect(self._reset_params)
        self.btn_pick_out.clicked.connect(self._on_pick_out_dir)
        self.btn_reset_out.clicked.connect(lambda: self.txt_out_dir.clear())
        self.btn_open_out.clicked.connect(self._on_open_out_dir)

        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)

    # ---------- Theme ----------

    def apply_theme(self, theme_name: str, persist: bool = True) -> None:
        self._theme_name = theme_name
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(theme_name))
        self.btn_theme.setText("☀ 浅色" if theme_name == "dark" else "🌙 深色")
        self.canvas.set_theme(theme_name)
        self._refresh_queue_colors()
        if self._cur_frame_bgr is not None:
            self._render_preview()
        if persist:
            self._prefs["theme"] = theme_name
            save_prefs(self._prefs)

    def _toggle_theme(self) -> None:
        self.apply_theme("light" if self._theme_name == "dark" else "dark")

    # ---------- Mode & Protagonist Reference ----------

    def _sync_target_panels(self) -> None:
        faces_on = self.btn_target_faces.isChecked()
        plates_on = self.btn_target_plates.isChecked()
        keep_on = self.chk_keep_target.isChecked() and faces_on
        self.row_face_score.setVisible(faces_on)
        self.chk_keep_target.setEnabled(faces_on)
        self.panel_plate_opts.setVisible(plates_on)
        self.panel_keep_opts.setVisible(keep_on)

    def _on_target_changed(self) -> None:
        # Prevent disabling both targets accidentally
        if not self.btn_target_faces.isChecked() and not self.btn_target_plates.isChecked():
            sender = self.sender()
            if sender in (self.btn_target_faces, self.btn_target_plates):
                sender.blockSignals(True)
                sender.setChecked(True)
                sender.blockSignals(False)
                return
        self._sync_target_panels()
        self._schedule_preview()

    def _ensure_matcher(self) -> bf.FaceMatcher | None:
        if self._face_matcher is None:
            try:
                self._face_matcher = bf.FaceMatcher()
            except Exception as exc:
                QMessageBox.critical(self, "无法加载人脸识别模型", str(exc))
                return None
        return self._face_matcher

    def _ensure_plate_detector(self) -> bf.PlateDetector | None:
        if self._plate_detector is None:
            try:
                self._plate_detector = bf.PlateDetector()
            except Exception as exc:
                QMessageBox.critical(self, "无法加载车牌检测模型", str(exc))
                return None
        return self._plate_detector

    def _refresh_refs_ui(self) -> None:
        self.list_refs.clear()
        for ref in self._refs:
            item = QListWidgetItem(QIcon(ref["thumb"]), ref["label"])
            self.list_refs.addItem(item)
        has_refs = bool(self._refs)
        self.list_refs.setVisible(has_refs)
        self.btn_del_ref.setEnabled(has_refs)
        if has_refs:
            self.lbl_ref_hint.setText(f"已添加 {len(self._refs)} 张主角参考（可补拍侧脸提升稳定性）")
        else:
            self.lbl_ref_hint.setText("尚未添加主角人脸，请从当前帧截取或导入参考图")

    def _on_pick_frame_face(self) -> None:
        if self._cur_frame_bgr is None or self._detector is None:
            QMessageBox.information(self, "提示", "请先加载一个包含主角的视频。")
            return
        matcher = self._ensure_matcher()
        if matcher is None:
            return
        score = round(self.spn_score.value(), 2)
        self._detector.setScoreThreshold(score)
        _, faces = self._detector.detect(self._cur_frame_bgr)
        w, h = self._cap_size
        rows, _, _ = bf.filter_faces_with_rows(faces, w, h, 0.0, int(self.spn_minsize.value()))
        if not rows:
            QMessageBox.information(self, "未检出人脸", "当前帧未检测到符合条件的人脸，可切换帧或降低人脸置信度。")
            return
        dlg = FacePickerDialog(self._cur_frame_bgr, rows, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            for idx in dlg.selected_indices:
                r = rows[idx]
                feat = matcher.feature_from_row(self._cur_frame_bgr, r)
                box = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                thumb = bgr_to_qpixmap(crop_face_thumb(self._cur_frame_bgr, box, size=64))
                self._refs.append({"label": f"帧{self._cur_frame_idx + 1}", "feat": feat, "thumb": thumb})
            self._refresh_refs_ui()
            self._render_preview()

    def _on_add_ref_image(self) -> None:
        matcher = self._ensure_matcher()
        if matcher is None:
            return
        exts = " ".join(f"*{e}" for e in sorted(bf.IMAGE_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "选择主角参考照片", "", f"图片文件 ({exts})")
        if not files:
            return
        added, failed = 0, []
        for f in files:
            p = Path(f)
            img = bf.imread_unicode(p)
            if img is None:
                failed.append(f"{p.name}（读取失败）")
                continue
            ext = matcher.extract_largest_face_feature(img)
            if ext is None:
                failed.append(f"{p.name}（未检测到人脸）")
                continue
            feat, box = ext
            thumb = bgr_to_qpixmap(crop_face_thumb(img, box, size=64))
            self._refs.append({"label": p.stem[:6], "feat": feat, "thumb": thumb})
            added += 1
        self._refresh_refs_ui()
        if added:
            self._render_preview()
        if failed:
            QMessageBox.warning(self, "部分图片未导入", "\n".join(failed))

    def _on_remove_ref(self) -> None:
        row = self.list_refs.currentRow()
        if 0 <= row < len(self._refs):
            self._refs.pop(row)
        elif self._refs:
            self._refs.pop()
        self._refresh_refs_ui()
        self._render_preview()

    # ---------- Drag & Drop / Keys ----------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.add_paths(paths)
            event.acceptProposedAction()

    def keyPressEvent(self, event) -> None:
        if self._cap is not None and not isinstance(self.focusWidget(), (QLineEdit, QSpinBox, QDoubleSpinBox)):
            if event.key() == Qt.Key.Key_Left:
                self._step_frame(-1)
                return
            if event.key() == Qt.Key.Key_Right:
                self._step_frame(1)
                return
            if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
                self.chk_original.setChecked(not self.chk_original.isChecked())
                return
        super().keyPressEvent(event)

    # ---------- Queue Management ----------

    def add_paths(self, paths: list[Path]) -> None:
        existing = {entry["src"] for entry in self._queue}
        added = 0
        for raw in paths:
            p = raw.resolve()
            if p.is_file() and p.suffix.lower() in bf.VIDEO_EXTS:
                if p not in existing:
                    self._queue.append({
                        "src": p,
                        "default_dst": p.with_name(f"{p.stem}_blurred.mp4"),
                        "status": "pending",
                        "detail": "",
                    })
                    existing.add(p)
                    added += 1
            elif p.is_dir():
                out_dir = p / "blurred"
                for f in sorted(p.iterdir()):
                    if f.is_file() and f.suffix.lower() in bf.VIDEO_EXTS and f.resolve() not in existing:
                        rf = f.resolve()
                        self._queue.append({
                            "src": rf,
                            "default_dst": out_dir / f"{rf.stem}_blurred.mp4",
                            "status": "pending",
                            "detail": "",
                        })
                        existing.add(rf)
                        added += 1
        if added:
            self._refresh_queue_ui()
            if self.list_queue.currentRow() < 0:
                self.list_queue.setCurrentRow(0)
            self.lbl_status.setText(f"已添加 {added} 个视频，共 {len(self._queue)} 个")

    def _status_color(self, key: str) -> str:
        t = THEMES[self._theme_name]
        return t.get(f"status_{key}", t["muted"])

    def _refresh_queue_ui(self) -> None:
        cur = self.list_queue.currentRow()
        self.list_queue.blockSignals(True)
        self.list_queue.clear()
        for entry in self._queue:
            label_txt = STATUS_LABELS.get(entry["status"], "待处理")
            detail = f" · {entry['detail']}" if entry["detail"] else ""
            item = QListWidgetItem(f"[{label_txt}] {entry['src'].name}{detail}")
            item.setForeground(QColor(self._status_color(entry["status"])))
            item.setToolTip(str(entry["src"]))
            self.list_queue.addItem(item)
        if 0 <= cur < len(self._queue):
            self.list_queue.setCurrentRow(cur)
        self.list_queue.blockSignals(False)

    def _refresh_queue_colors(self) -> None:
        for row, entry in enumerate(self._queue):
            item = self.list_queue.item(row)
            if item is not None:
                item.setForeground(QColor(self._status_color(entry["status"])))

    def _update_row_ui(self, row: int) -> None:
        if not (0 <= row < len(self._queue)):
            return
        entry = self._queue[row]
        item = self.list_queue.item(row)
        if item is None:
            return
        label_txt = STATUS_LABELS.get(entry["status"], "待处理")
        detail = f" · {entry['detail']}" if entry["detail"] else ""
        item.setText(f"[{label_txt}] {entry['src'].name}{detail}")
        item.setForeground(QColor(self._status_color(entry["status"])))

    def _on_add_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(bf.VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频文件", "", f"视频文件 ({exts})")
        if files:
            self.add_paths([Path(f) for f in files])

    def _on_add_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择包含视频的文件夹")
        if d:
            self.add_paths([Path(d)])

    def _on_remove_selected(self) -> None:
        row = self.list_queue.currentRow()
        if 0 <= row < len(self._queue):
            self._queue.pop(row)
            self._refresh_queue_ui()
            if self._queue:
                new_row = min(row, len(self._queue) - 1)
                self.list_queue.setCurrentRow(new_row)
                self._load_video(self._queue[new_row]["src"])
            else:
                self._unload_video()

    def _on_clear_queue(self) -> None:
        self._queue.clear()
        self._refresh_queue_ui()
        self._unload_video()
        self.lbl_status.setText("队列已清空")

    def _on_select_row(self, row: int) -> None:
        if 0 <= row < len(self._queue):
            self._load_video(self._queue[row]["src"])

    # ---------- Params & Output ----------

    def _current_params(self) -> dict:
        return {
            "blur_faces": self.btn_target_faces.isChecked(),
            "plates": self.btn_target_plates.isChecked(),
            "keep_target": self.chk_keep_target.isChecked() and self.btn_target_faces.isChecked(),
            "score": round(self.spn_score.value(), 2),
            "plate_score": round(self.spn_plate_score.value(), 2),
            "reid_thresh": round(self.spn_reid.value(), 2),
            "keep_hold": int(self.spn_keep_hold.value()),
            "strength": round(self.spn_strength.value(), 2),
            "hold": int(self.spn_hold.value()),
            "min_y": round(self.spn_miny.value() / 100.0, 2),
            "min_size": int(self.spn_minsize.value()),
            "mosaic": self.btn_mosaic.isChecked(),
            "crf": int(self.spn_crf.value()),
        }

    def _reset_params(self) -> None:
        self.btn_target_faces.setChecked(DEFAULTS["blur_faces"])
        self.btn_target_plates.setChecked(DEFAULTS["plates"])
        self.chk_keep_target.setChecked(DEFAULTS["keep_target"])
        self.spn_score.setValue(DEFAULTS["score"])
        self.spn_plate_score.setValue(DEFAULTS["plate_score"])
        self.spn_reid.setValue(DEFAULTS["reid_thresh"])
        self.spn_keep_hold.setValue(DEFAULTS["keep_hold"])
        self.spn_strength.setValue(DEFAULTS["strength"])
        self.spn_hold.setValue(DEFAULTS["hold"])
        self.spn_miny.setValue(int(DEFAULTS["min_y"] * 100))
        self.spn_minsize.setValue(DEFAULTS["min_size"])
        self.btn_blur.setChecked(not DEFAULTS["mosaic"])
        self.btn_mosaic.setChecked(DEFAULTS["mosaic"])
        self.spn_crf.setValue(DEFAULTS["crf"])
        self._sync_target_panels()

    def _resolve_dst(self, entry: dict) -> Path:
        custom = self.txt_out_dir.text().strip()
        if custom:
            return Path(custom).resolve() / f"{entry['src'].stem}_blurred.mp4"
        return entry["default_dst"]

    def _on_pick_out_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if d:
            self.txt_out_dir.setText(d)

    def _on_open_out_dir(self) -> None:
        target = self.txt_out_dir.text().strip() or self._last_out_dir
        if not target and self._queue:
            row = max(0, self.list_queue.currentRow())
            target = str(self._resolve_dst(self._queue[row]).parent)
        if target and Path(target).exists():
            os.startfile(target)
        elif target:
            QMessageBox.information(self, "提示", f"输出目录尚未生成：\n{target}")
        else:
            QMessageBox.information(self, "提示", "请先添加视频或指定输出目录。")

    # ---------- Preview & Live Detection ----------

    def _unload_video(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cap_path = None
        self._cur_frame_bgr = None
        self._face_cache.clear()
        self._plate_cache.clear()
        self.sld_frame.blockSignals(True)
        self.sld_frame.setRange(0, 0)
        self.sld_frame.setEnabled(False)
        self.sld_frame.blockSignals(False)
        self.lbl_video_info.setText("未加载视频 · 拖入视频或点击右侧“添加视频”")
        self.lbl_stats.setText("")
        self.lbl_time.setText("00:00.00 / 00:00.00  ·  帧 0/0")
        self.canvas.set_frame(None)

    def _load_video(self, path: Path) -> None:
        if self._cap_path == path and self._cap is not None:
            return
        if self._cap is not None:
            self._cap.release()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self._unload_video()
            self.lbl_video_info.setText(f"无法打开视频：{path.name}")
            return
        self._cap = cap
        self._cap_path = path
        self._cap_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._cap_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._cap_size = (w, h)
        self._face_cache.clear()
        self._plate_cache.clear()

        face_model = bf.get_face_model_path()
        if face_model.exists() and (self._detector is None or self._detector_size != (w, h)):
            self._detector = cv2.FaceDetectorYN.create(str(face_model), "", (w, h), DEFAULTS["score"], 0.35, 200)
            self._detector_size = (w, h)

        self.lbl_video_info.setText(f"{path.name}  ·  {w}×{h}  ·  {self._cap_fps:.2f} fps  ·  {self._cap_frames} 帧")
        self.sld_frame.blockSignals(True)
        self.sld_frame.setRange(0, self._cap_frames - 1)
        self.sld_frame.setValue(0)
        self.sld_frame.setEnabled(True)
        self.sld_frame.blockSignals(False)
        self._seek_frame(0)

    def _seek_frame(self, idx: int) -> None:
        if self._cap is None:
            return
        idx = max(0, min(self._cap_frames - 1, idx))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._cap.read()
        if not ok:
            return
        self._cur_frame_idx = idx
        self._cur_frame_bgr = frame
        dur = self._cap_frames / self._cap_fps
        self.lbl_time.setText(f"{fmt_time(idx / self._cap_fps)} / {fmt_time(dur)}  ·  帧 {idx + 1}/{self._cap_frames}")
        self._render_preview()

    def _step_frame(self, delta: int) -> None:
        if self._cap is None:
            return
        target = max(0, min(self._cap_frames - 1, self._cur_frame_idx + delta))
        if target != self._cur_frame_idx:
            self.sld_frame.setValue(target)

    def _on_frame_slider(self, idx: int) -> None:
        self._seek_frame(idx)

    def _set_hold_compare(self, active: bool) -> None:
        self._hold_compare = active
        self._render_preview()

    def _schedule_preview(self) -> None:
        if self._cur_frame_bgr is not None:
            self._preview_timer.start()

    def _render_preview(self) -> None:
        if self._cur_frame_bgr is None:
            return
        params = self._current_params()
        w, h = self._cap_size
        ignored_all: list[tuple[float, float, float, float]] = []

        # Face detection + optional protagonist keep
        face_keep: list[tuple[float, float, float, float]] = []
        face_blur: list[tuple[float, float, float, float]] = []
        keep_scores: list[float] = []
        if params["blur_faces"] and self._detector is not None:
            fkey = (self._cur_frame_idx, params["score"])
            if fkey in self._face_cache:
                faces = self._face_cache[fkey]
            else:
                self._detector.setScoreThreshold(params["score"])
                _, faces = self._detector.detect(self._cur_frame_bgr)
                if len(self._face_cache) > 120:
                    self._face_cache.clear()
                self._face_cache[fkey] = faces
            rows, kept_all, ignored_f = bf.filter_faces_with_rows(faces, w, h, params["min_y"], params["min_size"])
            ignored_all.extend(ignored_f)
            if params["keep_target"] and self._refs:
                matcher = self._ensure_matcher()
                if matcher is not None:
                    matcher.ref_features = [r["feat"] for r in self._refs]
                    face_keep, face_blur, keep_scores = matcher.classify_faces(
                        self._cur_frame_bgr, rows, params["reid_thresh"]
                    )
                else:
                    face_blur = kept_all
            else:
                face_blur = kept_all

        # License plate detection
        plate_blur: list[tuple[float, float, float, float]] = []
        if params["plates"]:
            pd = self._ensure_plate_detector()
            if pd is not None:
                pkey = (self._cur_frame_idx, params["plate_score"])
                if pkey in self._plate_cache:
                    raw_plates = self._plate_cache[pkey]
                else:
                    raw_plates = pd.detect(self._cur_frame_bgr, conf_thresh=params["plate_score"])
                    if len(self._plate_cache) > 120:
                        self._plate_cache.clear()
                    self._plate_cache[pkey] = raw_plates
                plate_blur, ignored_p = bf.filter_plates(raw_plates, w, h, params["min_y"], params["min_size"])
                ignored_all.extend(ignored_p)

        show_orig = self.chk_original.isChecked() or self._hold_compare
        t = THEMES[self._theme_name]
        stats_parts = []
        if params["blur_faces"]:
            stats_parts.append(f"脸 {len(face_blur)}")
        if face_keep:
            stats_parts.append(f"保留 {len(face_keep)}")
        if params["plates"]:
            stats_parts.append(f"车牌 {len(plate_blur)}")
        if ignored_all:
            stats_parts.append(f"忽略 {len(ignored_all)}")

        if show_orig:
            disp = self._cur_frame_bgr
            self.lbl_stats.setText("原图 · " + "  ".join(stats_parts))
            self.lbl_stats.setStyleSheet(f"color: {t['warn_text']}; font-weight: 600; font-size: 12px;")
        else:
            disp = self._cur_frame_bgr.copy()
            for (x, y, bw, bh) in face_blur:
                bf.blur_region(disp, x, y, bw, bh, params["strength"], params["mosaic"], shape="ellipse")
            for (x, y, bw, bh) in plate_blur:
                bf.blur_region(disp, x, y, bw, bh, params["strength"], params["mosaic"], shape="rect")
            self.lbl_stats.setText("打码 · " + "  ".join(stats_parts))
            self.lbl_stats.setStyleSheet(f"color: {t['ok_text']}; font-weight: 600; font-size: 12px;")

        self.canvas.set_overlay_options(params["min_y"], self.chk_boxes.isChecked())
        self.canvas.set_frame(disp, face_blur, face_keep, keep_scores, plate_blur, ignored_all)

    # ---------- Batch Execution ----------

    def _set_running_ui(self, running: bool) -> None:
        self.btn_start.setVisible(not running)
        self.btn_stop.setVisible(running)
        self.btn_add_files.setEnabled(not running)
        self.btn_add_dir.setEnabled(not running)
        self.btn_remove.setEnabled(not running)
        self.btn_clear.setEnabled(not running)
        self.grp_modes.setEnabled(not running)
        self.grp_params.setEnabled(not running)
        self.grp_out.setEnabled(not running)

    def _on_start(self) -> None:
        if not self._queue:
            QMessageBox.information(self, "提示", "请先拖入或添加至少一个视频文件。")
            return
        params = self._current_params()
        if not params["blur_faces"] and not params["plates"]:
            QMessageBox.information(self, "提示", "请至少开启「打码人脸」或「打码车牌」。")
            return
        if params["keep_target"] and not self._refs:
            QMessageBox.information(self, "提示", "已开启「保留主角脸」，请先点击「截取当前帧主角」或「导入参考图」。")
            return

        jobs = []
        for row, entry in enumerate(self._queue):
            entry["status"] = "pending"
            entry["detail"] = ""
            self._update_row_ui(row)
            jobs.append((row, entry["src"], self._resolve_dst(entry)))

        self._set_running_ui(True)
        self.progress_bar.setValue(0)
        self.lbl_status.setText(f"开始处理 {len(jobs)} 个视频...")

        ref_feats = [r["feat"] for r in self._refs] if params["keep_target"] else []
        self._worker = BatchWorker(jobs, params, ref_feats)
        self._worker.item_status.connect(self._on_worker_item_status)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished_all.connect(self._on_worker_finished)
        self._worker.start()

    def _on_stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.lbl_status.setText("正在取消，清理临时文件...")
            self.btn_stop.setEnabled(False)

    def _on_worker_item_status(self, row: int, status: str, detail: str) -> None:
        if 0 <= row < len(self._queue):
            self._queue[row]["status"] = status
            self._queue[row]["detail"] = detail
            self._update_row_ui(row)

    def _on_worker_progress(self, cur: int, tot: int, text: str) -> None:
        self.progress_bar.setRange(0, tot)
        self.progress_bar.setValue(cur)
        if text:
            self.lbl_status.setText(text)

    def _on_worker_finished(self, done: int, total: int, cancelled: bool, last_out_dir: str) -> None:
        if last_out_dir:
            self._last_out_dir = last_out_dir
        self._set_running_ui(False)
        self.btn_stop.setEnabled(True)
        self._worker = None
        if cancelled:
            self.lbl_status.setText(f"已取消（已完成 {done}/{total} 个视频）")
        else:
            self.lbl_status.setText(f"全部处理完成：{done}/{total} 个视频")

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            reply = QMessageBox.question(
                self, "任务正在运行", "打码任务仍在进行中，确定要取消并退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._worker.cancel()
            self._worker.wait(5000)
        if self._cap is not None:
            self._cap.release()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    init_paths = [Path(arg) for arg in sys.argv[1:] if Path(arg).exists()]
    win = MainWindow(init_paths)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
