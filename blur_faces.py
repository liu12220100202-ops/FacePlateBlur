"""Local multi-mode video anonymizer for Premiere Pro preprocessing.

Supports:
  1. Multi-face soft blur / mosaic (OpenCV YuNet)
  2. License plate soft blur / mosaic (YOLOv8n ONNX via onnxruntime)
  3. Selective face blurring: keep target protagonist face(s) unblurred,
     blur everyone else (OpenCV SFace ReID + IOU track persistence)

CLI examples:
  python blur_faces.py input.mp4
  python blur_faces.py input.mp4 --plates
  python blur_faces.py input.mp4 --plate-only
  python blur_faces.py vlog.mp4 --keep-face me_front.jpg me_side.jpg --reid-thresh 0.36
  python blur_faces.py vlog.mp4 --plates --keep-face me.jpg --mosaic
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _search_roots() -> list[Path]:
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass).resolve())
    roots.append(Path(__file__).resolve().parent)
    return roots


def find_resource(*rel_paths: str) -> Path:
    for root in _search_roots():
        for rel in rel_paths:
            cand = root / rel
            if cand.exists():
                return cand
    return _search_roots()[0] / rel_paths[0]


def get_face_model_path() -> Path:
    return find_resource("face_detection_yunet_2023mar.onnx", "models/face_detection_yunet_2023mar.onnx")


def get_sface_model_path() -> Path:
    return find_resource("models/face_recognition_sface_2021dec.onnx", "face_recognition_sface_2021dec.onnx")


def get_plate_model_path() -> Path:
    return find_resource("models/license_plate_yolov8n.onnx", "license_plate_yolov8n.onnx")


def get_bin(name: str) -> str:
    exe = f"{name}.exe" if sys.platform == "win32" else name
    for root in _search_roots():
        for rel in (f"ffmpeg/{exe}", exe):
            cand = root / rel
            if cand.exists():
                return str(cand)
    return name


# Backwards-compatible alias for older callers
MODEL_PATH = get_face_model_path()


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1e-6, union)


def blur_region(
    out: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
    strength: float,
    mosaic: bool,
    shape: str = "ellipse",
) -> None:
    H, W = out.shape[:2]
    if shape == "rect":
        pad_x, pad_y = w * 0.14, h * 0.20
    else:
        pad_x, pad_y = w * 0.28, h * 0.30
    x1, y1 = max(0, int(x - pad_x)), max(0, int(y - pad_y))
    x2, y2 = min(W, int(x + w + pad_x)), min(H, int(y + h + pad_y))
    rw, rh = x2 - x1, y2 - y1
    if rw < 6 or rh < 6:
        return
    roi = out[y1:y2, x1:x2]
    if mosaic:
        blocks = max(3, int(round(8 / max(0.3, strength))))
        small = cv2.resize(roi, (blocks, max(2, int(blocks * rh / rw))), interpolation=cv2.INTER_LINEAR)
        effect = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        k = max(21, int(max(rw, rh) * strength) | 1)
        effect = cv2.GaussianBlur(roi, (k, k), 0)

    mask = np.zeros((rh, rw), dtype=np.float32)
    if shape == "rect":
        cv2.rectangle(mask, (int(rw * 0.05), int(rh * 0.06)), (int(rw * 0.95), int(rh * 0.94)), 1.0, -1)
        mk = max(5, int(min(rw, rh) * 0.22) | 1)
    else:
        cv2.ellipse(mask, (rw // 2, rh // 2), (max(1, int(rw * 0.44)), max(1, int(rh * 0.46))), 0, 0, 360, 1.0, -1)
        mk = max(7, int(min(rw, rh) * 0.25) | 1)
    mask = cv2.GaussianBlur(mask, (mk, mk), 0)[..., None]
    out[y1:y2, x1:x2] = (effect * mask + roi * (1.0 - mask)).astype(np.uint8)


def filter_faces_with_rows(
    faces: np.ndarray | None, W: int, H: int, min_y: float, min_size: int
) -> tuple[list[np.ndarray], list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    kept_rows: list[np.ndarray] = []
    kept_boxes: list[tuple[float, float, float, float]] = []
    ignored_boxes: list[tuple[float, float, float, float]] = []
    if faces is None:
        return kept_rows, kept_boxes, ignored_boxes
    for f in faces:
        x, y, w, h = float(f[0]), float(f[1]), float(f[2]), float(f[3])
        if y + h * 0.5 < H * min_y or w < min_size or h < min_size or w > W * 0.6 or h > H * 0.8:
            ignored_boxes.append((x, y, w, h))
        else:
            kept_rows.append(f)
            kept_boxes.append((x, y, w, h))
    return kept_rows, kept_boxes, ignored_boxes


def filter_faces(
    faces: np.ndarray | None, W: int, H: int, min_y: float, min_size: int
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    _, kept, ignored = filter_faces_with_rows(faces, W, H, min_y, min_size)
    return kept, ignored


class FaceMatcher:
    """SFace ReID helper pairing directly with YuNet 5-point landmarks."""

    def __init__(self, model_path: Path | None = None):
        path = model_path or get_sface_model_path()
        if not path.exists():
            raise FileNotFoundError(f"Missing SFace model: {path}")
        self.recognizer = cv2.FaceRecognizerSF.create(str(path), "")
        self.ref_features: list[np.ndarray] = []

    def clear_refs(self) -> None:
        self.ref_features.clear()

    def feature_from_row(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face_row)
        return self.recognizer.feature(aligned)

    def add_ref_feature(self, feat: np.ndarray) -> None:
        self.ref_features.append(feat)

    def extract_largest_face_feature(self, img: np.ndarray, score: float = 0.40) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
        face_model = get_face_model_path()
        if not face_model.exists():
            raise FileNotFoundError(f"Missing YuNet model: {face_model}")
        h, w = img.shape[:2]
        # Downscale huge portrait photos for faster, cleaner YuNet detection
        max_side = 1280
        scale = 1.0
        work = img
        if max(h, w) > max_side:
            scale = max_side / max(h, w)
            work = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        wh, ww = work.shape[:2]
        det = cv2.FaceDetectorYN.create(str(face_model), "", (ww, wh), score, 0.35, 50)
        _, faces = det.detect(work)
        if faces is None or len(faces) == 0:
            return None
        best = max(faces, key=lambda r: float(r[2]) * float(r[3]) * float(r[14]))
        feat = self.feature_from_row(work, best)
        box = (float(best[0]) / scale, float(best[1]) / scale, float(best[2]) / scale, float(best[3]) / scale)
        return feat, box

    def max_similarity(self, feat: np.ndarray) -> float:
        if not self.ref_features:
            return -1.0
        best = -1.0
        for ref in self.ref_features:
            sim = float(self.recognizer.match(ref, feat, cv2.FaceRecognizerSF_FR_COSINE))
            if sim > best:
                best = sim
        return best

    def classify_faces(
        self,
        frame: np.ndarray,
        face_rows: list[np.ndarray],
        threshold: float,
        active_tracks: list[list] | None = None,
        iou_thresh: float = 0.35,
    ) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]], list[float]]:
        """Split faces into (keep_boxes, blur_boxes, keep_scores)."""
        if not self.ref_features or not face_rows:
            boxes = [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in face_rows]
            return [], boxes, []

        keep_boxes: list[tuple[float, float, float, float]] = []
        blur_boxes: list[tuple[float, float, float, float]] = []
        keep_scores: list[float] = []
        for row in face_rows:
            box = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            feat = self.feature_from_row(frame, row)
            sim = self.max_similarity(feat)
            matched = sim >= threshold
            if not matched and active_tracks:
                matched = any(box_iou(box, t[0]) >= iou_thresh for t in active_tracks)
            if matched:
                keep_boxes.append(box)
                keep_scores.append(sim)
            else:
                blur_boxes.append(box)
        return keep_boxes, blur_boxes, keep_scores


class PlateDetector:
    """YOLOv8n ONNX license plate detector powered by onnxruntime (no torch/ultralytics required)."""

    def __init__(self, model_path: Path | None = None):
        import onnxruntime as ort

        path = model_path or get_plate_model_path()
        if not path.exists():
            raise FileNotFoundError(f"Missing plate model: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        ih = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 640
        iw = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else 640
        self.in_h, self.in_w = int(ih), int(iw)

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = img.shape[:2]
        r = min(self.in_w / w, self.in_h / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw = (self.in_w - nw) / 2.0
        dh = (self.in_h - nh) / 2.0
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, float(left), float(top)

    def detect(
        self, frame: np.ndarray, conf_thresh: float = 0.30, iou_thresh: float = 0.45
    ) -> list[tuple[float, float, float, float, float]]:
        """Returns list of (x, y, w, h, conf) in original frame coordinates."""
        orig_h, orig_w = frame.shape[:2]
        canvas, r, pad_x, pad_y = self._letterbox(frame)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        preds = self.session.run(None, {self.input_name: blob})[0]
        if preds.ndim == 3:
            preds = preds[0]
        # YOLOv8 outputs (4 + C, N); transpose if (N, 4 + C)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T
        if preds.shape[1] < 5:
            return []

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        scores = preds[:, 4:].max(axis=1) if preds.shape[1] > 5 else preds[:, 4]
        mask = scores >= conf_thresh
        if not np.any(mask):
            return []

        cx, cy, bw, bh, scores = cx[mask], cy[mask], bw[mask], bh[mask], scores[mask]
        x1 = (cx - bw * 0.5 - pad_x) / r
        y1 = (cy - bh * 0.5 - pad_y) / r
        w = bw / r
        h = bh / r

        boxes_xywh = [[float(x1[i]), float(y1[i]), float(w[i]), float(h[i])] for i in range(len(scores))]
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores.astype(float).tolist(), float(conf_thresh), float(iou_thresh))
        if len(indices) == 0:
            return []

        out: list[tuple[float, float, float, float, float]] = []
        for idx in np.array(indices).flatten():
            bx, by, b_w, b_h = boxes_xywh[idx]
            bx = max(0.0, min(orig_w - 1.0, bx))
            by = max(0.0, min(orig_h - 1.0, by))
            b_w = max(0.0, min(orig_w - bx, b_w))
            b_h = max(0.0, min(orig_h - by, b_h))
            out.append((bx, by, b_w, b_h, float(scores[idx])))
        return out


def filter_plates(
    plates: list[tuple[float, float, float, float, float]],
    W: int,
    H: int,
    min_y: float = 0.0,
    min_size: int = 12,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    kept: list[tuple[float, float, float, float]] = []
    ignored: list[tuple[float, float, float, float]] = []
    for (x, y, w, h, _conf) in plates:
        # License plates are wide rectangles, so allow thinner height down to ~5px when width >= min_size
        if y + h * 0.5 < H * min_y or w < min_size or h < max(5, min_size * 0.35) or w > W * 0.8 or h > H * 0.5:
            ignored.append((x, y, w, h))
        else:
            kept.append((x, y, w, h))
    return kept, ignored


def has_audio(path: Path) -> bool:
    p = subprocess.run(
        [get_bin("ffprobe"), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, creationflags=_NO_WINDOW
    )
    return bool(p.stdout.strip())


def _update_keep_tracks(tracks: list[list], keep_boxes: list[tuple[float, float, float, float]], keep_hold: int) -> list[list]:
    updated: list[list] = []
    for (bx, ttl) in tracks:
        if ttl > 1:
            updated.append([bx, ttl - 1])
    for kb in keep_boxes:
        replaced = False
        for t in updated:
            if box_iou(kb, t[0]) >= 0.30:
                t[0] = kb
                t[1] = max(1, keep_hold)
                replaced = True
                break
        if not replaced:
            updated.append([kb, max(1, keep_hold)])
    return updated


def process_video(
    src: Path,
    dst: Path,
    args: argparse.Namespace,
    on_progress: Callable[[str, int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    ref_features: list[np.ndarray] | None = None,
) -> dict | None:
    blur_faces_on = bool(getattr(args, "blur_faces", True))
    blur_plates_on = bool(getattr(args, "plates", False))
    keep_target_on = bool(getattr(args, "keep_target", False))
    plate_score = float(getattr(args, "plate_score", 0.30))
    reid_thresh = float(getattr(args, "reid_thresh", 0.36))
    keep_hold = int(getattr(args, "keep_hold", 12))

    if not blur_faces_on and not blur_plates_on:
        raise ValueError("Enable at least one target: faces or license plates.")

    face_model = get_face_model_path()
    if blur_faces_on and not face_model.exists():
        raise FileNotFoundError(f"Missing YuNet model: {face_model}")

    plate_detector = PlateDetector() if blur_plates_on else None

    matcher: FaceMatcher | None = None
    if blur_faces_on and keep_target_on:
        feats = list(ref_features or [])
        keep_paths = getattr(args, "keep_face", None) or []
        if keep_paths or feats:
            matcher = FaceMatcher()
            for f in feats:
                matcher.add_ref_feature(f)
            for kp in keep_paths:
                img = imread_unicode(Path(kp))
                if img is not None:
                    ext = matcher.extract_largest_face_feature(img)
                    if ext is not None:
                        matcher.add_ref_feature(ext[0])
            if not matcher.ref_features:
                raise RuntimeError("No valid protagonist face found in provided reference image(s).")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_est = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    detector = cv2.FaceDetectorYN.create(str(face_model), "", (W, H), args.score, 0.35, 200) if blur_faces_on else None

    frames: list[np.ndarray] = []
    face_blur_boxes: list[list[tuple[float, float, float, float]]] = []
    face_keep_boxes: list[list[tuple[float, float, float, float]]] = []
    plate_blur_boxes: list[list[tuple[float, float, float, float]]] = []
    active_tracks: list[list] = []

    while True:
        if should_cancel and should_cancel():
            cap.release()
            return None
        ok, frame = cap.read()
        if not ok:
            break

        k_boxes: list[tuple[float, float, float, float]] = []
        b_boxes: list[tuple[float, float, float, float]] = []
        if detector is not None:
            _, faces = detector.detect(frame)
            rows, kept_all, _ = filter_faces_with_rows(faces, W, H, args.min_y, args.min_size)
            if matcher is not None and matcher.ref_features:
                k_boxes, b_boxes, _ = matcher.classify_faces(frame, rows, reid_thresh, active_tracks)
                active_tracks = _update_keep_tracks(active_tracks, k_boxes, keep_hold)
            else:
                b_boxes = kept_all

        p_boxes: list[tuple[float, float, float, float]] = []
        if plate_detector is not None:
            raw_plates = plate_detector.detect(frame, conf_thresh=plate_score)
            p_boxes, _ = filter_plates(raw_plates, W, H, args.min_y, args.min_size)

        frames.append(frame)
        face_keep_boxes.append(k_boxes)
        face_blur_boxes.append(b_boxes)
        plate_blur_boxes.append(p_boxes)
        if on_progress:
            on_progress("detect", len(frames), max(total_est, len(frames)))
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from: {src}")

    # ponytail: keeps all frames in RAM for temporal hold; fine for short clips (<15s 1080p),
    # upgrade to a ring-buffer of (2*hold+1) frames for long 4K footage.
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tmp_vid = Path(tf.name)
    try:
        writer = cv2.VideoWriter(str(tmp_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        total = len(frames)
        for i, frame in enumerate(frames):
            if should_cancel and should_cancel():
                writer.release()
                return None
            lo, hi = max(0, i - args.hold), min(total, i + args.hold + 1)
            merged_faces = [b for j in range(lo, hi) for b in face_blur_boxes[j]]
            # Never let a temporally held bystander box smear across the protagonist's kept face
            cur_keeps = face_keep_boxes[i]
            if cur_keeps:
                merged_faces = [b for b in merged_faces if all(box_iou(b, kb) < 0.25 for kb in cur_keeps)]
            merged_plates = [b for j in range(lo, hi) for b in plate_blur_boxes[j]]

            out = frame.copy()
            for (x, y, w, h) in merged_faces:
                blur_region(out, x, y, w, h, args.strength, args.mosaic, shape="ellipse")
            for (x, y, w, h) in merged_plates:
                blur_region(out, x, y, w, h, args.strength, args.mosaic, shape="rect")
            writer.write(out)
            if on_progress:
                on_progress("render", i + 1, total)
        writer.release()

        if should_cancel and should_cancel():
            return None
        if on_progress:
            on_progress("encode", total, total)

        cmd = [get_bin("ffmpeg"), "-y", "-i", str(tmp_vid)]
        if has_audio(src):
            cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
        else:
            cmd += ["-map", "0:v:0"]
        cmd += [
            "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", str(dst)
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    finally:
        tmp_vid.unlink(missing_ok=True)

    avg_faces = sum(len(b) for b in face_blur_boxes) / len(frames)
    avg_plates = sum(len(b) for b in plate_blur_boxes) / len(frames)
    avg_kept = sum(len(b) for b in face_keep_boxes) / len(frames)
    result = {
        "ok": True,
        "src": str(src),
        "dst": str(dst),
        "frames": len(frames),
        "avg_faces": round(avg_faces, 1),
        "avg_plates": round(avg_plates, 1),
        "avg_kept": round(avg_kept, 1),
    }
    print(json.dumps(result, ensure_ascii=False))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Auto-blur faces and license plates with optional protagonist keep (Pr-ready).")
    p.add_argument("input", help="Input video file or directory")
    p.add_argument("-o", "--out", help="Output file (for single input) or directory")
    p.add_argument("--score", type=float, default=0.42, help="Face detection threshold (default 0.42)")
    p.add_argument("--plates", action="store_true", help="Also detect and blur license plates (YOLOv8n ONNX)")
    p.add_argument("--plate-only", action="store_true", help="Only blur license plates (disable face blur)")
    p.add_argument("--plate-score", type=float, default=0.30, help="Plate detection threshold (default 0.30)")
    p.add_argument("--keep-face", nargs="+", default=[], help="Reference photo path(s) of protagonist face to keep unblurred")
    p.add_argument("--reid-thresh", type=float, default=0.36, help="SFace cosine similarity threshold (default 0.36)")
    p.add_argument("--keep-hold", type=int, default=12, help="Keep protagonist track grace frames (default 12)")
    p.add_argument("--strength", type=float, default=0.70, help="Blur strength multiplier (default 0.70)")
    p.add_argument("--hold", type=int, default=1, help="Temporal hold frames on each side (default 1)")
    p.add_argument("--min-y", type=float, default=0.0, help="Ignore detections above this vertical ratio")
    p.add_argument("--min-size", type=int, default=12, help="Minimum face/plate width in px (default 12)")
    p.add_argument("--mosaic", action="store_true", help="Use mosaic pixelation instead of soft Gaussian blur")
    p.add_argument("--crf", type=int, default=15, help="H.264 CRF quality (default 15, lower=sharper)")
    args = p.parse_args()

    args.blur_faces = not args.plate_only
    args.plates = bool(args.plates or args.plate_only)
    args.keep_target = bool(args.keep_face)

    inp = Path(args.input).resolve()
    if inp.is_file():
        dst = Path(args.out).resolve() if args.out else inp.with_name(f"{inp.stem}_blurred.mp4")
        process_video(inp, dst, args)
    elif inp.is_dir():
        out_dir = Path(args.out).resolve() if args.out else inp / "blurred"
        for f in sorted(inp.iterdir()):
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS:
                process_video(f, out_dir / f"{f.stem}_blurred.mp4", args)
    else:
        raise FileNotFoundError(f"Input not found: {inp}")


if __name__ == "__main__":
    main()
