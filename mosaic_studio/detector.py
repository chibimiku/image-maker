"""本地自动识别：NudeNet 320n（ONNX Runtime）与区域换算。

模型来自 notAI-tech/NudeNet v3.4（MIT），输入 320×320 RGB 图像，
输出 YOLOv8 风格张量 ``(1, 22, 2100)``：4 个框参数 + 18 个类别分数。
推理完全在本机完成，不上传图片。
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import onnxruntime as ort

from .core import Region

MODEL_SIZE = 320

LABELS: tuple[str, ...] = (
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
)

LABEL_ZH: dict[str, str] = {
    "FEMALE_GENITALIA_COVERED": "女性生殖器（遮挡）",
    "FEMALE_GENITALIA_EXPOSED": "女性生殖器（暴露）",
    "MALE_GENITALIA_EXPOSED": "男性生殖器（暴露）",
    "ANUS_EXPOSED": "肛门（暴露）",
    "ANUS_COVERED": "肛门（遮挡）",
    "FEMALE_BREAST_EXPOSED": "女性胸部（暴露）",
    "FEMALE_BREAST_COVERED": "女性胸部（遮挡）",
    "MALE_BREAST_EXPOSED": "男性胸部（暴露）",
    "BUTTOCKS_EXPOSED": "臀部（暴露）",
    "BUTTOCKS_COVERED": "臀部（遮挡）",
}

SCOPE_GENITAL = "genital"
SCOPE_GENITAL_EXPOSED = "genital_exposed"
SCOPE_ALL = "all"

SCOPE_CHOICES: tuple[tuple[str, str], ...] = (
    (SCOPE_GENITAL, "性器官 + 肛门（含遮挡，推荐）"),
    (SCOPE_GENITAL_EXPOSED, "仅暴露的性器官 + 肛门"),
    (SCOPE_ALL, "所有敏感部位（含胸、臀）"),
)

GENITAL_ANUS_CLASSES: frozenset[str] = frozenset(
    {
        "FEMALE_GENITALIA_COVERED",
        "FEMALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED",
        "ANUS_COVERED",
    }
)
GENITAL_ANUS_EXPOSED_CLASSES: frozenset[str] = frozenset(
    {
        "FEMALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED",
    }
)
SENSITIVE_CLASSES: frozenset[str] = GENITAL_ANUS_CLASSES | frozenset(
    {
        "FEMALE_BREAST_EXPOSED",
        "FEMALE_BREAST_COVERED",
        "MALE_BREAST_EXPOSED",
        "BUTTOCKS_EXPOSED",
        "BUTTOCKS_COVERED",
    }
)

SCOPE_CLASSES: dict[str, frozenset[str]] = {
    SCOPE_GENITAL: GENITAL_ANUS_CLASSES,
    SCOPE_GENITAL_EXPOSED: GENITAL_ANUS_EXPOSED_CLASSES,
    SCOPE_ALL: SENSITIVE_CLASSES,
}


@dataclass(frozen=True, slots=True)
class Detection:
    label: str
    score: float
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def zh_label(self) -> str:
        return LABEL_ZH.get(self.label, self.label)


def classes_for_scope(scope: str) -> frozenset[str]:
    return SCOPE_CLASSES.get(scope, GENITAL_ANUS_CLASSES)


def default_model_path() -> Path:
    env_path = os.environ.get("MOSAIC_NUDENET_MODEL", "").strip()
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    project_root = Path(__file__).resolve().parent.parent
    candidates.extend(
        [
            project_root / "models" / "nudenet" / "320n.onnx",
            Path.cwd() / "models" / "nudenet" / "320n.onnx",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "找不到自动识别模型 320n.onnx。请把它放到 "
        f"{project_root / 'models' / 'nudenet' / '320n.onnx'}，"
        "或设置环境变量 MOSAIC_NUDENET_MODEL 指向模型文件。"
    )


def preprocess_rgb(rgb: np.ndarray, model_size: int = MODEL_SIZE) -> tuple[np.ndarray, float]:
    """按 NudeNet 训练时的方形补边方式预处理，返回 NCHW float 输入与缩放系数。"""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"自动识别需要 RGB 图像，实际形状为 {arr.shape}")
    arr = arr[..., :3]
    height, width = arr.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("空图像不能识别")

    max_size = max(height, width)
    square = np.zeros((max_size, max_size, 3), dtype=np.uint8)
    square[:height, :width] = arr
    resized = cv2.resize(square, (model_size, model_size), interpolation=cv2.INTER_LINEAR)
    blob = resized.transpose(2, 0, 1).astype(np.float32)[None, ...] / 255.0
    return np.ascontiguousarray(blob), max_size / float(model_size)


def decode_detections(
    output: np.ndarray,
    *,
    image_width: int,
    image_height: int,
    scale: float,
    score_threshold: float = 0.35,
    nms_iou: float = 0.45,
) -> list[Detection]:
    """把模型输出解码为原图像素坐标下的检测框。"""
    arr = np.asarray(output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"无法解析模型输出形状 {arr.shape}")

    columns = 4 + len(LABELS)
    if arr.shape[1] != columns:
        if arr.shape[0] == columns:
            arr = arr.T
        else:
            raise ValueError(f"模型输出列数应为 {columns}，实际形状 {arr.shape}")

    scores_all = arr[:, 4:columns]
    class_ids = np.argmax(scores_all, axis=1)
    scores = scores_all[np.arange(arr.shape[0]), class_ids]
    keep = scores >= float(score_threshold)
    if not np.any(keep):
        return []

    boxes_xywh: list[list[float]] = []
    scores_list: list[float] = []
    class_list: list[int] = []
    for row, score, class_id in zip(arr[keep], scores[keep], class_ids[keep]):
        cx, cy, bw, bh = (float(v) for v in row[:4])
        if bw <= 0 or bh <= 0:
            continue
        boxes_xywh.append([cx - bw / 2.0, cy - bh / 2.0, bw, bh])
        scores_list.append(float(score))
        class_list.append(int(class_id))
    if not boxes_xywh:
        return []

    indices = cv2.dnn.NMSBoxes(
        boxes_xywh,
        scores_list,
        float(score_threshold),
        float(nms_iou),
    )
    if indices is None:
        return []
    flat_indices = np.asarray(indices).reshape(-1)

    detections: list[Detection] = []
    for index in flat_indices:
        index = int(index)
        x, y, w, h = boxes_xywh[index]
        left = int(round(x * scale))
        top = int(round(y * scale))
        right = int(round((x + w) * scale))
        bottom = int(round((y + h) * scale))
        left = min(max(left, 0), image_width)
        top = min(max(top, 0), image_height)
        right = min(max(right, 0), image_width)
        bottom = min(max(bottom, 0), image_height)
        if right <= left or bottom <= top:
            continue
        detections.append(
            Detection(
                label=LABELS[class_list[index]],
                score=scores_list[index],
                left=left,
                top=top,
                right=right,
                bottom=bottom,
            )
        )
    detections.sort(key=lambda item: item.score, reverse=True)
    return detections


class NudeNetDetector:
    """ONNX Runtime CPU 推理封装；``detect`` 可在线程中调用。"""

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        *,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else default_model_path()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到自动识别模型: {self.model_path}")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        self._lock = threading.Lock()

    def detect(
        self,
        rgb: np.ndarray,
        *,
        score_threshold: float = 0.35,
        nms_iou: float = 0.45,
    ) -> list[Detection]:
        if not 0.0 <= float(score_threshold) <= 1.0:
            raise ValueError("置信度阈值必须在 0 到 1 之间")
        height, width = np.asarray(rgb).shape[:2]
        blob, scale = preprocess_rgb(rgb)
        with self._lock:
            outputs = self._session.run([self._output_name], {self._input_name: blob})
        return decode_detections(
            outputs[0],
            image_width=int(width),
            image_height=int(height),
            scale=scale,
            score_threshold=float(score_threshold),
            nms_iou=float(nms_iou),
        )


_DETECTOR: NudeNetDetector | None = None
_DETECTOR_LOCK = threading.Lock()
_DETECTOR_PATH: Path | None = None


def get_detector(model_path: str | os.PathLike[str] | None = None) -> NudeNetDetector:
    """复用已加载的 ONNX Session，避免每次识别都重新加载 12MB 模型。"""
    global _DETECTOR, _DETECTOR_PATH
    resolved = Path(model_path) if model_path else None
    with _DETECTOR_LOCK:
        if _DETECTOR is not None and (resolved is None or resolved == _DETECTOR_PATH):
            return _DETECTOR
        detector = NudeNetDetector(resolved)
        _DETECTOR = detector
        _DETECTOR_PATH = detector.model_path
        return detector


def _overlap_fraction(candidate: Region, other: Region) -> float:
    left = max(candidate.left, other.left)
    top = max(candidate.top, other.top)
    right = min(candidate.right, other.right)
    bottom = min(candidate.bottom, other.bottom)
    if right <= left or bottom <= top:
        return 0.0
    return ((right - left) * (bottom - top)) / float(candidate.area)


def regions_from_detections(
    detections: Iterable[Detection],
    *,
    image_width: int,
    image_height: int,
    classes: Iterable[str],
    margin_ratio: float = 0.08,
    min_size: int = 16,
    existing: Sequence[Region] = (),
) -> tuple[list[Region], int, int]:
    """把检测框转换为马赛克区域（带外扩和最小尺寸），跳过与已有区域高度重叠者。

    返回 ``(新增区域, 命中目标数, 跳过数)``。
    """
    target_classes = set(classes)
    accepted: list[Region] = []
    matched = 0
    skipped = 0
    margin_ratio = max(0.0, float(margin_ratio))
    min_size = max(1, int(min_size))

    for detection in detections:
        if detection.label not in target_classes:
            continue
        matched += 1
        width = detection.right - detection.left
        height = detection.bottom - detection.top
        pad_x = int(round(width * margin_ratio))
        pad_y = int(round(height * margin_ratio))
        left = detection.left - pad_x
        top = detection.top - pad_y
        right = detection.right + pad_x
        bottom = detection.bottom + pad_y

        if right - left < min_size:
            center_x = (left + right) / 2.0
            left = int(round(center_x - min_size / 2.0))
            right = left + min_size
        if bottom - top < min_size:
            center_y = (top + bottom) / 2.0
            top = int(round(center_y - min_size / 2.0))
            bottom = top + min_size

        region = Region(
            left=left,
            top=top,
            right=right,
            bottom=bottom,
            label=LABEL_ZH.get(detection.label, detection.label),
            source="auto",
            score=float(detection.score),
        ).clipped(image_width, image_height)
        if region is None:
            skipped += 1
            continue
        if any(_overlap_fraction(region, other) >= 0.70 for other in (*existing, *accepted)):
            skipped += 1
            continue
        accepted.append(region)

    return accepted, matched, skipped
