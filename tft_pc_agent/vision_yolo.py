# -*- coding: utf-8 -*-
"""Agent B / Phase 2：Stage-1 星级/法球/掉落物检测封装与格位吸附。

- 真实权重：YOLOv11n 导出的 ONNX（类别 ``star1/star2/star3/orb/anvil``），
  用 onnxruntime CPU（或显式指定的 CUDA provider）推理；
- 无权重时构造即抛出带修复建议的 ``FileNotFoundError``，**不伪造检测结果**；
- letterbox、NMS、bbox 反变换、格位最近中心吸附均为可独立单测的纯函数；
- 坐标空间与 ARCH 一致：逻辑 1280×720；layout 的格心按当前帧尺寸缩放。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # cv2 是 p2venv 已装依赖；延迟导入，纯函数单测可不依赖图像解码。
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

LOGICAL_WIDTH = 1280
LOGICAL_HEIGHT = 720
DEFAULT_CLASS_NAMES = ("star1", "star2", "star3", "orb", "anvil")
STAR_CLASSES = frozenset({"star1", "star2", "star3"})

# 逻辑像素下的默认吸附半径（星级锚点位于单位血条上方，略偏离格心）。
DEFAULT_ASSIGN_RADIUS_LOGICAL = 78.0


# ---------------------------------------------------------------------------
# 纯几何/后处理函数
# ---------------------------------------------------------------------------

def letterbox(image: np.ndarray,
              new_shape: Tuple[int, int] = (960, 960),
              color: Tuple[int, int, int] = (114, 114, 114),
              scaleup: bool = True) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """等比缩放并填充到 ``new_shape=(h,w)``。

    返回 ``(padded, ratio, (dw, dh))``；``dw/dh`` 是填充像素（相对原图）。
    """
    if image is None:
        raise ValueError("image is None")
    h, w = image.shape[:2]
    target_h, target_w = new_shape
    ratio = min(target_w / w, target_h / h)
    if not scaleup:
        ratio = min(ratio, 1.0)
    new_w = int(round(w * ratio))
    new_h = int(round(h * ratio))
    if (new_w, new_h) != (w, h):
        if cv2 is None:  # pragma: no cover
            raise RuntimeError("cv2 required for resize")
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image
    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if cv2 is None:  # pragma: no cover
        raise RuntimeError("cv2 required for padding")
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color,
    )
    return padded, ratio, (dw, dh)


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter_w = max(0.0, xb - xa)
    inter_h = max(0.0, yb - ya)
    inter = inter_w * inter_h
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(detections: List[Dict[str, Any]], iou_threshold: float = 0.45) -> List[Dict[str, Any]]:
    """按类别分组的贪心 NMS；输入/输出为 ``{bbox:[x1,y1,x2,y2],score,cls_id,cls}``。"""
    if not detections:
        return []
    by_class: Dict[int, List[Dict[str, Any]]] = {}
    for d in detections:
        by_class.setdefault(int(d.get("cls_id", 0)), []).append(d)

    keep: List[Dict[str, Any]] = []
    for cls_id, group in by_class.items():
        group.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
        suppressed = [False] * len(group)
        for i, det in enumerate(group):
            if suppressed[i]:
                continue
            keep.append(det)
            for j in range(i + 1, len(group)):
                if suppressed[j]:
                    continue
                if box_iou(det["bbox"], group[j]["bbox"]) >= iou_threshold:
                    suppressed[j] = True
    return keep


def scale_boxes_to_original(boxes: np.ndarray,
                           ratio: float,
                           pad: Tuple[float, float],
                           frame_shape: Tuple[int, ...]) -> np.ndarray:
    """把 letterbox 后坐标反变换回原图，并裁剪到图像范围。"""
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    dw, dh = pad
    out = np.asarray(boxes, dtype=np.float32).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - dw) / ratio
    out[:, [1, 3]] = (out[:, [1, 3]] - dh) / ratio
    h, w = frame_shape[0], frame_shape[1]
    out[:, 0] = np.clip(out[:, 0], 0, w - 1)
    out[:, 1] = np.clip(out[:, 1], 0, h - 1)
    out[:, 2] = np.clip(out[:, 2], 0, w - 1)
    out[:, 3] = np.clip(out[:, 3], 0, h - 1)
    return out


def _frame_wh(frame_shape: Any) -> Tuple[int, int]:
    if frame_shape is None:
        return LOGICAL_WIDTH, LOGICAL_HEIGHT
    if isinstance(frame_shape, (tuple, list)) and len(frame_shape) >= 2:
        # 约定 (h, w[, c])
        return int(frame_shape[1]), int(frame_shape[0])
    if isinstance(frame_shape, dict):
        return int(frame_shape.get("w", frame_shape.get("width", LOGICAL_WIDTH))), \
               int(frame_shape.get("h", frame_shape.get("height", LOGICAL_HEIGHT)))
    return LOGICAL_WIDTH, LOGICAL_HEIGHT


def _slot_centers(layout: Any, frame_shape: Any) -> List[Dict[str, Any]]:
    """枚举 board 28 格 + bench 9 格；layout 由 Agent A 提供（duck-typed）。"""
    centers: List[Dict[str, Any]] = []
    for r in range(1, 5):
        for c in range(1, 8):
            try:
                x, y = layout.board_cell(r, c, frame_shape)
                centers.append({"kind": "board", "key": (r, c), "cx": float(x), "cy": float(y)})
            except Exception:
                continue
    for i in range(9):
        try:
            x, y = layout.bench_slot(i, frame_shape)
            centers.append({"kind": "bench", "key": i, "cx": float(x), "cy": float(y)})
        except Exception:
            continue
    return centers


def map_to_slots(detections: Sequence[Dict[str, Any]],
                 layout: Any,
                 frame_shape: Any,
                 radius_logical: float = DEFAULT_ASSIGN_RADIUS_LOGICAL) -> Dict[str, Any]:
    """把检测框按最近格心吸附到 board/bench；orb/anvil 单独收集。

    吸附策略：
    - 仅 star1/star2/star3 参与格位占用；orb/anvil 进入独立列表；
    - 按检测分数降序贪心分配，一个格位最多保留一个最高分锚点；
    - 距离阈值按帧宽相对 1280 逻辑宽缩放（物理 2× 时半径同步 ×2）。

    返回结构（ARCH/任务约定）：
    ``{"board": {(r,c): det}, "bench": {i: det},
       "orbs": [(cx,cy,score)], "anvils": [...], "unmatched": [...]}``
    """
    width, _ = _frame_wh(frame_shape)
    scale = width / float(LOGICAL_WIDTH) if width else 1.0
    radius = float(radius_logical) * scale

    grid: Dict[str, Dict[Any, Dict[str, Any]]] = {"board": {}, "bench": {}}
    orbs: List[Tuple[float, float, float]] = []
    anvils: List[Tuple[float, float, float]] = []
    unmatched: List[Dict[str, Any]] = []

    centers = _slot_centers(layout, frame_shape)
    if not centers:
        # layout 不可用时退化为空吸附，保留原始检测，避免编造格位。
        for det in detections or []:
            cls = str(det.get("cls") or "")
            cx, cy = _det_center(det)
            if cls == "orb":
                orbs.append((cx, cy, float(det.get("score", 0.0))))
            elif cls == "anvil":
                anvils.append((cx, cy, float(det.get("score", 0.0))))
            else:
                unmatched.append(det)
        return {"board": {}, "bench": {}, "orbs": orbs, "anvils": anvils,
                "unmatched": unmatched, "radius_px": radius}

    candidates: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for det in detections or []:
        cls = str(det.get("cls") or "")
        cx, cy = _det_center(det)
        score = float(det.get("score", 0.0))
        if cls == "orb":
            orbs.append((cx, cy, score))
            continue
        if cls == "anvil":
            anvils.append((cx, cy, score))
            continue
        if cls not in STAR_CLASSES:
            unmatched.append(det)
            continue

        best = None
        best_dist = radius
        for cell in centers:
            d = ((cx - cell["cx"]) ** 2 + (cy - cell["cy"]) ** 2) ** 0.5
            if d <= best_dist:
                best_dist = d
                best = cell
        if best is None:
            unmatched.append(det)
            continue
        candidates.append((score, det, best))

    # 高分优先，且每个格位只保留一个（同格重复星标由 NMS/最高分处理）。
    candidates.sort(key=lambda x: x[0], reverse=True)
    occupied_keys = set()
    for score, det, cell in candidates:
        slot_id = (cell["kind"], cell["key"])
        if slot_id in occupied_keys:
            continue
        occupied_keys.add(slot_id)
        record = {
            "cx": float(det.get("cx", _det_center(det)[0])),
            "cy": float(det.get("cy", _det_center(det)[1])),
            "score": score,
            "cls": det.get("cls"),
            "cls_id": det.get("cls_id"),
            "star": _star_from_cls(det.get("cls")),
            "bbox": list(det.get("bbox", [])),
            "distance_px": float(
                ((det.get("cx", _det_center(det)[0]) - cell["cx"]) ** 2 +
                 (det.get("cy", _det_center(det)[1]) - cell["cy"]) ** 2) ** 0.5
            ),
        }
        grid[cell["kind"]][cell["key"]] = record

    return {
        "board": grid["board"],
        "bench": grid["bench"],
        "orbs": orbs,
        "anvils": anvils,
        "unmatched": unmatched,
        "radius_px": radius,
    }


def _det_center(det: Dict[str, Any]) -> Tuple[float, float]:
    if "cx" in det and "cy" in det:
        return float(det["cx"]), float(det["cy"])
    x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
    return (float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0


def _star_from_cls(cls: Any) -> Optional[int]:
    import re
    m = re.search(r"star\s*([123])", str(cls or ""))
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# 检测器封装
# ---------------------------------------------------------------------------

@dataclass
class YoloConfig:
    input_size: int = 960
    conf_thr: float = 0.25
    nms_iou: float = 0.45
    providers: Optional[List[str]] = None


class YoloDetector:
    """onnxruntime 推理封装。模型不存在时给出明确错误，不返回假结果。"""

    def __init__(self,
                 model_path: str,
                 *,
                 input_size: int = 960,
                 conf_thr: float = 0.25,
                 nms_iou: float = 0.45,
                 providers: Optional[Sequence[str]] = None,
                 class_names: Optional[Sequence[str]] = None):
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"YOLO ONNX 权重不存在: {model_path!r}。"
                "请先用端游标注数据训练 YOLOv11n（imgsz=960）并导出 ONNX；"
                "在真实权重就绪前，可直接单测 letterbox/nms/map_to_slots 纯函数。"
            )
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("onnxruntime 未安装，请使用 p2venv。") from e

        self.model_path = model_path
        self.cfg = YoloConfig(
            input_size=input_size, conf_thr=conf_thr, nms_iou=nms_iou,
            providers=list(providers) if providers else None,
        )
        self.class_names = list(class_names) if class_names else list(DEFAULT_CLASS_NAMES)
        self._session = None
        self._input_name = "images"
        self._output_name = None
        self._load(ort)

    def _load(self, ort) -> None:
        providers = self.cfg.providers
        if providers is None:
            available = set(ort.get_available_providers())
            # GPU 显存预算 ≤3GB；若 CUDA 不可用自动 CPU，绝不强制抢占。
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                         if p in available]
        try:
            self._session = ort.InferenceSession(
                self.model_path, providers=providers,
                provider_options=[{"device_id": "0"}] if "CUDAExecutionProvider" in providers else None,
            )
        except Exception:
            # 某些 ORT 版本不接受 provider_options 或 CUDA 初始化失败，回退 CPU。
            self._session = ort.InferenceSession(
                self.model_path, providers=["CPUExecutionProvider"]
            )
        self._input_name = self._session.get_inputs()[0].name
        if self._session.get_outputs():
            self._output_name = self._session.get_outputs()[0].name

        # 类别名优先取 ONNX metadata（ultralytics 导出通常写入 names JSON）。
        try:
            meta = self._session.get_modelmeta()
            custom = getattr(meta, "custom_metadata_map", {}) or {}
            names_raw = custom.get("names")
            if names_raw:
                names = json.loads(names_raw)
                if isinstance(names, dict):
                    self.class_names = [names[i] for i in sorted(map(int, names))]
                elif isinstance(names, list):
                    self.class_names = [str(x) for x in names]
        except Exception:
            pass

    @property
    def input_size(self) -> int:
        return self.cfg.input_size

    def detect(self, image: Any) -> List[Dict[str, Any]]:
        """对一帧（BGR ndarray 或图片路径）推理，返回原图坐标检测列表。"""
        frame = self._read_image(image)
        if frame is None:
            raise ValueError(f"无法读取图像: {image!r}")
        h, w = frame.shape[:2]
        padded, ratio, pad = letterbox(frame, (self.cfg.input_size, self.cfg.input_size))
        blob = self._blob(padded)
        outputs = self._session.run(
            [self._output_name] if self._output_name else None,
            {self._input_name: blob},
        )
        raw = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        dets = self._decode(raw, ratio, pad, (h, w))
        return nms(dets, self.cfg.nms_iou)

    # 兼容别名。
    infer = detect

    def map_to_slots(self,
                     image: Any,
                     layout: Any,
                     frame_shape: Optional[Tuple[int, ...]] = None,
                     radius_logical: float = DEFAULT_ASSIGN_RADIUS_LOGICAL) -> Dict[str, Any]:
        frame = self._read_image(image)
        shape = frame.shape if frame is not None else frame_shape
        dets = self.detect(frame) if frame is not None else []
        return map_to_slots(dets, layout, shape, radius_logical)

    def _read_image(self, image: Any) -> Optional[np.ndarray]:
        if isinstance(image, np.ndarray):
            return image
        if isinstance(image, (str, os.PathLike)) and os.path.isfile(image):
            if cv2 is None:  # pragma: no cover
                raise RuntimeError("cv2 required to read image")
            return cv2.imread(str(image), cv2.IMREAD_COLOR)
        return None

    def _blob(self, padded: np.ndarray) -> np.ndarray:
        if cv2 is None:  # pragma: no cover
            raise RuntimeError("cv2 required for blob")
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(blob)

    def _decode(self,
                raw: np.ndarray,
                ratio: float,
                pad: Tuple[float, float],
                frame_shape: Tuple[int, ...]) -> List[Dict[str, Any]]:
        arr = np.asarray(raw)
        # 兼容两种输出布局：(1, N, 5+nc) 与 (1, 5+nc, N)。
        if arr.ndim == 3:
            if arr.shape[1] < arr.shape[2] and arr.shape[1] <= len(self.class_names) + 5:
                arr = np.transpose(arr, (0, 2, 1))
            arr = arr[0]
        elif arr.ndim == 2:
            arr = arr
        else:
            return []

        if arr.shape[1] < 5:
            return []
        boxes_xywh = arr[:, :4]
        obj_conf = arr[:, 4]
        class_scores = arr[:, 5:] if arr.shape[1] > 5 else None

        if class_scores is not None and class_scores.size:
            cls_ids = np.argmax(class_scores, axis=1)
            cls_conf = class_scores[np.arange(len(arr)), cls_ids]
            scores = obj_conf * cls_conf
        else:
            cls_ids = np.zeros(len(arr), dtype=int)
            scores = obj_conf

        mask = scores >= self.cfg.conf_thr
        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        cls_ids = cls_ids[mask]
        if len(scores) == 0:
            return []

        xyxy = np.empty_like(boxes_xywh)
        xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2
        xyxy = scale_boxes_to_original(xyxy, ratio, pad, frame_shape)

        dets: List[Dict[str, Any]] = []
        for i in range(len(scores)):
            cid = int(cls_ids[i])
            name = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"cls{cid}"
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            dets.append({
                "cls_id": cid,
                "cls": name,
                "score": float(scores[i]),
                "bbox": [x1, y1, x2, y2],
                "cx": (x1 + x2) / 2.0,
                "cy": (y1 + y2) / 2.0,
            })
        return dets
