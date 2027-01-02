# -*- coding: utf-8 -*-
"""Agent B / Phase 2：Stage-2 全英雄分类封装与双门限拒识。

硬约束：
- 门限 ``TAU_C/TAU_M`` 优先来自标定 meta/配置；代码里的 0.86/0.40 仅为
  **未标定默认占位**，构造时显式标记 ``calibrated=False``，报告中不得宣称达标。
- 低于任一阈值（或名字不在已知类表）一律返回 ``unknown``，不硬猜。
- 批量裁剪整屏 28 棋盘格 + 9 备战席格；裁剪坐标来自 Agent A 的 layout。
- 无真实 ONNX 权重时默认抛清晰错误；``allow_mock=True`` 仅用于离线管线自测，
  输出为确定性的占位分数，**绝不代表真实识别能力**。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

from state_tracker import (
    UNCALIBRATED_TAU_CONF,
    UNCALIBRATED_TAU_MARGIN,
    parse_slot,
)

UNKNOWN_NAME = "unknown"
UNKNOWN_CLASSES = frozenset({"unknown", "background", "bg", ""})

# 裁剪半边长（逻辑像素）。端游棋子头像/身位约 70~90 逻辑像素，可由配置覆盖。
DEFAULT_CROP_HALF_LOGICAL = 46.0


class HeroClassifier:
    def __init__(self,
                 model_path: Optional[str],
                 meta_path: Optional[str] = None,
                 *,
                 tau_conf: Optional[float] = None,
                 tau_margin: Optional[float] = None,
                 calibrated: Optional[bool] = None,
                 input_size: int = 128,
                 crop_half_logical: float = DEFAULT_CROP_HALF_LOGICAL,
                 providers: Optional[Sequence[str]] = None,
                 allow_mock: bool = False):
        self.model_path = model_path
        self.meta_path = meta_path
        self.input_size = int(input_size)
        self.crop_half_logical = float(crop_half_logical)
        self.allow_mock = bool(allow_mock)

        self.names: List[str] = []
        self.tau_conf = UNCALIBRATED_TAU_CONF
        self.tau_margin = UNCALIBRATED_TAU_MARGIN
        # 默认未标定；只有 meta 显式 calibrated=true 且未被构造参数覆盖时才为真。
        self.calibrated = False
        self.meta: Dict[str, Any] = {}

        self._load_meta(meta_path)
        if tau_conf is not None:
            self.tau_conf = float(tau_conf)
        if tau_margin is not None:
            self.tau_margin = float(tau_margin)
        if calibrated is not None:
            self.calibrated = bool(calibrated)
        elif self.meta.get("calibrated") is True and tau_conf is None and tau_margin is None:
            self.calibrated = True

        self._session = None
        self._input_name = "images"
        self._output_name = None
        self._mock = False
        self._load_model(providers)

    # -- meta ---------------------------------------------------------------

    def _load_meta(self, meta_path: Optional[str]) -> None:
        if not meta_path:
            return
        if not os.path.isfile(meta_path):
            # meta 缺失不致命：类表可能从 ONNX metadata 读取；但要保留警告。
            self.meta = {"_warning": f"meta not found: {meta_path}"}
            return
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        names = self.meta.get("names") or self.meta.get("classes") or self.meta.get("heroes")
        if isinstance(names, dict):
            self.names = [str(names[i]) for i in sorted(names, key=lambda x: int(x))]
        elif isinstance(names, list):
            self.names = [str(x) for x in names]
        if self.meta.get("tau_conf") is not None:
            self.tau_conf = float(self.meta["tau_conf"])
        if self.meta.get("tau_margin") is not None:
            self.tau_margin = float(self.meta["tau_margin"])

    def _load_model(self, providers: Optional[Sequence[str]]) -> None:
        if not self.model_path:
            if self.allow_mock:
                self._mock = True
                return
            raise FileNotFoundError(
                "HeroClassifier 需要真实分类 ONNX 权重（model_path=None）。"
                "当前阶段没有全英雄标注数据集与训练权重；"
                "可用 allow_mock=True 跑通裁剪/批处理/双门限管线，"
                "但 mock 输出不得用于任何指标或实盘决策。"
            )
        if not os.path.isfile(self.model_path):
            if self.allow_mock:
                self._mock = True
                return
            raise FileNotFoundError(
                f"分类 ONNX 权重不存在: {self.model_path!r}。"
                "请在全英雄数据集（按 game_id+stage+30s 桶切分）上训练后导出；"
                "阈值需经 tools/calibrate_thresholds.py 标定并写入 meta。"
            )
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("onnxruntime 未安装，请使用 p2venv。") from e

        if providers is None:
            available = set(ort.get_available_providers())
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                         if p in available]
        try:
            self._session = ort.InferenceSession(
                self.model_path, providers=list(providers)
            )
        except Exception:
            self._session = ort.InferenceSession(
                self.model_path, providers=["CPUExecutionProvider"]
            )
        self._input_name = self._session.get_inputs()[0].name
        if self._session.get_outputs():
            self._output_name = self._session.get_outputs()[0].name

        if not self.names:
            try:
                meta_map = self._session.get_modelmeta().custom_metadata_map or {}
                raw = meta_map.get("names")
                if raw:
                    names = json.loads(raw)
                    if isinstance(names, dict):
                        self.names = [str(names[i]) for i in sorted(map(int, names))]
                    else:
                        self.names = [str(x) for x in names]
            except Exception:
                pass

    # -- 双门限 -------------------------------------------------------------

    def accept(self,
               name: Optional[str],
               conf: float,
               margin: float,
               *,
               tau_conf: Optional[float] = None,
               tau_margin: Optional[float] = None,
               known_names: Optional[Sequence[str]] = None
               ) -> Tuple[str, str]:
        """返回 ``(accepted_name, reason)``。

        reason 仅可能是 ``ok`` / ``low_conf`` / ``low_margin``；
        任何不满足门限或未知类名的情况都返回 ``("unknown", reason)``。
        """
        tc = self.tau_conf if tau_conf is None else float(tau_conf)
        tm = self.tau_margin if tau_margin is None else float(tau_margin)
        conf = float(conf or 0.0)
        margin = float(margin or 0.0)
        nm = str(name) if name is not None else UNKNOWN_NAME
        known = set(self.names) if known_names is None else set(known_names)
        if nm in UNKNOWN_CLASSES or (known and nm not in known):
            # 未知类归入低置信拒绝；不允许把 OOV 名字当作识别成功。
            return UNKNOWN_NAME, "low_conf"
        if conf < tc:
            return UNKNOWN_NAME, "low_conf"
        if margin < tm:
            return UNKNOWN_NAME, "low_margin"
        return nm, "ok"

    # -- 推理 ---------------------------------------------------------------

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        if crop is None or crop.size == 0:
            raise ValueError("empty crop")
        if cv2 is None:  # pragma: no cover
            raise RuntimeError("cv2 required")
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        if crop.shape[2] == 4:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
        resized = cv2.resize(crop, (self.input_size, self.input_size),
                             interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        # 可选归一化（meta.mean/std）；YOLO-cls 通常仅 /255。
        mean = self.meta.get("mean")
        std = self.meta.get("std")
        if mean and std:
            mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
            std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
            arr = (arr - mean) / std
        return np.transpose(arr, (2, 0, 1))[None, ...]

    def _crop_at(self, frame: np.ndarray, cx: float, cy: float,
                 half: float) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = int(round(cx - half)); x2 = int(round(cx + half))
        y1 = int(round(cy - half)); y2 = int(round(cy + half))
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        if x2c <= x1c or y2c <= y1c:
            return np.zeros((int(2 * half), int(2 * half), 3), dtype=np.uint8)
        crop = frame[y1c:y2c, x1c:x2c]
        # 边界处补黑，保持固定尺寸。
        out = np.zeros((int(2 * half), int(2 * half), 3), dtype=np.uint8)
        oy = y1c - y1
        ox = x1c - x1
        out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        return out

    def predict_scores(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """批量推理，返回 softmax 概率矩阵 ``(N, C)``。"""
        if not images:
            return np.zeros((0, len(self.names)), dtype=np.float32)
        if self._mock:
            # 仅离线管线自测：基于裁剪均值的确定性伪概率，类别数来自 meta；
            # 无 meta 时给 3 个占位类。显式不是真实模型指标。
            n_cls = len(self.names) or 3
            rows = []
            for im in images:
                if im is None or getattr(im, "size", 0) == 0:
                    v = 0.0
                else:
                    v = float(np.mean(im)) / 255.0
                raw = np.array([v * (i + 1) + 0.01 * (i % 2) for i in range(n_cls)],
                               dtype=np.float32)
                e = np.exp(raw - raw.max())
                rows.append(e / e.sum())
            return np.stack(rows)

        batch = np.concatenate([self._preprocess(im) for im in images], axis=0)
        outputs = self._session.run(
            [self._output_name] if self._output_name else None,
            {self._input_name: batch},
        )
        logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        logits = np.asarray(logits, dtype=np.float32)
        if logits.ndim == 3:  # 某些导出保留多余维度
            logits = logits.reshape(logits.shape[0], -1)
        # 若模型本身输出概率（和≈1），不重复 softmax。
        sums = logits.sum(axis=1, keepdims=True)
        if np.allclose(sums, 1.0, atol=1e-3):
            probs = logits
        else:
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = e / e.sum(axis=1, keepdims=True)
        return probs

    def classify_crops(self, crops: Sequence[np.ndarray]) -> List[Dict[str, Any]]:
        """对一批裁剪图返回 ``{name,conf,margin,accepted,reason,top2}``。"""
        if not crops:
            return []
        probs = self.predict_scores(crops)
        results: List[Dict[str, Any]] = []
        for row in probs:
            order = np.argsort(row)[::-1]
            top_i = int(order[0]) if len(order) else 0
            top2_i = int(order[1]) if len(order) > 1 else top_i
            conf = float(row[top_i]) if len(row) else 0.0
            margin = float(row[top_i] - row[top2_i]) if len(row) > 1 else conf
            raw_name = self.names[top_i] if top_i < len(self.names) else f"cls{top_i}"
            accepted, reason = self.accept(raw_name, conf, margin)
            results.append({
                "name": accepted,
                "raw_name": raw_name,
                "conf": conf,
                "margin": margin,
                "accepted": reason == "ok",
                "reason": reason,
                "top2": [
                    {"name": self.names[int(i)] if int(i) < len(self.names) else f"cls{i}",
                     "conf": float(row[i])}
                    for i in order[:2]
                ],
            })
        return results

    def classify_slots(self,
                       frame: np.ndarray,
                       layout: Any,
                       frame_shape: Any,
                       slots: Sequence[Any]) -> Dict[Tuple[str, Any], Dict[str, Any]]:
        """按槽位批量裁剪并分类。

        ``slots`` 可混合 ``("bench", i)``、``("board",(r,c))`` 或字符串形式；
        返回 dict 键为归一化槽位 tuple，值同 :meth:`classify_crops`。
        """
        h, w = frame.shape[:2]
        scale = w / 1280.0 if w else 1.0
        half = self.crop_half_logical * scale

        norm_slots = []
        crops = []
        for raw in slots:
            slot = parse_slot(raw)
            if slot is None:
                continue
            kind, pos = slot
            try:
                if kind == "bench":
                    cx, cy = layout.bench_slot(int(pos), frame_shape)
                else:
                    r, c = pos
                    cx, cy = layout.board_cell(int(r), int(c), frame_shape)
            except Exception:
                continue
            norm_slots.append(slot)
            crops.append(self._crop_at(frame, float(cx), float(cy), half))

        cls_results = self.classify_crops(crops)
        return {slot: res for slot, res in zip(norm_slots, cls_results)}
