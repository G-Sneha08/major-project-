"""Isolated MiniFASNetV2 face presentation attack detection comparison adapter.

Attribution & License:
    Architecture and pretrained weights (`2.7_80x80_MiniFASNetV2.pth`) originate from
    the official `minivision-ai/Silent-Face-Anti-Spoofing` repository:
    https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
    Licensed under the Apache License, Version 2.0 (see
    `backend/pretrained_models/silent_face_anti_spoofing/LICENSE`).

This adapter is strictly isolated for side-by-side evaluation against the baseline
ROSE-Youtu RBF-SVM (`rose_liveness_runner.py`). It does not alter or replace the
production ROSE-Youtu pipeline.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
import threading
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_KEY = "minifasnet_v2:2.7_80x80"
EXPECTED_SHA256 = "A5EB02E1843F19B5386B953CC4C9F011C3F985D0EE2BB9819EEA9A142099BEC0"
SOURCE_URL = (
    "https://raw.githubusercontent.com/minivision-ai/Silent-Face-Anti-Spoofing/"
    "master/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth"
)
LICENSE_NAME = "Apache License 2.0"
DEFAULT_WEIGHTS_PATH = (
    Path(__file__).resolve().parents[2]
    / "pretrained_models"
    / "silent_face_anti_spoofing"
    / "2.7_80x80_MiniFASNetV2.pth"
)

INPUT_SIZE = 80
CROP_SCALE = 2.7
CONV6_KERNEL = (5, 5)
DEFAULT_LIVE_THRESHOLD = 0.50

_KEEP_18M_V2 = [
    32, 32, 103, 103, 64, 13, 13, 64, 13, 13, 64, 13,
    13, 64, 13, 13, 64, 231, 231, 128, 231, 231, 128, 52,
    52, 128, 26, 26, 128, 77, 77, 128, 26, 26, 128, 26, 26,
    128, 308, 308, 128, 26, 26, 128, 26, 26, 128, 512, 512,
]


class _Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel=(1, 1), stride=(1, 1), padding=(0, 0), groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=kernel, groups=groups, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.prelu = nn.PReLU(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.bn(self.conv(x)))


class _LinearBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel=(1, 1), stride=(1, 1), padding=(0, 0), groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=kernel, groups=groups, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class _DepthWise(nn.Module):
    def __init__(self, c1, c2, c3, residual: bool = False, kernel=(3, 3), stride=(2, 2), padding=(1, 1), groups: int = 1):
        super().__init__()
        self.conv = _ConvBlock(c1[0], c1[1], kernel=(1, 1), padding=(0, 0), stride=(1, 1))
        self.conv_dw = _ConvBlock(c2[0], c2[1], groups=c2[0], kernel=kernel, padding=padding, stride=stride)
        self.project = _LinearBlock(c3[0], c3[1], kernel=(1, 1), padding=(0, 0), stride=(1, 1))
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        short_cut = x if self.residual else None
        out = self.project(self.conv_dw(self.conv(x)))
        return short_cut + out if self.residual else out


class _Residual(nn.Module):
    def __init__(self, c1, c2, c3, num_block: int, groups: int, kernel=(3, 3), stride=(1, 1), padding=(1, 1)):
        super().__init__()
        self.model = nn.Sequential(*[
            _DepthWise(c1[i], c2[i], c3[i], residual=True, kernel=kernel, padding=padding, stride=stride, groups=groups)
            for i in range(num_block)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MiniFASNetV2Model(nn.Module):
    """Exact MiniFASNetV2 PyTorch architecture matching `2.7_80x80_MiniFASNetV2.pth`."""

    def __init__(self, embedding_size: int = 128, conv6_kernel=(5, 5), drop_p: float = 0.2, num_classes: int = 3):
        super().__init__()
        keep = _KEEP_18M_V2
        self.embedding_size = embedding_size
        self.conv1 = _ConvBlock(3, keep[0], kernel=(3, 3), stride=(2, 2), padding=(1, 1))
        self.conv2_dw = _ConvBlock(keep[0], keep[1], kernel=(3, 3), stride=(1, 1), padding=(1, 1), groups=keep[1])
        self.conv_23 = _DepthWise((keep[1], keep[2]), (keep[2], keep[3]), (keep[3], keep[4]), kernel=(3, 3), stride=(2, 2), padding=(1, 1), groups=keep[3])
        self.conv_3 = _Residual(
            [(keep[4], keep[5]), (keep[7], keep[8]), (keep[10], keep[11]), (keep[13], keep[14])],
            [(keep[5], keep[6]), (keep[8], keep[9]), (keep[11], keep[12]), (keep[14], keep[15])],
            [(keep[6], keep[7]), (keep[9], keep[10]), (keep[12], keep[13]), (keep[15], keep[16])],
            num_block=4,
            groups=keep[4],
        )
        self.conv_34 = _DepthWise((keep[16], keep[17]), (keep[17], keep[18]), (keep[18], keep[19]), kernel=(3, 3), stride=(2, 2), padding=(1, 1), groups=keep[19])
        self.conv_4 = _Residual(
            [(keep[19], keep[20]), (keep[22], keep[23]), (keep[25], keep[26]), (keep[28], keep[29]), (keep[31], keep[32]), (keep[34], keep[35])],
            [(keep[20], keep[21]), (keep[23], keep[24]), (keep[26], keep[27]), (keep[29], keep[30]), (keep[32], keep[33]), (keep[35], keep[36])],
            [(keep[21], keep[22]), (keep[24], keep[25]), (keep[27], keep[28]), (keep[30], keep[31]), (keep[33], keep[34]), (keep[36], keep[37])],
            num_block=6,
            groups=keep[19],
        )
        self.conv_45 = _DepthWise((keep[37], keep[38]), (keep[38], keep[39]), (keep[39], keep[40]), kernel=(3, 3), stride=(2, 2), padding=(1, 1), groups=keep[40])
        self.conv_5 = _Residual(
            [(keep[40], keep[41]), (keep[43], keep[44])],
            [(keep[41], keep[42]), (keep[44], keep[45])],
            [(keep[42], keep[43]), (keep[45], keep[46])],
            num_block=2,
            groups=keep[40],
        )
        self.conv_6_sep = _ConvBlock(keep[46], keep[47], kernel=(1, 1), stride=(1, 1), padding=(0, 0))
        self.conv_6_dw = _LinearBlock(keep[47], keep[48], groups=keep[48], kernel=conv6_kernel, stride=(1, 1), padding=(0, 0))
        self.conv_6_flatten = _Flatten()
        self.linear = nn.Linear(512, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)
        self.drop = nn.Dropout(p=drop_p)
        self.prob = nn.Linear(embedding_size, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2_dw(out)
        out = self.conv_23(out)
        out = self.conv_3(out)
        out = self.conv_34(out)
        out = self.conv_4(out)
        out = self.conv_45(out)
        out = self.conv_5(out)
        out = self.conv_6_sep(out)
        out = self.conv_6_dw(out)
        out = self.conv_6_flatten(out)
        if self.embedding_size != 512:
            out = self.linear(out)
        out = self.bn(out)
        out = self.drop(out)
        return self.prob(out)


def verify_weights_checksum(weights_path: Path, expected_sha256: str = EXPECTED_SHA256) -> str:
    if not weights_path.is_file():
        raise FileNotFoundError(f"MiniFASNetV2 weights not found at {weights_path}")
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest().upper()
    if digest != expected_sha256.upper():
        raise ValueError(f"MiniFASNetV2 checksum mismatch: expected {expected_sha256}, got {digest}")
    return digest


def crop_patch_for_minifasnet(
    bgr_img: np.ndarray,
    bbox_xyxy: Sequence[float],
    scale: float = CROP_SCALE,
    out_w: int = INPUT_SIZE,
    out_h: int = INPUT_SIZE,
) -> np.ndarray:
    """Reproduce Silent-Face-Anti-Spoofing `CropImage.crop` using [x1, y1, x2, y2] bbox."""
    src_h, src_w = bgr_img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)

    eff_scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))
    new_w = box_w * eff_scale
    new_h = box_h * eff_scale
    cx = x1 + box_w / 2.0
    cy = y1 + box_h / 2.0

    lx = cx - new_w / 2.0
    ty = cy - new_h / 2.0
    rx = cx + new_w / 2.0
    by = cy + new_h / 2.0

    if lx < 0:
        rx -= lx
        lx = 0.0
    if ty < 0:
        by -= ty
        ty = 0.0
    if rx > src_w - 1:
        lx -= rx - src_w + 1
        rx = float(src_w - 1)
    if by > src_h - 1:
        ty -= by - src_h + 1
        by = float(src_h - 1)

    lx_i = max(0, int(lx))
    ty_i = max(0, int(ty))
    rx_i = min(src_w - 1, int(rx))
    by_i = min(src_h - 1, int(by))
    patch = bgr_img[ty_i:by_i + 1, lx_i:rx_i + 1]
    if patch.size == 0:
        raise ValueError("MiniFASNetV2 face crop is empty.")
    return cv2.resize(patch, (out_w, out_h))


class MiniFASNetV2Adapter:
    """Isolated side-by-side MiniFASNetV2 evaluator (does not replace ROSE-Youtu)."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS_PATH,
        threshold: float = DEFAULT_LIVE_THRESHOLD,
        verify_checksum: bool = True,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.threshold = float(threshold)
        self.sha256 = (
            verify_weights_checksum(self.weights_path)
            if verify_checksum
            else hashlib.sha256(self.weights_path.read_bytes()).hexdigest().upper()
        )
        self.device = torch.device("cpu")
        self.model = MiniFASNetV2Model(conv6_kernel=CONV6_KERNEL).to(self.device)
        state_dict = torch.load(self.weights_path, map_location=self.device)
        cleaned = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
        self.model.load_state_dict(cleaned)
        self.model.eval()

    def predict_frame(self, bgr_img: np.ndarray, bbox_xyxy: Sequence[float]) -> dict[str, Any]:
        patch = crop_patch_for_minifasnet(bgr_img, bbox_xyxy)
        # Official Silent-Face-Anti-Spoofing ToTensor preserves [0, 255] float32 BGR CHW
        tensor = torch.from_numpy(patch.transpose((2, 0, 1))).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = F.softmax(self.model(tensor), dim=1).cpu().numpy()[0]
        live_prob = float(probs[1])
        spoof_prob = float(1.0 - live_prob)
        pred_idx = int(np.argmax(probs))
        is_live = pred_idx == 1 and live_prob >= self.threshold
        return {
            "model_key": MODEL_KEY,
            "class_probs": [float(p) for p in probs],
            "predicted_class_index": pred_idx,
            "liveness_score": live_prob,
            "spoof_probability": spoof_prob,
            "threshold": self.threshold,
            "predicted_class": "genuine/live" if is_live else "spoof/attack",
            "is_live": is_live,
        }

    def predict_frames(self, bgr_frames: Sequence[np.ndarray], bboxes_xyxy: Sequence[Sequence[float]]) -> dict[str, Any]:
        if not bgr_frames or len(bgr_frames) != len(bboxes_xyxy):
            raise ValueError("Matching frames and bounding boxes are required.")
        per_frame = [self.predict_frame(img, box) for img, box in zip(bgr_frames, bboxes_xyxy)]
        mean_probs = np.mean([r["class_probs"] for r in per_frame], axis=0)
        live_prob = float(mean_probs[1])
        spoof_prob = float(1.0 - live_prob)
        pred_idx = int(np.argmax(mean_probs))
        is_live = pred_idx == 1 and live_prob >= self.threshold
        return {
            "model_key": MODEL_KEY,
            "sha256": self.sha256,
            "frames_sampled": len(bgr_frames),
            "class_probs": [float(p) for p in mean_probs],
            "predicted_class_index": pred_idx,
            "liveness_score": live_prob,
            "spoof_probability": spoof_prob,
            "threshold": self.threshold,
            "predicted_class": "genuine/live" if is_live else "spoof/attack",
            "is_live": is_live,
        }


class MiniFASNetInferenceError(Exception):
    """MiniFASNetV2 passive face PAD inference failed or weights are unavailable."""


_ADAPTER_LOCK = threading.Lock()
_CACHED_ADAPTER: MiniFASNetV2Adapter | None = None


def get_minifasnet_adapter() -> MiniFASNetV2Adapter:
    """Return a cached, checksum-verified MiniFASNetV2Adapter instance."""
    global _CACHED_ADAPTER
    with _ADAPTER_LOCK:
        if _CACHED_ADAPTER is None:
            try:
                _CACHED_ADAPTER = MiniFASNetV2Adapter(verify_checksum=True)
            except Exception as exc:
                raise MiniFASNetInferenceError(f"MiniFASNetV2 initialization failed: {exc}") from exc
        return _CACHED_ADAPTER


def check_minifasnet_ready() -> bool:
    """Return True if the checksum-verified MiniFASNetV2 model can be loaded."""
    try:
        get_minifasnet_adapter()
        return True
    except Exception:
        return False


def run_minifasnet_frames(
    bgr_frames: Sequence[np.ndarray],
    bboxes_xyxy: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Run MiniFASNetV2 passive PAD synchronously, failing closed on any error."""
    try:
        adapter = get_minifasnet_adapter()
        result = adapter.predict_frames(bgr_frames, bboxes_xyxy)
    except MiniFASNetInferenceError:
        raise
    except Exception as exc:
        raise MiniFASNetInferenceError(f"MiniFASNetV2 inference failed: {exc}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("is_live"), bool):
        raise MiniFASNetInferenceError("MiniFASNetV2 returned an invalid prediction.")
    return result


async def run_minifasnet_frames_async(
    bgr_frames: Sequence[np.ndarray],
    bboxes_xyxy: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Run MiniFASNetV2 passive PAD asynchronously without blocking the event loop."""
    return await asyncio.to_thread(run_minifasnet_frames, bgr_frames, bboxes_xyxy)
