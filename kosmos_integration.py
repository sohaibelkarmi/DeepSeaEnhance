"""
Utilities for embedding the trained multi-task U-Net inside the KOSMOS PySide6
application. The `KosmosEnhancer` class loads the best checkpoint once and
offers a `run_on_frame` method that accepts BGR numpy frames (as produced by
OpenCV/Qt video pipelines) and returns enhancement, segmentation, and regression
outputs ready for display.

Typical usage inside your PySide6 app:

    from pathlib import Path
    from kosmos_integration import KosmosEnhancer

    self.enhancer = KosmosEnhancer(
        config_path=Path("configs/config.yaml"),
        checkpoint_path=Path("outputs/best_model.pt"),
    )

    # In a video processing slot
    outputs = self.enhancer.run_on_frame(frame_bgr_np)
    restored = outputs["restored_rgb"][0]   # numpy array (H, W, 3), RGB uint8
    overlay = outputs.get("overlay_bgr")    # optional segmentation overlay
    mask = outputs.get("mask")              # uint8 segmentation map
    depth, turbidity = outputs.get("regression", [])
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from torchvision.transforms.functional import to_tensor

from inference import colorize_mask
from train import (
    apply_overrides,
    load_config,
    prepare_model,
    select_device,
)


@dataclass
class EnhancerConfig:
    config_path: Path = Path("configs/config.yaml")
    checkpoint_path: Path = Path("outputs/best_model.pt")
    device_override: Optional[str] = None
    overrides: Optional[List[str]] = None
    palette_seed: int = 42


class KosmosEnhancer:
    """
    High-level inference helper for the PySide6 GUI.

    Parameters
    ----------
    config : EnhancerConfig
        Paths and options used to construct the model.
    """

    def __init__(self, config: EnhancerConfig | None = None) -> None:
        self.cfg = config or EnhancerConfig()
        if not self.cfg.config_path.exists():
            raise FileNotFoundError(f"Config not found: {self.cfg.config_path}")
        if not self.cfg.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.cfg.checkpoint_path}")

        raw_cfg = load_config(self.cfg.config_path)
        if self.cfg.overrides:
            raw_cfg = apply_overrides(raw_cfg, self.cfg.overrides)

        self.device = select_device(self.cfg.device_override)
        self.model = prepare_model(raw_cfg, self.device)

        checkpoint = torch.load(self.cfg.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        self.restoration_targets = raw_cfg["data"].get("restoration_targets", [])
        self.regression_keys = raw_cfg["data"].get("regression_targets", [])
        self.num_seg_classes = raw_cfg["model"].get("num_classes", 0)

        self._palette_rng = np.random.default_rng(self.cfg.palette_seed)
        self._cached_palette: Optional[np.ndarray] = None

    @torch.no_grad()
    def run_on_frame(self, frame_bgr: np.ndarray) -> Dict[str, object]:
        """
        Run the trained model on a single frame.

        Parameters
        ----------
        frame_bgr : np.ndarray
            Frame in BGR order (uint8), as produced by OpenCV.

        Returns
        -------
        dict
            Keys include:
              - `restored_rgb`: list[np.ndarray], each RGB uint8 enhancement.
              - `restored_bgr`: list[np.ndarray], convenience BGR conversions.
              - `mask`: uint8 segmentation map (if model has segmentation head).
              - `overlay_bgr`: segmentation overlay (if segmentation head present).
              - `regression`: np.ndarray of scalar predictions (if regression head present).
        """
        if frame_bgr.dtype != np.uint8 or frame_bgr.ndim != 3:
            raise ValueError("Expected BGR uint8 frame with shape (H, W, 3).")

        tensor = to_tensor(frame_bgr[:, :, ::-1]).unsqueeze(0).to(self.device)  # RGB normalized
        outputs = self.model(tensor)

        result: Dict[str, object] = {}

        if "restoration" in outputs:
            restored_stack = outputs["restoration"][0].cpu()
            chunks = (
                torch.chunk(restored_stack, len(self.restoration_targets), dim=0)
                if self.restoration_targets
                else (restored_stack,)
            )
            restored_rgb: List[np.ndarray] = []
            restored_bgr: List[np.ndarray] = []
            for chunk in chunks:
                rgb = (chunk.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
                restored_rgb.append(rgb)
                restored_bgr.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            result["restored_rgb"] = restored_rgb
            result["restored_bgr"] = restored_bgr

        if "segmentation" in outputs and self.num_seg_classes > 0:
            probs = torch.softmax(outputs["segmentation"], dim=1)
            mask = torch.argmax(probs, dim=1)[0].cpu().numpy().astype(np.uint8)
            result["mask"] = mask
            color_mask = self._colorize(mask)
            overlay = cv2.addWeighted(
                frame_bgr,
                0.6,
                cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR),
                0.4,
                0,
            )
            result["overlay_bgr"] = overlay

        if "regression" in outputs:
            result["regression"] = outputs["regression"][0].cpu().numpy()

        return result

    def _colorize(self, mask: np.ndarray) -> np.ndarray:
        if self._cached_palette is None or len(self._cached_palette) != self.num_seg_classes:
            palette = self._palette_rng.integers(
                0, 255, size=(self.num_seg_classes, 3), dtype=np.uint8
            )
            palette[0] = np.array([0, 0, 0], dtype=np.uint8)
            self._cached_palette = palette
        return self._cached_palette[mask]
