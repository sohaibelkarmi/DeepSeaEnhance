#!/usr/bin/env python3
"""
Inference utilities for the multi-task U-Net.

Supports running on folders of images or individual videos. Outputs enhanced
frames, segmentation masks, and regression predictions (JSON lines file).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torchvision.utils import save_image

from models import MultiTaskUNet
from train import apply_overrides, load_config, prepare_model, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with the multi-head U-Net.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML configuration.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint (.pt) from training.")
    parser.add_argument("--input", type=Path, required=True, help="Input image directory or video file.")
    parser.add_argument("--output", type=Path, required=True, help="Destination directory for outputs.")
    parser.add_argument("--mode", type=str, choices=["image_dir", "video"], default="image_dir")
    parser.add_argument("--device", type=str, default=None, help="Override device.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for image directory inference.")
    parser.add_argument("--override", type=str, nargs="*", default=None, help="Override config entries (key=value).")
    parser.add_argument("--save-overlays", action="store_true", help="Save segmentation overlays on RGB frames.")
    return parser.parse_args()


def load_checkpoint(model: MultiTaskUNet, checkpoint: Path, device: torch.device) -> None:
    payload = torch.load(checkpoint, map_location=device)
    model.load_state_dict(payload["model_state"])
    model.eval()


def colorize_mask(mask: np.ndarray, num_classes: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    palette = rng.integers(0, 255, size=(num_classes, 3), endpoint=True, dtype=np.uint8)
    palette[0] = np.array([0, 0, 0], dtype=np.uint8)  # background fixed to black
    color_mask = palette[mask]
    return color_mask


def to_tensor(image: np.ndarray) -> torch.Tensor:
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(np.transpose(image, (2, 0, 1)))


@torch.no_grad()
def infer_on_images(
    model: MultiTaskUNet,
    files: List[Path],
    device: torch.device,
    output_dir: Path,
    batch_size: int,
    num_seg_classes: int,
    restoration_targets: List[str],
    save_overlays: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = output_dir / "masks"
    restored_dir = output_dir / "restored"
    overlays_dir = output_dir / "overlays"
    json_path = output_dir / "regression.jsonl"
    masks_dir.mkdir(exist_ok=True)
    restored_dir.mkdir(exist_ok=True)
    if save_overlays:
        overlays_dir.mkdir(exist_ok=True)

    records: List[str] = []
    for start in range(0, len(files), batch_size):
        batch_files = files[start : start + batch_size]
        images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in batch_files]
        tensors = torch.stack([to_tensor(img) for img in images]).to(device)
        outputs = model(tensors)

        if "segmentation" in outputs:
            probs = torch.softmax(outputs["segmentation"], dim=1)
            preds = torch.argmax(probs, dim=1).cpu().numpy().astype(np.uint8)
        else:
            preds = None

        if "restoration" in outputs:
            restoration = outputs["restoration"].cpu()
        else:
            restoration = None

        regression = outputs.get("regression")
        regression_np = regression.cpu().numpy() if regression is not None else None

        for idx, path in enumerate(batch_files):
            name = path.stem
            if preds is not None:
                mask = preds[idx]
                mask_img = colorize_mask(mask, num_seg_classes)
                cv2.imwrite(str(masks_dir / f"{name}_mask.png"), cv2.cvtColor(mask_img, cv2.COLOR_RGB2BGR))
                if save_overlays:
                    overlay = cv2.addWeighted(images[idx], 0.6, cv2.cvtColor(mask_img, cv2.COLOR_RGB2BGR), 0.4, 0)
                    cv2.imwrite(str(overlays_dir / f"{name}_overlay.png"), overlay)

            if restoration is not None:
                restored = restoration[idx]
                if restoration_targets:
                    chunks = torch.chunk(restored, len(restoration_targets), dim=0)
                else:
                    chunks = (restored,)
                for tgt_idx, chunk in enumerate(chunks):
                    save_path = restored_dir / f"{name}_restored_{restoration_targets[tgt_idx] if restoration_targets else 'output'}.png"
                    save_image(chunk.unsqueeze(0), str(save_path))

            if regression_np is not None:
                values = regression_np[idx].tolist()
                record = {"file": str(path)}
                record["values"] = values
                records.append(json.dumps(record))

    if records:
        with open(json_path, "w", encoding="utf-8") as f:
            f.write("\n".join(records))


@torch.no_grad()
def infer_on_video(
    model: MultiTaskUNet,
    video_path: Path,
    device: torch.device,
    output_dir: Path,
    num_seg_classes: int,
    restoration_targets: List[str],
    save_overlays: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    seg_writer = None
    rest_writers: List[cv2.VideoWriter] = []
    overlay_writer = None

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    seg_path = output_dir / f"{video_path.stem}_mask.mp4"
    rest_paths = [
        output_dir / f"{video_path.stem}_restored_{name}.mp4" for name in (restoration_targets or ["output"])
    ]
    overlay_path = output_dir / f"{video_path.stem}_overlay.mp4"

    seg_writer = cv2.VideoWriter(str(seg_path), fourcc, fps, (width, height))
    for rest_path in rest_paths:
        rest_writers.append(cv2.VideoWriter(str(rest_path), fourcc, fps, (width, height)))
    if save_overlays:
        overlay_writer = cv2.VideoWriter(str(overlay_path), fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        tensor = to_tensor(frame).unsqueeze(0).to(device)
        outputs = model(tensor)

        if "segmentation" in outputs:
            probs = torch.softmax(outputs["segmentation"], dim=1)
            mask = torch.argmax(probs, dim=1)[0].cpu().numpy().astype(np.uint8)
            mask_img = colorize_mask(mask, num_seg_classes)
            seg_writer.write(cv2.cvtColor(mask_img, cv2.COLOR_RGB2BGR))
            if save_overlays:
                overlay = cv2.addWeighted(frame, 0.6, cv2.cvtColor(mask_img, cv2.COLOR_RGB2BGR), 0.4, 0)
                overlay_writer.write(overlay)

        if "restoration" in outputs:
            restored = outputs["restoration"][0].cpu()
            if restoration_targets:
                chunks = torch.chunk(restored, len(restoration_targets), dim=0)
            else:
                chunks = (restored,)
            for writer, chunk in zip(rest_writers, chunks):
                array = (chunk.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                writer.write(cv2.cvtColor(array, cv2.COLOR_RGB2BGR))

    cap.release()
    seg_writer.release()
    for writer in rest_writers:
        writer.release()
    if overlay_writer:
        overlay_writer.release()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args.override)

    device = select_device(args.device)
    model = prepare_model(cfg, device)
    load_checkpoint(model, args.checkpoint, device)

    restoration_targets = cfg["data"].get("restoration_targets", [])
    num_seg_classes = cfg["model"].get("num_classes", 0)

    if args.mode == "image_dir":
        files = sorted(
            [p for p in args.input.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]
        )
        if not files:
            raise FileNotFoundError(f"No images found in {args.input}")
        infer_on_images(
            model=model,
            files=files,
            device=device,
            output_dir=args.output,
            batch_size=args.batch_size,
            num_seg_classes=num_seg_classes,
            restoration_targets=restoration_targets,
            save_overlays=args.save_overlays,
        )
    else:
        infer_on_video(
            model=model,
            video_path=args.input,
            device=device,
            output_dir=args.output,
            num_seg_classes=num_seg_classes,
            restoration_targets=restoration_targets,
            save_overlays=args.save_overlays,
        )

    print(f"[INFO] Inference completed. Results stored at {args.output}")


if __name__ == "__main__":
    main()
