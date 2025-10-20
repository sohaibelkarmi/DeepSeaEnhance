#!/usr/bin/env python3
"""
Frame sampling and preprocessing pipeline for underwater stereo datasets.

This script extracts representative frames from raw videos, filters low-quality
frames, enriches them with synchronized metadata, and optionally generates
pseudo-targets using classical enhancement operators (Histogram Equalization,
Dark Channel Prior, Multi-Scale Retinex).

Example usage:
    python sampling.py \
        --video-root dataset \
        --output-root data/frames \
        --stride-seconds 2.0 \
        --min-variance 80.0 \
        --min-brightness 30.0 \
        --max-brightness 230.0 \
        --train-ratio 0.7 --val-ratio 0.2 --test-ratio 0.1 \
        --generate-retinex --generate-dark-channel --generate-clahe
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

try:
    import pandas as pd  # type: ignore
except ImportError:  # pragma: no cover - Pandas is optional
    pd = None


@dataclass
class SamplingConfig:
    video_root: Path
    output_root: Path
    stride_seconds: float = 2.0
    min_variance: float = 80.0
    min_brightness: float = 30.0
    max_brightness: float = 240.0
    target_size: Optional[Tuple[int, int]] = None  # (height, width)
    train_ratio: float = 0.7
    val_ratio: float = 0.2
    test_ratio: float = 0.1
    random_seed: int = 1337
    write_video_level_metadata: bool = True
    generate_clahe: bool = False
    generate_dark_channel: bool = False
    generate_retinex: bool = False
    retinex_sigmas: Tuple[float, float, float] = (15.0, 80.0, 250.0)
    num_workers: int = 0
    limit_per_video: Optional[int] = None
    keep_gray_frames: bool = True

    def validate(self) -> None:
        split_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if not math.isclose(split_sum, 1.0, rel_tol=1e-3):
            raise ValueError(
                f"Train/val/test ratios must add up to 1.0 (got {split_sum:.3f})"
            )


def parse_args() -> SamplingConfig:
    parser = argparse.ArgumentParser(description="Sample underwater frames for U-Net training.")
    parser.add_argument("--video-root", type=Path, required=True, help="Root folder with raw sequences.")
    parser.add_argument("--output-root", type=Path, required=True, help="Destination folder for processed dataset.")
    parser.add_argument("--stride-seconds", type=float, default=2.0, help="Temporal stride between sampled frames.")
    parser.add_argument("--min-variance", type=float, default=80.0, help="Minimum Laplacian variance to keep a frame.")
    parser.add_argument("--min-brightness", type=float, default=30.0, help="Minimum brightness (0-255) to keep a frame.")
    parser.add_argument("--max-brightness", type=float, default=240.0, help="Maximum brightness (0-255) to keep a frame.")
    parser.add_argument("--target-height", type=int, default=None, help="Resize height. Keep original if not set.")
    parser.add_argument("--target-width", type=int, default=None, help="Resize width. Keep original if not set.")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--random-seed", type=int, default=1337)
    parser.add_argument("--limit-per-video", type=int, default=None, help="Optional cap on frames per video.")
    parser.add_argument("--disable-gray-filter", action="store_true", help="Keep grayish frames instead of filtering.")
    parser.add_argument("--generate-clahe", action="store_true", help="Save CLAHE-enhanced targets.")
    parser.add_argument("--generate-dark-channel", action="store_true", help="Save Dark-Channel enhanced targets.")
    parser.add_argument("--generate-retinex", action="store_true", help="Save Retinex-enhanced targets.")
    parser.add_argument("--retinex-sigmas", type=float, nargs=3, default=(15.0, 80.0, 250.0), help="Retinex Gaussian sigmas.")
    args = parser.parse_args()

    target_size = None
    if args.target_height and args.target_width:
        target_size = (args.target_height, args.target_width)

    cfg = SamplingConfig(
        video_root=args.video_root,
        output_root=args.output_root,
        stride_seconds=args.stride_seconds,
        min_variance=args.min_variance,
        min_brightness=args.min_brightness,
        max_brightness=args.max_brightness,
        target_size=target_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
        limit_per_video=args.limit_per_video,
        keep_gray_frames=args.disable_gray_filter,
        generate_clahe=args.generate_clahe,
        generate_dark_channel=args.generate_dark_channel,
        generate_retinex=args.generate_retinex,
        retinex_sigmas=tuple(args.retinex_sigmas),
    )
    cfg.validate()
    return cfg


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def compute_brightness(frame: np.ndarray) -> float:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2]))


def compute_gray_fraction(frame: np.ndarray, tolerance: int = 12) -> float:
    diff_rg = np.abs(frame[:, :, 0].astype(int) - frame[:, :, 1].astype(int))
    diff_gb = np.abs(frame[:, :, 1].astype(int) - frame[:, :, 2].astype(int))
    gray_pixels = np.logical_and(diff_rg < tolerance, diff_gb < tolerance)
    return float(np.mean(gray_pixels))


def compute_laplacian_variance(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def clahe_enhancement(frame: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab = cv2.merge((cl, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def dark_channel_prior(frame: np.ndarray, omega: float = 0.95, patch: int = 15) -> np.ndarray:
    # Implementation adapted for underwater enhancement purposes.
    min_channel = np.min(frame, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    dark_channel = cv2.erode(min_channel, kernel)
    A = np.max(frame.reshape(-1, 3), axis=0)
    A = np.clip(A, 1, 255)
    transmission = 1 - omega * (dark_channel / np.max(A))
    transmission = np.clip(transmission, 0.1, 1.0)
    J = np.empty_like(frame, dtype=np.float32)
    for c in range(3):
        J[:, :, c] = (frame[:, :, c] - A[c]) / transmission + A[c]
    J = np.clip(J, 0, 255)
    return J.astype(np.uint8)


def multi_scale_retinex(frame: np.ndarray, sigmas: Tuple[float, float, float]) -> np.ndarray:
    img = frame.astype(np.float32) + 1.0
    log_img = np.log(img)
    retinex = np.zeros_like(img)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(img, (0, 0), sigma)
        retinex += log_img - np.log(blur + 1.0)
    retinex /= len(sigmas)
    dynamic = retinex - np.min(retinex, axis=(0, 1), keepdims=True)
    dynamic /= np.max(dynamic, axis=(0, 1), keepdims=True)
    dynamic = np.clip(dynamic * 255.0, 0, 255)
    return dynamic.astype(np.uint8)


def list_videos(root: Path) -> List[Path]:
    videos = []
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv"):
        videos.extend(root.rglob(ext))
    return sorted(videos)


def load_metadata_tables(video_path: Path) -> Dict[str, object]:
    """
    Load optional metadata for a video sequence. Supported formats:
    - <stem>.json : arbitrary JSON content
    - <stem>.csv  : tabular data with timestamps
    - <stem>.txt  : key=value lines
    - systemEvent.csv : event log with timestamps
    """
    base_dir = video_path.parent
    stem = video_path.stem
    metadata: Dict[str, object] = {}

    json_path = base_dir / f"{stem}.json"
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            metadata["json"] = json.load(f)

    csv_path = base_dir / f"{stem}.csv"
    if csv_path.exists():
        if pd is not None:
            metadata["csv"] = pd.read_csv(csv_path)
        else:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                metadata["csv"] = [row for row in reader]

    txt_path = base_dir / f"{stem}.txt"
    if txt_path.exists():
        txt_meta: Dict[str, str] = {}
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    key, value = line.strip().split("=", 1)
                    txt_meta[key.strip()] = value.strip()
        metadata["txt"] = txt_meta

    evt_path = base_dir / "systemEvent.csv"
    if evt_path.exists():
        if pd is not None:
            metadata["events"] = pd.read_csv(evt_path)
        else:
            with open(evt_path, "r", encoding="utf-8") as f:
                metadata["events"] = [row for row in csv.DictReader(f)]

    return metadata


def lookup_metadata(metadata: Dict[str, object], timestamp: float) -> Dict[str, object]:
    """Returns metadata row most closely aligned with the frame timestamp."""
    result: Dict[str, object] = {}

    if "csv" in metadata:
        table = metadata["csv"]
        if pd is not None and isinstance(table, pd.DataFrame):
            time_col = None
            for candidate in ("timestamp", "time", "t", "frame_time"):
                if candidate in table.columns:
                    time_col = candidate
                    break
            if time_col:
                idx = (table[time_col] - timestamp).abs().idxmin()
                result.update(table.iloc[idx].to_dict())
        elif isinstance(table, list) and table:
            time_key = None
            sample = table[0]
            for candidate in ("timestamp", "time", "t", "frame_time"):
                if candidate in sample:
                    time_key = candidate
                    break
            if time_key:
                best_row = min(table, key=lambda row: abs(float(row.get(time_key, 0.0)) - timestamp))
                result.update(best_row)

    if "txt" in metadata:
        result.update(metadata["txt"])  # type: ignore[arg-type]

    if "json" in metadata and isinstance(metadata["json"], dict):
        result.update(metadata["json"])  # type: ignore[arg-type]

    if "events" in metadata:
        table = metadata["events"]
        if pd is not None and isinstance(table, pd.DataFrame):
            time_col = None
            for candidate in ("timestamp", "time", "t", "frame_time"):
                if candidate in table.columns:
                    time_col = candidate
                    break
            if time_col:
                idx = (table[time_col] - timestamp).abs().idxmin()
                result["event"] = table.iloc[idx].to_dict()
        elif isinstance(table, list) and table:
            time_key = None
            for candidate in ("timestamp", "time", "t", "frame_time"):
                if candidate in table[0]:
                    time_key = candidate
                    break
            if time_key:
                best_row = min(table, key=lambda row: abs(float(row.get(time_key, 0.0)) - timestamp))
                result["event"] = best_row

    return result


@dataclass
class FrameRecord:
    split: str
    image_path: Path
    video_path: Path
    frame_idx: int
    timestamp: float
    brightness: float
    variance: float
    gray_fraction: float
    metadata: Dict[str, object] = field(default_factory=dict)
    pseudo_targets: Dict[str, Path] = field(default_factory=dict)


class FrameSampler:
    def __init__(self, cfg: SamplingConfig) -> None:
        self.cfg = cfg
        ensure_dir(cfg.output_root)
        for split in ("train", "val", "test"):
            ensure_dir(cfg.output_root / split / "images")
            ensure_dir(cfg.output_root / split / "targets")
            ensure_dir(cfg.output_root / split / "metadata")
        self._rng = random.Random(cfg.random_seed)

    def sample_all(self) -> List[FrameRecord]:
        videos = list_videos(self.cfg.video_root)
        if not videos:
            raise FileNotFoundError(f"No videos found under {self.cfg.video_root}")

        print(f"[INFO] Found {len(videos)} videos.")
        videos.sort()

        all_records: List[FrameRecord] = []
        for video_path in videos:
            video_records = self._process_video(video_path)
            all_records.extend(video_records)
            print(f"[INFO] Processed {video_path.name}: {len(video_records)} frames kept.")

        self._rebalance_splits(all_records)
        self._write_split_metadata(all_records)
        return all_records

    def _process_video(self, video_path: Path) -> List[FrameRecord]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[WARN] Failed to open {video_path}. Skipping.", file=sys.stderr)
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride_frames = max(1, int(round(self.cfg.stride_seconds * fps))) if fps > 0 else 1

        metadata_tables = load_metadata_tables(video_path)

        kept_records: List[FrameRecord] = []
        frame_idx = 0
        kept_for_video = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % stride_frames != 0:
                frame_idx += 1
                continue

            variance = compute_laplacian_variance(frame)
            brightness = compute_brightness(frame)
            gray_fraction = compute_gray_fraction(frame)

            if variance < self.cfg.min_variance:
                frame_idx += 1
                continue
            if brightness < self.cfg.min_brightness or brightness > self.cfg.max_brightness:
                frame_idx += 1
                continue
            if not self.cfg.keep_gray_frames and gray_fraction > 0.6:
                frame_idx += 1
                continue

            if self.cfg.target_size:
                frame = cv2.resize(frame, (self.cfg.target_size[1], self.cfg.target_size[0]), interpolation=cv2.INTER_AREA)

            timestamp = frame_idx / fps if fps > 0 else frame_idx
            frame_split = self._assign_split(video_path)

            frame_name = f"{video_path.stem}_f{frame_idx:06d}.png"
            image_path = self.cfg.output_root / frame_split / "images" / frame_name
            cv2.imwrite(str(image_path), frame)

            pseudo_targets = self._generate_pseudo_targets(frame, frame_split, frame_name)
            enriched_metadata = lookup_metadata(metadata_tables, timestamp)

            record = FrameRecord(
                split=frame_split,
                image_path=image_path,
                video_path=video_path,
                frame_idx=frame_idx,
                timestamp=timestamp,
                brightness=brightness,
                variance=variance,
                gray_fraction=gray_fraction,
                metadata=enriched_metadata,
                pseudo_targets=pseudo_targets,
            )
            kept_records.append(record)
            kept_for_video += 1

            if self.cfg.limit_per_video and kept_for_video >= self.cfg.limit_per_video:
                break

            frame_idx += 1

        cap.release()
        return kept_records

    def _assign_split(self, video_path: Path) -> str:
        # Deterministic per-frame split using global RNG to avoid empty splits.
        roll = self._rng.random()
        if roll < self.cfg.train_ratio:
            return "train"
        if roll < self.cfg.train_ratio + self.cfg.val_ratio:
            return "val"
        return "test"

    def _generate_pseudo_targets(self, frame: np.ndarray, split: str, frame_name: str) -> Dict[str, Path]:
        targets: Dict[str, Path] = {}
        target_dir = self.cfg.output_root / split / "targets"

        if self.cfg.generate_clahe:
            clahe_img = clahe_enhancement(frame)
            out_path = target_dir / frame_name.replace(".png", "_clahe.png")
            cv2.imwrite(str(out_path), clahe_img)
            targets["clahe"] = out_path

        if self.cfg.generate_dark_channel:
            dcp_img = dark_channel_prior(frame)
            out_path = target_dir / frame_name.replace(".png", "_dcp.png")
            cv2.imwrite(str(out_path), dcp_img)
            targets["dark_channel"] = out_path

        if self.cfg.generate_retinex:
            retinex_img = multi_scale_retinex(frame, self.cfg.retinex_sigmas)
            out_path = target_dir / frame_name.replace(".png", "_retinex.png")
            cv2.imwrite(str(out_path), retinex_img)
            targets["retinex"] = out_path

        return targets

    def _rebalance_splits(self, records: List[FrameRecord]) -> None:
        if not records:
            return
        total = len(records)
        by_split: Dict[str, List[FrameRecord]] = {"train": [], "val": [], "test": []}
        for rec in records:
            by_split[rec.split].append(rec)

        def move_record(rec: FrameRecord, new_split: str) -> None:
            old_split = rec.split
            if old_split == new_split:
                return
            old_image_path = rec.image_path
            new_image_path = self.cfg.output_root / new_split / "images" / old_image_path.name
            ensure_dir(new_image_path.parent)
            if old_image_path.exists():
                old_image_path.rename(new_image_path)
            rec.image_path = new_image_path

            new_targets: Dict[str, Path] = {}
            for name, path in rec.pseudo_targets.items():
                old_target_path = path
                new_target_path = self.cfg.output_root / new_split / "targets" / old_target_path.name
                ensure_dir(new_target_path.parent)
                if old_target_path.exists():
                    old_target_path.rename(new_target_path)
                new_targets[name] = new_target_path
            rec.pseudo_targets = new_targets
            rec.split = new_split
            if rec in by_split[old_split]:
                by_split[old_split].remove(rec)
            by_split[new_split].append(rec)

        needs_val = total >= 2 and not by_split["val"]
        needs_test = total >= 3 and not by_split["test"]
        for target_split, required in (("val", needs_val), ("test", needs_test)):
            if not required:
                continue
            donor_candidates = [s for s in ("train", "val", "test") if s != target_split and by_split[s]]
            if not donor_candidates:
                continue
            donor = max(donor_candidates, key=lambda s: len(by_split[s]))
            rec = by_split[donor][-1]
            move_record(rec, target_split)

    def _write_split_metadata(self, records: Iterable[FrameRecord]) -> None:
        by_split: Dict[str, List[FrameRecord]] = defaultdict(list)
        for rec in records:
            by_split[rec.split].append(rec)

        for split, recs in by_split.items():
            if not recs:
                continue
            csv_path = self.cfg.output_root / split / "metadata" / "frames.csv"
            ensure_dir(csv_path.parent)
            fieldnames = [
                "image_path",
                "video_path",
                "frame_idx",
                "timestamp",
                "brightness",
                "variance",
                "gray_fraction",
            ]

            # Collect dynamic metadata keys.
            dynamic_keys = set()
            for rec in recs:
                dynamic_keys.update(rec.metadata.keys())
            dynamic_keys = {str(k) for k in dynamic_keys}
            fieldnames.extend(sorted(dynamic_keys))

            # Pseudo-target columns.
            for target_name in {"clahe", "dark_channel", "retinex"}:
                fieldnames.append(f"target_{target_name}")

            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for rec in recs:
                    row = {
                        "image_path": os.path.relpath(rec.image_path, self.cfg.output_root),
                        "video_path": os.path.relpath(rec.video_path, self.cfg.video_root),
                        "frame_idx": rec.frame_idx,
                        "timestamp": rec.timestamp,
                        "brightness": rec.brightness,
                        "variance": rec.variance,
                        "gray_fraction": rec.gray_fraction,
                    }
                    for key in dynamic_keys:
                        value = rec.metadata.get(key, "")
                        if isinstance(value, (dict, list)):
                            row[key] = json.dumps(value)
                        else:
                            row[key] = value

                    for target_name, path in rec.pseudo_targets.items():
                        row[f"target_{target_name}"] = os.path.relpath(path, self.cfg.output_root)

                    writer.writerow(row)


def main() -> None:
    cfg = parse_args()
    sampler = FrameSampler(cfg)
    records = sampler.sample_all()
    print(f"[INFO] Completed sampling. Total frames kept: {len(records)}")


if __name__ == "__main__":
    main()
