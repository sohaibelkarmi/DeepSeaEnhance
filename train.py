#!/usr/bin/env python3
"""
Training script for the multi-head U-Net on underwater datasets.

The configuration file (YAML) defines dataset paths, training hyper-parameters,
and loss weights. See `configs/config.yaml` for a reference configuration.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda import amp
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm optional
    tqdm = None

import yaml

from data.dataset import DatasetConfig, UnderwaterDataset
from metrics import dice_coefficient, mean_iou, psnr, ssim
from models import MultiTaskUNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multi-head U-Net for underwater enhancement.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu, cuda, mps).")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume from.")
    parser.add_argument("--override", type=str, nargs="*", default=None, help="Override config keys: key=value.")
    return parser.parse_args()


def load_config(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def apply_overrides(cfg: Dict, overrides: Optional[List[str]]) -> Dict:
    if not overrides:
        return cfg
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value (got {item})")
        key, value = item.split("=", 1)
        keys = key.split(".")
        node = cfg
        for subkey in keys[:-1]:
            if subkey not in node:
                node[subkey] = {}
            node = node[subkey]
        try:
            node[keys[-1]] = json.loads(value)
        except json.JSONDecodeError:
            node[keys[-1]] = value
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(device_str: Optional[str]) -> torch.device:
    if device_str:
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():  # type: ignore[attr-defined]
        return torch.device("mps")
    return torch.device("cpu")


def build_dataloader(cfg: Dict, split: str, augment: bool) -> DataLoader:
    data_cfg = cfg["data"]
    root_dir = Path(data_cfg["root_dir"])
    csv_path = root_dir / data_cfg[f"{split}_csv"]

    dataset_cfg = DatasetConfig(
        root_dir=root_dir,
        split=split,
        metadata_csv=csv_path,
        mask_dir=data_cfg.get("mask_dir"),
        mask_suffix=data_cfg.get("mask_suffix", "_mask.png"),
        restoration_target_keys=data_cfg.get("restoration_targets", []),
        regression_target_keys=data_cfg.get("regression_targets", []),
        augment=augment,
        crop_size=tuple(data_cfg["crop_size"]) if data_cfg.get("crop_size") else None,
    )
    dataset = UnderwaterDataset(dataset_cfg)
    batch_size = data_cfg.get("batch_size", 4)
    drop_last = False
    if augment and len(dataset) >= batch_size:
        drop_last = True
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=augment,
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=data_cfg.get("pin_memory", True),
        drop_last=drop_last,
    )
    return loader


def correlation_coefficient(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask > 0.5
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device)
    pred_masked = pred[mask]
    target_masked = target[mask]
    pred_mean = pred_masked.mean()
    target_mean = target_masked.mean()
    pred_centered = pred_masked - pred_mean
    target_centered = target_masked - target_mean
    numerator = (pred_centered * target_centered).sum()
    denominator = torch.sqrt(torch.sum(pred_centered ** 2) * torch.sum(target_centered ** 2) + 1e-6)
    if denominator == 0:
        return torch.tensor(0.0, device=pred.device)
    return torch.clamp(numerator / denominator, -1.0, 1.0)


def save_checkpoint(
    path: Path,
    model: MultiTaskUNet,
    optimizer: optim.Optimizer,
    scheduler: Optional[optim.lr_scheduler._LRScheduler],
    scaler: Optional[amp.GradScaler],
    epoch: int,
    best_metric: float,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
    }
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: MultiTaskUNet,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
    scaler: Optional[amp.GradScaler] = None,
) -> Tuple[int, float]:
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model_state"])
    if optimizer and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler and "scheduler_state" in payload:
        scheduler.load_state_dict(payload["scheduler_state"])
    if scaler and "scaler_state" in payload:
        scaler.load_state_dict(payload["scaler_state"])
    return payload.get("epoch", 0), payload.get("best_metric", math.inf)


def train_one_epoch(
    model: MultiTaskUNet,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    scaler: amp.GradScaler,
    device: torch.device,
    loss_cfg: Dict,
    grad_clip: Optional[float],
    scheduler: Optional[optim.lr_scheduler._LRScheduler],
) -> Dict[str, float]:
    model.train()
    total = defaultdict(float)
    num_batches = 0
    iterator = loader
    if tqdm is not None:
        iterator = tqdm(loader, desc="Train", leave=False)

    for batch in iterator:
        num_batches += 1
        images = batch["image"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with amp.autocast(enabled=scaler.is_enabled()):
            outputs = model(images)
            total_loss = torch.tensor(0.0, device=device)

            if "mask" in batch and "segmentation" in outputs and "segmentation" in loss_cfg:
                mask = batch["mask"].to(device, non_blocking=True)
                ce = F.cross_entropy(outputs["segmentation"], mask)
                dice = dice_coefficient(outputs["segmentation"], mask)
                seg_loss = loss_cfg["segmentation"]["ce_weight"] * ce + loss_cfg["segmentation"]["dice_weight"] * (1 - dice)
                total_loss = total_loss + seg_loss
                total["loss_seg_ce"] += ce.detach().item()
                total["loss_seg_dice"] += (1 - dice).detach().item()
                total["dice"] += dice.detach().item()
                total["miou"] += mean_iou(outputs["segmentation"], mask).detach().item()

            if "restoration" in batch and "restoration" in outputs and "restoration" in loss_cfg:
                target = batch["restoration"].to(device, non_blocking=True)
                pred = outputs["restoration"]
                l1 = F.l1_loss(pred, target)
                ssim_val = ssim(pred, target)
                rest_loss = (
                    loss_cfg["restoration"]["l1_weight"] * l1
                    + loss_cfg["restoration"]["ssim_weight"] * (1 - ssim_val)
                )
                total_loss = total_loss + rest_loss
                total["loss_rest_l1"] += l1.detach().item()
                total["loss_rest_ssim"] += (1 - ssim_val).detach().item()

            if "regression" in batch and "regression" in outputs and "regression" in loss_cfg:
                target = batch["regression"].to(device, non_blocking=True)
                mask = batch["regression_mask"].to(device, non_blocking=True)
                pred = outputs["regression"]
                mse = F.mse_loss(pred * mask, target * mask)
                corr = correlation_coefficient(pred, target, mask)
                reg_loss = (
                    loss_cfg["regression"]["mse_weight"] * mse
                    + loss_cfg["regression"]["corr_weight"] * (1 - corr)
                )
                total_loss = total_loss + reg_loss
                total["loss_reg_mse"] += mse.detach().item()
                total["loss_reg_corr"] += (1 - corr).detach().item()

        scaler.scale(total_loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if scheduler and isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            scheduler.step()
        total["loss"] += total_loss.detach().item()

    for key in total:
        total[key] /= max(1, num_batches)
    return total


@torch.no_grad()
def evaluate(
    model: MultiTaskUNet,
    loader: DataLoader,
    device: torch.device,
    loss_cfg: Dict,
) -> Dict[str, float]:
    model.eval()
    total = defaultdict(float)
    num_batches = 0
    iterator = loader
    if tqdm is not None:
        iterator = tqdm(loader, desc="Val", leave=False)

    for batch in iterator:
        num_batches += 1
        images = batch["image"].to(device, non_blocking=True)
        outputs = model(images)
        batch_loss = 0.0

        if "mask" in batch and "segmentation" in outputs and "segmentation" in loss_cfg:
            mask = batch["mask"].to(device, non_blocking=True)
            ce = F.cross_entropy(outputs["segmentation"], mask)
            dice = dice_coefficient(outputs["segmentation"], mask)
            seg_loss = loss_cfg["segmentation"]["ce_weight"] * ce + loss_cfg["segmentation"]["dice_weight"] * (1 - dice)
            batch_loss += seg_loss.item()
            total["dice"] += dice.item()
            total["miou"] += mean_iou(outputs["segmentation"], mask).item()

        if "restoration" in batch and "restoration" in outputs and "restoration" in loss_cfg:
            target = batch["restoration"].to(device, non_blocking=True)
            pred = outputs["restoration"]
            l1 = F.l1_loss(pred, target)
            ssim_val = ssim(pred, target)
            rest_loss = loss_cfg["restoration"]["l1_weight"] * l1 + loss_cfg["restoration"]["ssim_weight"] * (1 - ssim_val)
            batch_loss += rest_loss.item()
            total["ssim"] += ssim_val.item()
            total["psnr"] += psnr(pred, target).item()

        if "regression" in batch and "regression" in outputs and "regression" in loss_cfg:
            target = batch["regression"].to(device, non_blocking=True)
            mask = batch["regression_mask"].to(device, non_blocking=True)
            pred = outputs["regression"]
            mse = F.mse_loss(pred * mask, target * mask)
            corr = correlation_coefficient(pred, target, mask)
            reg_loss = loss_cfg["regression"]["mse_weight"] * mse + loss_cfg["regression"]["corr_weight"] * (1 - corr)
            batch_loss += reg_loss.item()
            total["corr"] += corr.item()

        total["loss"] += batch_loss

    for key in total:
        total[key] /= max(1, num_batches)
    return total


def build_scheduler(
    cfg: Dict,
    optimizer: optim.Optimizer,
    steps_per_epoch: int,
    epochs: int,
) -> Optional[optim.lr_scheduler._LRScheduler]:
    sched_cfg = cfg["training"].get("scheduler")
    if not sched_cfg:
        return None
    name = sched_cfg.get("name", "").lower()
    if name == "onecycle":
        return optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=sched_cfg["max_lr"],
            total_steps=steps_per_epoch * epochs,
            pct_start=sched_cfg.get("pct_start", 0.3),
            div_factor=sched_cfg.get("div_factor", 25.0),
            final_div_factor=sched_cfg.get("final_div_factor", 1e4),
        )
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=sched_cfg.get("eta_min", 1e-6),
        )
    raise ValueError(f"Unsupported scheduler: {name}")


def prepare_model(cfg: Dict, device: torch.device) -> MultiTaskUNet:
    data_cfg = cfg["data"]
    num_restoration_targets = len(data_cfg.get("restoration_targets", []))
    restoration_channels = 3 * num_restoration_targets
    regression_channels = len(data_cfg.get("regression_targets", []))

    model_cfg = cfg["model"]
    model = MultiTaskUNet(
        in_channels=model_cfg.get("in_channels", 3),
        num_classes=model_cfg.get("num_classes", 0),
        regression_channels=regression_channels,
        restoration_channels=restoration_channels,
        encoder_name=model_cfg.get("encoder", "resnet34"),
        encoder_pretrained=model_cfg.get("encoder_pretrained", True),
        decoder_base_channels=model_cfg.get("decoder_base_channels", 256),
    )
    return model.to(device)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args.override)
    set_seed(cfg.get("seed", 1337))
    device = select_device(args.device)

    train_loader = build_dataloader(cfg, "train", augment=True)
    val_loader = build_dataloader(cfg, "val", augment=False)

    model = prepare_model(cfg, device)

    training_cfg = cfg["training"]
    optimizer_name = training_cfg.get("optimizer", "adamw").lower()
    if optimizer_name == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=training_cfg["lr"], weight_decay=training_cfg.get("weight_decay", 0.0))
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=training_cfg["lr"], weight_decay=training_cfg.get("weight_decay", 0.0))
    elif optimizer_name == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=training_cfg["lr"],
            momentum=training_cfg.get("momentum", 0.9),
            weight_decay=training_cfg.get("weight_decay", 0.0),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise ValueError("Training dataloader is empty. Reduce batch size or ensure train split has data.")
    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch, training_cfg["epochs"])
    scaler = amp.GradScaler(enabled=training_cfg.get("amp", True) and device.type != "cpu")
    grad_clip = training_cfg.get("grad_clip")

    start_epoch = 0
    best_metric = math.inf
    if args.resume:
        start_epoch, best_metric = load_checkpoint(args.resume, model, optimizer, scheduler, scaler)
        print(f"[INFO] Resumed from epoch {start_epoch}, best_metric={best_metric:.4f}")

    save_dir = Path(training_cfg.get("save_dir", "outputs"))
    save_dir.mkdir(parents=True, exist_ok=True)

    loss_cfg = cfg["loss"]
    history: List[Dict[str, float]] = []
    epochs = training_cfg["epochs"]
    eval_interval = training_cfg.get("eval_interval", 1)
    log_interval = training_cfg.get("log_interval", 10)

    for epoch in range(start_epoch, epochs):
        start_time = time.time()
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            loss_cfg=loss_cfg,
            grad_clip=grad_clip,
            scheduler=scheduler if not isinstance(scheduler, optim.lr_scheduler.CosineAnnealingLR) else None,
        )
        if scheduler and isinstance(scheduler, optim.lr_scheduler.CosineAnnealingLR):
            scheduler.step()

        if (epoch + 1) % eval_interval == 0 or (epoch + 1) == epochs:
            val_stats = evaluate(model, val_loader, device, loss_cfg)
        else:
            val_stats = {}

        epoch_stats = {"epoch": epoch + 1, **{f"train_{k}": v for k, v in train_stats.items()}, **{f"val_{k}": v for k, v in val_stats.items()}}
        history.append(epoch_stats)

        elapsed = time.time() - start_time
        if (epoch + 1) % log_interval == 0 or (epoch + 1) == epochs:
            print(f"[Epoch {epoch + 1}/{epochs}] time={elapsed:.1f}s "
                  f"train_loss={train_stats.get('loss', 0):.4f} "
                  f"val_loss={val_stats.get('loss', 0):.4f}")

        current_metric = val_stats.get("loss", train_stats.get("loss", 0.0))
        if current_metric < best_metric:
            best_metric = current_metric
            save_checkpoint(
                save_dir / "best_model.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch + 1,
                best_metric,
            )

        if (epoch + 1) % training_cfg.get("checkpoint_interval", 5) == 0 or (epoch + 1) == epochs:
            save_checkpoint(
                save_dir / f"epoch_{epoch + 1:03d}.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch + 1,
                best_metric,
            )

        # Persist training history for reproducibility.
        history_path = save_dir / "training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
