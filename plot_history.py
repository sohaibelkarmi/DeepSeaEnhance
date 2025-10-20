import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

HISTORY_PATH = Path("outputs/training_history.json")
if not HISTORY_PATH.exists():
    raise FileNotFoundError(f"{HISTORY_PATH} not found. Run training first.")

with open(HISTORY_PATH, "r", encoding="utf-8") as f:
    history = json.load(f)

df = pd.DataFrame(history)
print("Loaded epochs:", df["epoch"].tolist())

# Inspect available columns
print("Columns:", df.columns.tolist())

metric_groups = {
    "Loss": ["train_loss", "val_loss"],
    "Segmentation": ["train_dice", "val_dice", "train_miou", "val_miou"],
    "Restoration": ["train_loss_rest_l1", "val_ssim", "val_psnr"],
    "Regression": ["train_loss_reg_mse", "val_corr"],
}

for title, columns in metric_groups.items():
    cols = [c for c in columns if c in df.columns]
    if not cols:
        continue
    ax = df.plot(x="epoch", y=cols, marker="o", figsize=(8, 4), title=title)
    ax.set_xlabel("Epoch")
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()
