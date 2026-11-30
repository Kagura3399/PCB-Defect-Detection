
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 專案與輸出路徑
root = Path(__file__).resolve().parent
folder = root / "results" / "Comparison_V1_Final"

csv_path = folder / "all_class_results.csv"
output_path = folder / "Fig03_Class_AP50_Heatmap.png"

# 讀取資料
df = pd.read_csv(csv_path)

classes = [
    "Short_circuit",
    "damged",
    "lack_of_part",
    "miss_welding",
    "redundant",
    "slug",
    "spillover",
]

groups = [
    "A_Original",
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined",
]

versions = ["V1", "Final"]

# 設定圖表
fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6),
    constrained_layout=True
)

for ax, version in zip(axes, versions):

    subset = df[df["Version"] == version]

    # 建立類別 × 前處理方式矩陣
    pivot = subset.pivot_table(
        index="Class",
        columns="Group",
        values="AP50",
        aggfunc="mean"
    )

    pivot = pivot.reindex(
        index=classes,
        columns=groups
    )

    # 原始 AP50 為 0～1，轉為百分比
    values = pivot.to_numpy(dtype=float) * 100

    heatmap = ax.imshow(
        values,
        cmap="Blues",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    ax.set_title(
        f"{version} - Per-Class AP50",
        fontsize=15,
        pad=15
    )

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(
        ["Original", "Gaussian", "CLAHE", "Combined"],
        rotation=25,
        ha="right"
    )

    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)

    # 每個格子顯示 AP50
    for i in range(len(classes)):
        for j in range(len(groups)):
            value = values[i, j]

            if np.isnan(value):
                text = "N/A"
                color = "black"
            else:
                text = f"{value:.1f}%"
                color = "white" if value >= 60 else "black"

            ax.text(
                j, i, text,
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                fontweight="medium"
            )

    # 白色格線
    ax.set_xticks(
        np.arange(-0.5, len(groups), 1),
        minor=True
    )
    ax.set_yticks(
        np.arange(-0.5, len(classes), 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=2
    )
    ax.tick_params(which="minor", bottom=False, left=False)

# 共用色條
fig.colorbar(
    heatmap,
    ax=axes,
    shrink=0.85,
    label="AP50 (%)"
)

fig.suptitle(
    "PCB Defect Detection - AP50 Comparison",
    fontsize=17,
    fontweight="bold"
)

# 儲存圖表
plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 確認檔案可正常讀取
from PIL import Image

with Image.open(output_path) as image:
    image.verify()

print("Fig03 修復完成！")
print("輸出位置：", output_path)
print("檔案大小：", output_path.stat().st_size, "bytes")
