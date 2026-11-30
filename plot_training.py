import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path

# 專案與訓練成果路徑
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results" / "PCB_YOLO26s_Baseline"

# 讀取模型訓練數據
df = pd.read_csv(RESULT_DIR / "results.csv")
df.columns = df.columns.str.strip()

# 設定標楷體
font_path = Path("C:/Windows/Fonts/kaiu.ttf")

if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    font_name = font_manager.FontProperties(
        fname=str(font_path)
    ).get_name()
    plt.rcParams["font.family"] = font_name
else:
    print("找不到標楷體，請確認字型是否安裝。")

plt.rcParams["font.size"] = 12
plt.rcParams["axes.unicode_minus"] = False

# 六項損失函數
columns = [
    "train/box_loss",
    "train/cls_loss",
    "train/l1_loss",
    "val/box_loss",
    "val/cls_loss",
    "val/l1_loss"
]

titles = [
    "訓練集－定位損失",
    "訓練集－分類損失",
    "訓練集－L1損失",
    "驗證集－定位損失",
    "驗證集－分類損失",
    "驗證集－L1損失"
]

# 檢查 CSV 欄位是否存在
missing = [
    col for col in ["epoch"] + columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"CSV缺少以下欄位：{missing}\n"
        f"實際欄位：{df.columns.tolist()}"
    )

# 建立 2 × 3 曲線圖
fig, axes = plt.subplots(
    2, 3, figsize=(10, 5.5)
)

for ax, column, title in zip(
    axes.flat, columns, titles
):

    # 繪製實際損失曲線
    ax.plot(
        df["epoch"],
        df[column],
        color="black",
        linewidth=1.2
    )

    # 標示第39輪最佳模型
    ax.axvline(
        x=39,
        color="black",
        linestyle="--",
        linewidth=0.8
    )

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.tick_params(labelsize=12)

    # 移除上方與右側邊線
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 淺灰色水平輔助線
    ax.grid(
        axis="y",
        linestyle=":",
        color="gray",
        alpha=0.25
    )

fig.tight_layout()

# 儲存高解析度圖片
output = RESULT_DIR / "Training_Loss.png"

fig.savefig(
    output,
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

print("訓練曲線繪製完成！")
print("圖片儲存位置：", output)

plt.show()
