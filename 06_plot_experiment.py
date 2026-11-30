
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import font_manager
from matplotlib.colors import LogNorm

# ==========================================
# 0. 專案路徑及繪圖設定
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"
EVAL_DIR = RESULT_DIR / "Evaluation"
DATA_DIR = RESULT_DIR / "Dataset_Analysis"

TRAIN_DIR = RESULT_DIR / "PCB_YOLO26s_Baseline"

OUTPUT_DIR = RESULT_DIR / "Report_Figures_V2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 設定標楷體
font_path = Path("C:/Windows/Fonts/kaiu.ttf")

if font_path.exists():

    font_manager.fontManager.addfont(str(font_path))

    font_name = font_manager.FontProperties(
        fname=str(font_path)
    ).get_name()

    plt.rcParams["font.family"] = [
        font_name,
        "DejaVu Sans"
    ]

else:
    print("提醒：找不到標楷體，中文可能無法正常顯示")

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

# 四組實驗資料夾名稱
groups = [
    "A_Original",
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined"
]

group_names = [
    "A. Original",
    "B. Gaussian Blur",
    "C. CLAHE",
    "D. Gaussian + CLAHE"
]

# 延續 YOLO 原始配色
group_colors = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728"
]

class_names = [
    "Short_circuit",
    "damged",
    "lack_of_part",
    "miss_welding",
    "redundant",
    "slug",
    "spillover"
]

class_colors = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2"
]


# ==========================================
# 1. 共用圖片處理函數
# ==========================================

def save_figure(fig, filename):

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.15,
        facecolor="white"
    )

    plt.close(fig)

    print("完成：", filename)


def combine_images(
    image_paths,
    titles,
    filename,
    rows=2,
    cols=2,
    figsize=(18, 12)
):

    # 直接讀取原始 YOLO 圖片
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=figsize,
        squeeze=False
    )

    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for ax, path, title in zip(
        axes, image_paths, titles
    ):

        if path.exists():

            image = mpimg.imread(str(path))
            ax.imshow(image)

        else:

            ax.text(
                0.5, 0.5,
                f"找不到圖片\n{path.name}",
                ha="center",
                va="center",
                fontsize=12
            )

            print("缺少圖片：", path)

        ax.set_title(
            title,
            fontsize=14,
            pad=10
        )

    fig.tight_layout(
        pad=1.0,
        w_pad=0.8,
        h_pad=1.5
    )

    save_figure(fig, filename)


# ==========================================
# 2. 保留原始模型訓練曲線
# ==========================================

training_image = TRAIN_DIR / "results.png"

if training_image.exists():

    shutil.copy2(
        training_image,
        OUTPUT_DIR / "Fig00_Training_Results.png"
    )

    print("完成：Fig00_Training_Results.png")

else:
    print("找不到原始模型訓練曲線")


# ==========================================
# 圖1：A組四種辨識效能曲線
# ==========================================

print("\n開始整合原始 YOLO 圖表")

a_dir = EVAL_DIR / "A_Original"

combine_images(

    image_paths=[
        a_dir / "BoxF1_curve.png",
        a_dir / "BoxPR_curve.png",
        a_dir / "BoxP_curve.png",
        a_dir / "BoxR_curve.png"
    ],

    titles=[
        "(a) F1-Confidence Curve",
        "(b) Precision-Recall Curve",
        "(c) Precision-Confidence Curve",
        "(d) Recall-Confidence Curve"
    ],

    filename="Fig01_Baseline_Performance_Curves.png",

    rows=2,
    cols=2,
    figsize=(18, 12)
)


# ==========================================
# 圖2：四組 Precision-Recall 曲線比較
# ==========================================

combine_images(

    image_paths=[
        EVAL_DIR / group / "BoxPR_curve.png"
        for group in groups
    ],

    titles=[
        "(a) Original",
        "(b) Gaussian Blur",
        "(c) CLAHE",
        "(d) Gaussian + CLAHE"
    ],

    filename="Fig02_PR_Curve_Comparison.png",

    rows=2,
    cols=2,
    figsize=(18, 12)
)


# ==========================================
# 圖3：四組 F1-Confidence 曲線比較
# ==========================================

combine_images(

    image_paths=[
        EVAL_DIR / group / "BoxF1_curve.png"
        for group in groups
    ],

    titles=[
        "(a) Original",
        "(b) Gaussian Blur",
        "(c) CLAHE",
        "(d) Gaussian + CLAHE"
    ],

    filename="Fig03_F1_Curve_Comparison.png",

    rows=2,
    cols=2,
    figsize=(18, 12)
)


# ==========================================
# 圖4：A組原始及正規化混淆矩陣
# ==========================================

combine_images(

    image_paths=[
        a_dir / "confusion_matrix.png",
        a_dir / "confusion_matrix_normalized.png"
    ],

    titles=[
        "(a) Confusion Matrix",
        "(b) Normalized Confusion Matrix"
    ],

    filename="Fig04_Baseline_Confusion_Matrix.png",

    rows=1,
    cols=2,
    figsize=(18, 8)
)


# ==========================================
# 圖5：四組正規化混淆矩陣比較
# ==========================================

combine_images(

    image_paths=[
        EVAL_DIR / group /
        "confusion_matrix_normalized.png"
        for group in groups
    ],

    titles=[
        "(a) Original",
        "(b) Gaussian Blur",
        "(c) CLAHE",
        "(d) Gaussian + CLAHE"
    ],

    filename="Fig05_Confusion_Matrix_Comparison.png",

    rows=2,
    cols=2,
    figsize=(16, 14)
)


# ==========================================
# 圖6：A組人工標註與模型辨識結果
# ==========================================

# 分別輸出 Batch 0、1、2 的比較圖
for batch in range(3):

    combine_images(

        image_paths=[
            a_dir / f"val_batch{batch}_labels.jpg",
            a_dir / f"val_batch{batch}_pred.jpg"
        ],

        titles=[
            "(a) Ground Truth",
            "(b) YOLO26s Prediction"
        ],

        filename=(
            f"Fig06_{batch + 1}_"
            "Ground_Truth_vs_Prediction.png"
        ),

        rows=2,
        cols=1,
        figsize=(12, 16)
    )


# ==========================================
# 3. 讀取04與05輸出的實驗數據
# ==========================================

overall = pd.read_csv(
    EVAL_DIR / "overall_results.csv"
)

class_ap = pd.read_csv(
    EVAL_DIR / "class_AP50_comparison.csv"
)

distribution = pd.read_csv(
    DATA_DIR / "class_distribution.csv"
)

annotation = pd.read_csv(
    DATA_DIR / "annotation_format.csv"
)

# 統一排列順序
overall = (
    overall
    .set_index("Group")
    .loc[groups]
)

class_ap = (
    class_ap
    .set_index("Class")
    .loc[class_names]
)

distribution = (
    distribution
    .set_index("Class")
    .loc[class_names]
)


# ==========================================
# 圖7：四組整體辨識效能比較
# ==========================================

metrics = [
    "Precision",
    "Recall",
    "mAP50",
    "mAP50_95"
]

metric_names = [
    "Precision",
    "Recall",
    "mAP@50",
    "mAP@50-95"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9)
)

for ax, metric, title in zip(
    axes.flatten(),
    metrics,
    metric_names
):

    values = overall[metric].values * 100

    bars = ax.bar(
        ["A", "B", "C", "D"],
        values,
        color=group_colors,
        width=0.6,
        edgecolor="black",
        linewidth=0.6
    )

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1.5,
            f"{value:.2f}%",
            ha="center",
            va="bottom"
        )

    ax.set_title(title)
    ax.set_ylabel("辨識效能 (%)")
    ax.set_ylim(0, 110)

    ax.grid(
        axis="y",
        alpha=0.25,
        linestyle="--"
    )

    ax.set_axisbelow(True)

handles = [
    plt.Rectangle(
        (0, 0), 1, 1,
        color=color
    )
    for color in group_colors
]

fig.legend(
    handles,
    group_names,
    loc="upper center",
    ncol=4,
    frameon=True
)

fig.tight_layout(
    rect=[0, 0, 1, 0.94]
)

save_figure(
    fig,
    "Fig07_Overall_Metrics_Comparison.png"
)


# ==========================================
# 圖8：四組運算時間比較
# ==========================================

time_columns = [
    "OpenCV_Preprocess_ms",
    "YOLO_Preprocess_ms",
    "Inference_ms",
    "Postprocess_ms"
]

time_names = [
    "額外影像前處理",
    "YOLO預處理",
    "模型推論",
    "結果後處理"
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5.5)
)

x = np.arange(len(groups))
bottom = np.zeros(len(groups))

# (a) 各階段運算時間堆疊圖
ax = axes[0]

for i, column in enumerate(time_columns):

    values = overall[column].values

    ax.bar(
        x,
        values,
        bottom=bottom,
        width=0.6,
        color=group_colors[i],
        edgecolor="black",
        linewidth=0.5,
        label=time_names[i]
    )

    bottom += values

for i, total in enumerate(bottom):

    ax.text(
        i,
        total + 0.4,
        f"{total:.2f}",
        ha="center"
    )

ax.set_xticks(x)
ax.set_xticklabels(["A", "B", "C", "D"])

ax.set_ylabel("處理時間 (ms/張)")
ax.set_title("(a) 各階段運算時間")
ax.set_ylim(0, max(bottom) * 1.35)

ax.legend(loc="upper left")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

# (b) 運算時間與辨識效能關聯
ax = axes[1]

offsets = [
    (8, 10),
    (8, -18),
    (-10, 10),
    (-10, 10)
]

for i, group in enumerate(groups):

    time_value = overall.loc[
        group, "Estimated_Total_ms"
    ]

    ap_value = overall.loc[
        group, "mAP50"
    ] * 100

    ax.scatter(
        time_value,
        ap_value,
        color=group_colors[i],
        s=90,
        edgecolor="black",
        zorder=3
    )

    ax.annotate(
        group_names[i],
        (time_value, ap_value),
        xytext=offsets[i],
        textcoords="offset points",
        fontsize=11,
        ha="right" if i >= 2 else "left"
    )

ax.set_xlabel("估算處理時間 (ms/張)")
ax.set_ylabel("mAP@50 (%)")

ax.set_title("(b) 運算時間與辨識效能關聯")

ax.set_xlim(
    overall["Estimated_Total_ms"].min() - 2,
    overall["Estimated_Total_ms"].max() + 3
)

ax.set_ylim(
    overall["mAP50"].min() * 100 - 3,
    overall["mAP50"].max() * 100 + 3
)

ax.grid(alpha=0.3)

fig.tight_layout()

save_figure(
    fig,
    "Fig08_Processing_Time_Analysis.png"
)


# ==========================================
# 圖9：資料集類別分布分析
# 根據05_dataset_analysis.py
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

split_columns = [
    "train",
    "valid",
    "test",
    "Total"
]

split_titles = [
    "(a) 訓練集類別分布",
    "(b) 驗證集類別分布",
    "(c) 測試集類別分布",
    "(d) 全部資料集類別分布"
]

for ax, split, title in zip(
    axes.flatten(),
    split_columns,
    split_titles
):

    values = distribution[split].values

    bars = ax.barh(
        class_names,
        values,
        color=class_colors,
        edgecolor="black",
        linewidth=0.5
    )

    total = values.sum()

    for bar, value in zip(bars, values):

        ratio = (
            value / total * 100
            if total > 0 else 0
        )

        ax.text(
            value + max(values) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,} ({ratio:.1f}%)",
            va="center",
            fontsize=11
        )

    ax.set_title(title)
    ax.set_xlabel("瑕疵標註數量 (個)")
    ax.set_xlim(0, max(values) * 1.4)

    ax.invert_yaxis()

    ax.grid(
        axis="x",
        alpha=0.25
    )

    ax.set_axisbelow(True)

fig.tight_layout()

save_figure(
    fig,
    "Fig09_Dataset_Class_Distribution.png"
)


# ==========================================
# 圖10：訓練樣本數量與辨識效能關聯
# 結合04與05的結果
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5.5)
)

# (a) 訓練樣本數量與AP關聯
ax = axes[0]

for i, name in enumerate(class_names):

    count = distribution.loc[name, "train"]

    ap = class_ap.loc[
        name, "A_Original"
    ] * 100

    ax.scatter(
        count,
        ap,
        s=90,
        color=class_colors[i],
        edgecolor="black",
        label=name
    )

# 對數座標可清楚呈現少數類別
ax.set_xscale("log")

ax.set_xlabel("訓練集標註數量 (對數尺度)")
ax.set_ylabel("AP@50 (%)")

ax.set_title("(a) 訓練標註數量與辨識效能")

ax.set_ylim(0, 110)
ax.grid(True, alpha=0.3)
ax.legend(loc="lower right", fontsize=10)

# (b) 四組各類別AP變化
ax = axes[1]

for i, name in enumerate(class_names):

    values = (
        class_ap.loc[name, groups]
        .values * 100
    )

    ax.plot(
        ["A", "B", "C", "D"],
        values,
        marker="o",
        markersize=5,
        linewidth=2,
        color=class_colors[i],
        label=name
    )

ax.set_title("(b) 各類別辨識效能變化")
ax.set_xlabel("影像前處理實驗組別")
ax.set_ylabel("AP@50 (%)")

ax.set_ylim(0, 110)
ax.grid(True, alpha=0.3)

ax.legend(
    loc="lower left",
    fontsize=10
)

fig.tight_layout()

save_figure(
    fig,
    "Fig10_Class_Imbalance_and_AP.png"
)


# ==========================================
# 圖11：標註格式統計
# 根據05_dataset_analysis.py
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

box_total = annotation[
    "Bounding_Box"
].sum()

polygon_total = annotation[
    "Polygon"
].sum()

annotation_total = box_total + polygon_total

# (a) 標註格式比例
ax = axes[0]

if annotation_total > 0:

    ax.pie(
        [box_total, polygon_total],
        colors=["#1f77b4", "#ff7f0e"],
        startangle=90,
        wedgeprops={
            "width": 0.4,
            "edgecolor": "white"
        }
    )

    ax.text(
        0, 0.08,
        f"{annotation_total:,}",
        ha="center",
        fontsize=22
    )

    ax.text(
        0, -0.15,
        "瑕疵標註總數",
        ha="center"
    )

    ax.legend(
        [
            f"Bounding Box：{box_total:,} "
            f"({box_total / annotation_total:.2%})",

            f"Polygon：{polygon_total:,} "
            f"({polygon_total / annotation_total:.2%})"
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.15)
    )

ax.set_title("(a) 資料集標註格式比例")

# (b) 多邊形標註數量
ax = axes[1]

bars = ax.bar(
    annotation["Split"],
    annotation["Polygon"],
    color=[
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c"
    ],
    edgecolor="black",
    linewidth=0.5
)

for bar, value in zip(
    bars, annotation["Polygon"]
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value}",
        ha="center"
    )

ax.set_title("(b) 各資料集多邊形標註數量")
ax.set_ylabel("多邊形標註數量 (個)")

ax.set_ylim(
    0,
    max(1, annotation["Polygon"].max()) * 1.25
)

ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()

save_figure(
    fig,
    "Fig11_Annotation_Format_Analysis.png"
)


# ==========================================
# 圖12：四組各類別AP50熱圖
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 7)
)

values = class_ap[groups].values * 100

heatmap = ax.imshow(
    values,
    cmap="Blues",
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(
    np.arange(len(groups))
)

ax.set_xticklabels([
    "Original",
    "Gaussian",
    "CLAHE",
    "Combined"
])

ax.set_yticks(
    np.arange(len(class_names))
)

ax.set_yticklabels(class_names)

for i in range(len(class_names)):

    for j in range(len(groups)):

        value = values[i, j]

        if np.isnan(value):
            label = "N/A"
        else:
            label = f"{value:.2f}%"

        ax.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            fontsize=12,
            color=(
                "white"
                if value >= 65
                else "black"
            )
        )

ax.set_xlabel("影像前處理方法")
ax.set_ylabel("PCB瑕疵類別")

ax.set_title(
    "不同影像前處理方法之 AP@50 比較"
)

cbar = fig.colorbar(
    heatmap,
    ax=ax
)

cbar.set_label("AP@50 (%)")

fig.tight_layout()

save_figure(
    fig,
    "Fig12_Class_AP50_Heatmap.png"
)


# ==========================================
# 完成
# ==========================================

print("\n" + "=" * 60)

print("所有研究圖表繪製完成！")
print("原始 YOLO 圖表已完整保留")
print("統計圖表依據實際 CSV 數據繪製")

print("圖片儲存位置：")
print(OUTPUT_DIR)

print("=" * 60)