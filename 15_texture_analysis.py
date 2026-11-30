from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops
from time import perf_counter

# ==================================================
# 1. 基本設定
# ==================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "experiments_final"
OUT = ROOT / "results" / "research_analysis" / "01_Texture"

OUT.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "A_Original",
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined"
]

CLASSES = [
    "Short_circuit",
    "damged",
    "lack_of_part",
    "miss_welding",
    "redundant",
    "slug",
    "spillover"
]

LEVELS = 32
DISTANCES = [1, 2, 4]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

FEATURES = [
    "Contrast",
    "Dissimilarity",
    "Homogeneity",
    "Energy",
    "Correlation",
    "Entropy",
    "Sobel",
    "Laplacian"
]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}

plt.rcParams["font.family"] = [
    "DFKai-SB", "Microsoft JhengHei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

# ==================================================
# 2. 影像與標註讀取
# ==================================================

def read_image(path):
    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(f"無法讀取影像：{path}")

    return image


def get_files(folder, extensions):
    files = {}

    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in files:
                raise ValueError(f"發現重複檔名：{path.stem}")

            files[path.stem] = path

    return files


def read_labels(path):
    labels = []

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = list(map(float, line.split()))
        cls = int(values[0])

        if cls not in range(len(CLASSES)):
            raise ValueError(f"類別編號錯誤：{path}")

        # YOLO Bounding Box
        if len(values) == 5:
            _, cx, cy, bw, bh = values

        # YOLO Segmentation 轉外接矩形
        elif len(values) >= 7 and (len(values) - 1) % 2 == 0:
            points = np.array(values[1:]).reshape(-1, 2)

            x_min, y_min = points.min(axis=0)
            x_max, y_max = points.max(axis=0)

            cx = (x_min + x_max) / 2
            cy = (y_min + y_max) / 2
            bw = x_max - x_min
            bh = y_max - y_min

        else:
            raise ValueError(f"標註格式錯誤：{path}")

        if not np.all(np.isfinite(values)):
            raise ValueError(f"標註含無效數值：{path}")

        if bw <= 0 or bh <= 0:
            raise ValueError(f"標註尺寸錯誤：{path}")

        labels.append((cls, cx, cy, bw, bh))

    return labels


# ==================================================
# 3. 四組資料配對驗證
# ==================================================

image_maps = {}
label_maps = {}
validation = []

print("\n========== 資料配對檢查 ==========")

for group in GROUPS:

    image_maps[group] = get_files(
        DATA / group / "images", EXTENSIONS
    )

    label_maps[group] = get_files(
        DATA / group / "labels", {".txt"}
    )

    image_ids = set(image_maps[group])
    label_ids = set(label_maps[group])

    missing_labels = image_ids - label_ids
    missing_images = label_ids - image_ids

    same_as_original = (
        image_ids == set(image_maps["A_Original"])
    )

    validation.append({
        "Group": group,
        "Images": len(image_ids),
        "Labels": len(label_ids),
        "Missing_Labels": len(missing_labels),
        "Missing_Images": len(missing_images),
        "Same_as_Original": same_as_original
    })

    print(
        f"{group}: "
        f"Images={len(image_ids)}, "
        f"Labels={len(label_ids)}"
    )

validation_df = pd.DataFrame(validation)

validation_df.to_csv(
    OUT / "data_validation.csv",
    index=False,
    encoding="utf-8-sig"
)

print(validation_df.to_string(index=False))

if (
    validation_df["Missing_Labels"].sum() > 0
    or validation_df["Missing_Images"].sum() > 0
    or not validation_df["Same_as_Original"].all()
    or validation_df["Images"].min() == 0
):
    raise RuntimeError("資料配對失敗，請先檢查資料集。")

image_ids = sorted(image_maps["A_Original"])

# 確認四組 Ground Truth 標註一致
for image_id in image_ids:

    original = read_labels(
        label_maps["A_Original"][image_id]
    )

    for group in GROUPS[1:]:

        current = read_labels(
            label_maps[group][image_id]
        )

        if (
            len(original) != len(current)
            or not np.allclose(
                original, current, rtol=0, atol=1e-6
            )
        ):
            raise RuntimeError(
                f"標註不一致：{group}/{image_id}"
            )

print("\n四組影像檔名與標註配對檢查通過！")

# ==================================================
# 4. GLCM 與影像品質特徵
# ==================================================

def calculate_features(gray):

    result = {
        feature: np.nan for feature in FEATURES
    }

    h, w = gray.shape

    if min(h, w) < 3:
        return result

    # 灰階量化：256 Levels → 32 Levels
    quantized = (
        gray.astype(np.uint16) * LEVELS // 256
    ).astype(np.uint8)

    # 所有樣本採用相同 GLCM 距離
    # 過小 ROI 不強制放大
    if min(h, w) > max(DISTANCES):

        glcm = graycomatrix(
            quantized,
            distances=DISTANCES,
            angles=ANGLES,
            levels=LEVELS,
            symmetric=True,
            normed=True
        )

        properties = {
            "Contrast": "contrast",
            "Dissimilarity": "dissimilarity",
            "Homogeneity": "homogeneity",
            "Energy": "energy",
            "Correlation": "correlation"
        }

        for name, prop in properties.items():
            result[name] = float(
                graycoprops(glcm, prop).mean()
            )

        # GLCM Entropy
        probability = glcm.astype(np.float64)

        entropy = -np.sum(
            probability * np.log2(
                np.maximum(probability, 1e-15)
            ),
            axis=(0, 1)
        )

        result["Entropy"] = float(entropy.mean())

    # Sobel 平均梯度強度
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    result["Sobel"] = float(
        np.sqrt(gx ** 2 + gy ** 2).mean()
    )

    # Laplacian Variance
    result["Laplacian"] = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    return result


# ==================================================
# 5. 全圖與 ROI 特徵分析
# ==================================================

global_rows = []
roi_rows = []

start_time = perf_counter()

print("\n========== 開始紋理分析 ==========")

for index, image_id in enumerate(image_ids, start=1):

    labels = read_labels(
        label_maps["A_Original"][image_id]
    )

    original_shape = None

    for group in GROUPS:

        gray = read_image(
            image_maps[group][image_id]
        )

        h, w = gray.shape

        if original_shape is None:
            original_shape = gray.shape

        elif gray.shape != original_shape:
            raise RuntimeError(
                f"影像尺寸不一致：{group}/{image_id}"
            )

        # 全圖特徵
        global_rows.append({
            "Group": group,
            "Image_ID": image_id,
            "Width": w,
            "Height": h,
            **calculate_features(gray)
        })

        # 瑕疵 ROI 特徵
        for roi_id, label in enumerate(labels):

            cls, cx, cy, bw, bh = label

            x1 = max(0, int(np.floor((cx - bw / 2) * w)))
            y1 = max(0, int(np.floor((cy - bh / 2) * h)))

            x2 = min(w, int(np.ceil((cx + bw / 2) * w)))
            y2 = min(h, int(np.ceil((cy + bh / 2) * h)))

            roi = gray[y1:y2, x1:x2]

            if roi.size == 0:
                raise RuntimeError(
                    f"無效 ROI：{image_id}/{roi_id}"
                )

            roi_rows.append({
                "Group": group,
                "Image_ID": image_id,
                "ROI_ID": roi_id,
                "Class_ID": cls,
                "Class": CLASSES[cls],
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2,
                "ROI_Width": x2 - x1,
                "ROI_Height": y2 - y1,
                "ROI_Area": roi.size,
                "Relative_Area": roi.size / (h * w),
                **calculate_features(roi)
            })

    if index % 10 == 0 or index == len(image_ids):

        elapsed = perf_counter() - start_time

        remaining = (
            elapsed / index * (len(image_ids) - index)
        )

        print(
            f"[{index}/{len(image_ids)}] "
            f"{index / len(image_ids) * 100:.1f}% | "
            f"預估剩餘 {remaining / 60:.1f} 分鐘"
        )


# ==================================================
# 6. 儲存原始特徵數據
# ==================================================

global_df = pd.DataFrame(global_rows)
roi_df = pd.DataFrame(roi_rows)

global_df.to_csv(
    OUT / "global_texture.csv",
    index=False,
    encoding="utf-8-sig"
)

roi_df.to_csv(
    OUT / "roi_texture.csv",
    index=False,
    encoding="utf-8-sig"
)

# 平均值、標準差、中位數及有效樣本數
global_summary = global_df.groupby(
    "Group"
)[FEATURES].agg(["mean", "std", "median", "count"])

roi_summary = roi_df.groupby(
    "Group"
)[FEATURES].agg(["mean", "std", "median", "count"])

class_summary = roi_df.groupby(
    ["Class", "Group"]
)[FEATURES].agg(["mean", "std", "median", "count"])

global_summary.to_csv(
    OUT / "global_summary.csv",
    encoding="utf-8-sig"
)

roi_summary.to_csv(
    OUT / "roi_summary.csv",
    encoding="utf-8-sig"
)

class_summary.to_csv(
    OUT / "class_texture_summary.csv",
    encoding="utf-8-sig"
)

# 缺失值檢查
missing = roi_df.groupby("Group")[FEATURES].agg(
    lambda x: x.isna().sum()
)

missing.to_csv(
    OUT / "missing_feature_summary.csv",
    encoding="utf-8-sig"
)

# ==================================================
# 7. 圖表繪製
# ==================================================

SHORT_NAMES = [
    "Original", "Gaussian", "CLAHE", "Combined"
]


def plot_features(df, features, title, filename):

    cols = 3 if len(features) > 2 else 2
    rows = int(np.ceil(len(features) / cols))

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(cols * 4.3, rows * 3.5),
        squeeze=False
    )

    axes = axes.ravel()

    for ax, feature in zip(axes, features):

        data = [
            df.loc[
                df["Group"] == group, feature
            ].dropna().to_numpy()
            for group in GROUPS
        ]

        ax.boxplot(
            data,
            tick_labels=SHORT_NAMES,
            showfliers=False,
            medianprops={"color": "black"},
            boxprops={"color": "0.25"},
            whiskerprops={"color": "0.35"},
            capprops={"color": "0.35"}
        )

        ax.set_title(feature)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.2)

    for ax in axes[len(features):]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()

    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


plot_features(
    global_df,
    FEATURES[:6],
    "全圖 GLCM 紋理特徵比較",
    "Fig01_Global_GLCM.png"
)

plot_features(
    roi_df,
    FEATURES[:6],
    "瑕疵 ROI GLCM 紋理特徵比較",
    "Fig02_ROI_GLCM.png"
)

plot_features(
    global_df,
    FEATURES[6:],
    "全圖邊緣強度與清晰度比較",
    "Fig03_Global_Edge_Sharpness.png"
)

plot_features(
    roi_df,
    FEATURES[6:],
    "瑕疵 ROI 邊緣強度與清晰度比較",
    "Fig04_ROI_Edge_Sharpness.png"
)

# ==================================================
# 8. 各類別特徵相對變化
# ==================================================

means = roi_df.groupby(
    ["Class", "Group"]
)[FEATURES].mean()

change_rows = []

for cls in CLASSES:

    if (cls, "A_Original") not in means.index:
        continue

    baseline = means.loc[(cls, "A_Original")]

    for group in GROUPS[1:]:

        if (cls, group) not in means.index:
            continue

        current = means.loc[(cls, group)]

        change = (
            (current - baseline)
            / baseline.replace(0, np.nan).abs()
            * 100
        )

        change_rows.append({
            "Class": cls,
            "Group": group,
            **change.to_dict()
        })

change_df = pd.DataFrame(change_rows)

change_df.to_csv(
    OUT / "class_texture_change_percent.csv",
    index=False,
    encoding="utf-8-sig"
)

if not change_df.empty:

    heatmap = change_df.set_index(
        ["Class", "Group"]
    )[FEATURES]

    values = heatmap.to_numpy()

    finite = np.abs(values[np.isfinite(values)])
    limit = max(1, np.percentile(finite, 95)) if finite.size else 1

    fig, ax = plt.subplots(figsize=(12, 10))

    im = ax.imshow(
        values,
        cmap="coolwarm",
        aspect="auto",
        vmin=-limit,
        vmax=limit
    )

    ax.set_xticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=35, ha="right")

    ax.set_yticks(range(len(heatmap)))
    ax.set_yticklabels([
        f"{cls} / {group[2:]}"
        for cls, group in heatmap.index
    ])

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):

            value = values[i, j]

            if np.isfinite(value):
                ax.text(
                    j, i, f"{value:.1f}",
                    ha="center", va="center",
                    fontsize=7
                )

    fig.colorbar(im, ax=ax, label="Change (%)")
    ax.set_title("各類別紋理特徵相對原始影像變化率")

    fig.tight_layout()

    fig.savefig(
        OUT / "Fig05_Class_Texture_Change.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# ==================================================
# 9. 顯示實驗結果
# ==================================================

elapsed = perf_counter() - start_time

print("\n========== 全圖特徵平均值 ==========")

print(
    global_df.groupby("Group")[FEATURES]
    .mean().round(4).to_string()
)

print("\n========== ROI 特徵平均值 ==========")

print(
    roi_df.groupby("Group")[FEATURES]
    .mean().round(4).to_string()
)

print("\n========== 各類別 ROI 數量 ==========")

print(
    roi_df.groupby(["Class", "Group"])
    .size().unstack(fill_value=0).to_string()
)

print("\n========== ROI 缺失特徵數量 ==========")
print(missing.to_string())

print("\n========== 實驗完成 ==========")
print(f"每組影像數量：{len(image_ids)}")
print(f"全圖分析筆數：{len(global_df)}")
print(f"ROI 分析筆數：{len(roi_df)}")
print(f"總運算時間：{elapsed / 60:.2f} 分鐘")
print(f"輸出位置：{OUT}")
