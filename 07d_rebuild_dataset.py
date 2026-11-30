from pathlib import Path
from collections import defaultdict
import shutil
import hashlib
import random

import cv2
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity


# ============================================================
# 1. 基本設定
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
NEW_DATA_DIR = BASE_DIR / "dataset_v2"

OUTPUT_DIR = BASE_DIR / "results" / "Dataset_Rebuild"

SPLITS = ["train", "valid", "test"]

TARGET_RATIOS = np.array([0.8, 0.1, 0.1])

SEED = 42

PHASH_THRESHOLD = 8
SSIM_THRESHOLD = 0.90
REVIEW_THRESHOLD = 0.75

IMAGE_SIZE = 128
SPLIT_TRIALS = 100

random.seed(SEED)
np.random.seed(SEED)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if NEW_DATA_DIR.exists():
    raise FileExistsError(
        "dataset_v2 已存在，請先備份或重新命名，"
        "避免覆蓋既有資料集。"
    )


# ============================================================
# 2. 讀取資料集類別
# ============================================================

with open(
    DATA_DIR / "data.yaml",
    "r",
    encoding="utf-8"
) as f:
    config = yaml.safe_load(f)

names = config["names"]

if isinstance(names, dict):
    names = [
        names[i] if i in names else names[str(i)]
        for i in range(len(names))
    ]

NC = len(names)

print("=" * 60)
print("PCB Dataset Rebuild V2")
print("=" * 60)

print("瑕疵類別：", names)


# ============================================================
# 3. 影像讀取與來源識別
# ============================================================

def read_image(path):

    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(f"無法讀取影像：{path}")

    return image


def get_source_name(filename):

    # 移除 Roboflow 自動產生的雜湊後綴
    source = filename.lower()

    if ".rf." in source:
        source = source.split(".rf.")[0]
    else:
        source = Path(source).stem

    return source


def get_transforms(gray):

    # 原始影像及四種旋轉角度
    rotations = [
        np.rot90(gray, k)
        for k in range(4)
    ]

    # 加入鏡像版本，共八種方向
    transforms = rotations + [
        np.fliplr(img)
        for img in rotations
    ]

    return [
        np.ascontiguousarray(img)
        for img in transforms
    ]


def calculate_phash(gray):

    small = cv2.resize(
        gray,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    dct = cv2.dct(
        np.float32(small)
    )

    low_frequency = dct[:8, :8].flatten()

    median = np.median(low_frequency[1:])

    bits = low_frequency > median

    # 排除直流成分
    bits[0] = False

    value = 0

    for bit in bits:
        value = (value << 1) | int(bit)

    return np.uint64(value)


def bit_count_array(values):

    # 相容不同 NumPy 版本
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)

    values = np.ascontiguousarray(values)

    byte_values = values.view(
        np.uint8
    ).reshape(values.shape + (8,))

    return BIT_COUNT_TABLE[byte_values].sum(axis=-1)


BIT_COUNT_TABLE = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)


# ============================================================
# 4. 標註格式統一
# ============================================================

annotation_issues = []


def convert_labels(label_path, split):

    counts = np.zeros(NC, dtype=int)

    output_lines = []
    seen = set()

    polygon_count = 0

    if not label_path.exists():
        raise FileNotFoundError(
            f"缺少標註檔案：{label_path}"
        )

    lines = label_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line_number, line in enumerate(lines, 1):

        if not line.strip():
            continue

        try:

            parts = line.split()

            class_id = int(parts[0])

            coords = np.array(
                [float(x) for x in parts[1:]],
                dtype=float
            )

            if not 0 <= class_id < NC:
                raise ValueError("Invalid class ID")

            if not np.all(np.isfinite(coords)):
                raise ValueError("Non-finite coordinates")

            if np.any(coords < 0) or np.any(coords > 1):
                raise ValueError("Coordinates outside [0, 1]")

            # 原始 Bounding Box
            if len(coords) == 4:

                xc, yc, w, h = coords

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid box size")

                xmin = xc - w / 2
                xmax = xc + w / 2

                ymin = yc - h / 2
                ymax = yc + h / 2

            # Polygon 轉換為 Bounding Box
            elif len(coords) >= 6 and len(coords) % 2 == 0:

                points = coords.reshape(-1, 2)

                xmin = points[:, 0].min()
                xmax = points[:, 0].max()

                ymin = points[:, 1].min()
                ymax = points[:, 1].max()

                polygon_count += 1

            else:
                raise ValueError("Invalid annotation format")

            # 防止極小的座標誤差造成超出影像
            xmin, ymin, xmax, ymax = np.clip(
                [xmin, ymin, xmax, ymax],
                0,
                1
            )

            w = xmax - xmin
            h = ymax - ymin

            if w <= 0 or h <= 0:
                raise ValueError("Empty bounding box")

            xc = (xmin + xmax) / 2
            yc = (ymin + ymax) / 2

            if w < 1e-8 or h < 1e-8:
                raise ValueError("Bounding box too small")

            key = (
                class_id,
                round(xc, 8),
                round(yc, 8),
                round(w, 8),
                round(h, 8)
            )

            if key in seen:

                annotation_issues.append({
                    "Split": split,
                    "File": label_path.name,
                    "Line": line_number,
                    "Issue": "Duplicate box removed"
                })

                continue

            seen.add(key)

            new_line = (
                f"{class_id} "
                f"{xc:.8f} {yc:.8f} "
                f"{w:.8f} {h:.8f}"
            )

            output_lines.append(new_line)

            counts[class_id] += 1

        except (ValueError, IndexError) as e:

            annotation_issues.append({
                "Split": split,
                "File": label_path.name,
                "Line": line_number,
                "Issue": str(e)
            })

            raise ValueError(
                f"標註內容需要人工修正："
                f"{label_path}，第 {line_number} 行：{e}"
            ) from e

    return output_lines, counts, polygon_count


# ============================================================
# 5. 建立全部影像索引
# ============================================================

records = []
all_hashes = []
thumbnails = []

total_polygons = 0

for split in SPLITS:

    image_dir = DATA_DIR / split / "images"
    label_dir = DATA_DIR / split / "labels"

    images = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [
            ".jpg", ".jpeg", ".png",
            ".bmp", ".webp"
        ]
    ])

    print(f"\n建立影像索引：{split}")

    for index, image_path in enumerate(images, 1):

        image = read_image(image_path)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        thumb = cv2.resize(
            gray,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        transforms = get_transforms(thumb)

        hashes = [
            calculate_phash(img)
            for img in transforms
        ]

        label_path = (
            label_dir /
            f"{image_path.stem}.txt"
        )

        labels, counts, polygons = convert_labels(
            label_path,
            split
        )

        total_polygons += polygons

        pixel_hash = hashlib.sha256(
            str(image.shape).encode() +
            image.tobytes()
        ).hexdigest()

        records.append({
            "Index": len(records),
            "Original_Split": split,
            "Image_Path": image_path,
            "Label_Path": label_path,
            "Source": get_source_name(image_path.name),
            "Pixel_Hash": pixel_hash,
            "Labels": labels,
            "Counts": counts,
            "Polygon_Count": polygons
        })

        thumbnails.append(thumb)
        all_hashes.append(hashes)

        if index % 500 == 0 or index == len(images):
            print(f"{index}/{len(images)}")

N = len(records)

all_hashes = np.array(
    all_hashes,
    dtype=np.uint64
)

print("\n原始影像總數：", N)
print("Polygon 轉換數量：", total_polygons)


# ============================================================
# 6. Union-Find 同源影像分組
# ============================================================

parent = list(range(N))
group_size = [1] * N


def find(x):

    while parent[x] != x:

        parent[x] = parent[parent[x]]

        x = parent[x]

    return x


def union(a, b):

    ra = find(a)
    rb = find(b)

    if ra == rb:
        return False

    if group_size[ra] < group_size[rb]:
        ra, rb = rb, ra

    parent[rb] = ra
    group_size[ra] += group_size[rb]

    return True


source_groups = {}
pixel_groups = {}

merge_records = []
review_records = []


# 第一階段：相同來源檔名及相同像素
print("\n開始依來源檔名分組")

for i, record in enumerate(records):

    source = record["Source"]
    pixel_hash = record["Pixel_Hash"]

    if source in source_groups:

        j = source_groups[source]

        if union(i, j):

            merge_records.append({
                "Image_A": str(records[j]["Image_Path"]),
                "Image_B": str(record["Image_Path"]),
                "Reason": "Same_Source_Name",
                "pHash_Distance": None,
                "SSIM": None
            })

    else:
        source_groups[source] = i

    if pixel_hash in pixel_groups:

        j = pixel_groups[pixel_hash]

        if union(i, j):

            merge_records.append({
                "Image_A": str(records[j]["Image_Path"]),
                "Image_B": str(record["Image_Path"]),
                "Reason": "Identical_Pixels",
                "pHash_Distance": 0,
                "SSIM": 1.0
            })

    else:
        pixel_groups[pixel_hash] = i


# 第二階段：影像內容相似度
print("\n開始比對旋轉及翻轉影像")

for i in range(1, N):

    # 目前影像的八種方向，
    # 與之前所有影像的原始方向比較
    xor_values = np.bitwise_xor(
        all_hashes[i, :, None],
        all_hashes[None, :i, 0]
    )

    distances = bit_count_array(xor_values)

    min_distances = distances.min(axis=0)

    candidates = np.flatnonzero(
        min_distances <= PHASH_THRESHOLD
    )

    transformed = None

    for j in candidates:

        j = int(j)

        if find(i) == find(j):
            continue

        if transformed is None:
            transformed = get_transforms(
                thumbnails[i]
            )

        possible_directions = np.flatnonzero(
            distances[:, j] <= PHASH_THRESHOLD
        )

        best_ssim = -1.0

        for direction in possible_directions:

            score = structural_similarity(
                transformed[int(direction)],
                thumbnails[j],
                data_range=255
            )

            best_ssim = max(
                best_ssim,
                float(score)
            )

        distance = int(min_distances[j])

        pair = {
            "Image_A": str(records[j]["Image_Path"]),
            "Image_B": str(records[i]["Image_Path"]),
            "pHash_Distance": distance,
            "SSIM": best_ssim
        }

        if best_ssim >= SSIM_THRESHOLD:

            if union(i, j):

                merge_records.append({
                    **pair,
                    "Reason": "Visual_Similarity"
                })

        elif (
            best_ssim >= REVIEW_THRESHOLD
            or distance <= 4
        ):

            review_records.append({
                **pair,
                "Index_A": j,
                "Index_B": i,
                "Reason": "Needs_Review"
            })

    if (i + 1) % 200 == 0 or i + 1 == N:
        print(f"{i + 1}/{N}")


# ============================================================
# 7. 整理同源影像群組
# ============================================================

groups = defaultdict(list)

for i in range(N):
    groups[find(i)].append(i)

group_members = list(groups.values())

G = len(group_members)

group_ids = {}

group_features = []

for gid, members in enumerate(group_members):

    counts = np.sum(
        [records[i]["Counts"] for i in members],
        axis=0
    )

    group_features.append(
        np.concatenate([
            [len(members)],
            counts
        ])
    )

    for i in members:
        group_ids[i] = gid

group_features = np.array(
    group_features,
    dtype=float
)

total_features = group_features.sum(axis=0)

class_group_counts = (
    group_features[:, 1:] > 0
).sum(axis=0)

print("\n來源群組數：", G)

print(
    "最大影像群組：",
    max(len(m) for m in group_members)
)

print("\n各類別獨立候選群組數：")

for name, count in zip(names, class_group_counts):
    print(name, ":", count)


# ============================================================
# 8. 群組化資料集劃分
# ============================================================

# 第一欄為影像數量，其餘為七類瑕疵標註數
targets = (
    TARGET_RATIOS[:, None] *
    total_features[None, :]
)

scale = np.maximum(targets, 1)

weights = np.array(
    [3.0] + [1.0] * NC
)

available_classes = total_features[1:] > 0

coverable_classes = class_group_counts >= 3


def split_score(current):

    # 衡量影像數量及各類別比例與目標的差異
    ratio_error = np.sum(
        weights *
        ((current - targets) / scale) ** 2
    )

    # 避免訓練集缺少某類瑕疵
    missing_train = np.sum(
        (current[0, 1:] == 0) &
        available_classes
    )

    # 有至少三個候選來源群組的類別，
    # 儘可能讓驗證集及測試集都有樣本
    missing_eval = np.sum(
        (current[1:, 1:] == 0) &
        coverable_classes[None, :]
    )

    empty_split = np.sum(
        current[:, 0] == 0
    )

    return (
        ratio_error +
        1000 * missing_train +
        100 * missing_eval +
        10000 * empty_split
    )


rng = np.random.default_rng(SEED)

rarity = np.sum(
    (
        group_features[:, 1:] > 0
    ) / np.maximum(class_group_counts, 1),
    axis=1
)

priority = (
    group_features[:, 0] / max(N, 1)
    + rarity
)

best_assignment = None
best_score = float("inf")

print("\n開始搜尋較佳資料集劃分")

for trial in range(SPLIT_TRIALS):

    current = np.zeros(
        (3, NC + 1),
        dtype=float
    )

    assignment = np.full(
        G,
        -1,
        dtype=int
    )

    # 優先安排較大型及稀有類別群組
    noise = rng.uniform(0.8, 1.2, G)

    order = np.argsort(
        -(priority * noise)
    )

    for gid in order:

        feature = group_features[gid]

        scores = []

        for s in range(3):

            trial_current = current.copy()

            trial_current[s] += feature

            scores.append(
                split_score(trial_current)
            )

        selected = int(np.argmin(scores))

        assignment[gid] = selected

        current[selected] += feature

    score = split_score(current)

    if score < best_score:

        best_score = score

        best_assignment = assignment.copy()

    if (trial + 1) % 20 == 0:
        print(f"{trial + 1}/{SPLIT_TRIALS}")


# 計算最終資料分布
final_features = np.zeros(
    (3, NC + 1),
    dtype=int
)

for gid, split_id in enumerate(best_assignment):

    final_features[split_id] += (
        group_features[gid].astype(int)
    )

if np.any(final_features[:, 0] == 0):
    raise RuntimeError("資料劃分失敗：存在空集合")

if np.any(
    (final_features[0, 1:] == 0) &
    available_classes
):
    raise RuntimeError("訓練集缺少瑕疵類別")


# ============================================================
# 9. 建立 dataset_v2
# ============================================================

for split in SPLITS:

    (NEW_DATA_DIR / split / "images").mkdir(
        parents=True,
        exist_ok=True
    )

    (NEW_DATA_DIR / split / "labels").mkdir(
        parents=True,
        exist_ok=True
    )

manifest = []

print("\n開始建立 dataset_v2")

for i, record in enumerate(records):

    gid = group_ids[i]

    new_split = SPLITS[
        best_assignment[gid]
    ]

    image_path = record["Image_Path"]

    # 使用唯一檔名，避免跨原始集合檔案互相覆蓋
    new_stem = (
        f"{record['Original_Split']}_"
        f"{i:05d}"
    )

    new_name = new_stem + image_path.suffix.lower()

    new_image_path = (
        NEW_DATA_DIR /
        new_split /
        "images" /
        new_name
    )

    new_label_path = (
        NEW_DATA_DIR /
        new_split /
        "labels" /
        f"{new_stem}.txt"
    )

    shutil.copy2(
        image_path,
        new_image_path
    )

    label_text = "\n".join(
        record["Labels"]
    )

    if label_text:
        label_text += "\n"

    new_label_path.write_text(
        label_text,
        encoding="utf-8"
    )

    manifest.append({
        "Group_ID": f"G{gid:05d}",
        "Original_Split": record["Original_Split"],
        "New_Split": new_split,
        "Original_File": image_path.name,
        "Original_Path": str(image_path),
        "New_File": new_name,
        "Source": record["Source"],
        "Instances": int(record["Counts"].sum()),
        "Converted_Polygons": record["Polygon_Count"]
    })

    if (i + 1) % 500 == 0 or i + 1 == N:
        print(f"{i + 1}/{N}")


# ============================================================
# 10. 建立 YOLO data.yaml
# ============================================================

new_config = {
    "path": NEW_DATA_DIR.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": NC,
    "names": names
}

with open(
    NEW_DATA_DIR / "data.yaml",
    "w",
    encoding="utf-8"
) as f:

    yaml.safe_dump(
        new_config,
        f,
        allow_unicode=True,
        sort_keys=False
    )


# ============================================================
# 11. 輸出群組與人工審查紀錄
# ============================================================

manifest_df = pd.DataFrame(manifest)

manifest_df.to_csv(
    OUTPUT_DIR / "dataset_manifest.csv",
    index=False,
    encoding="utf-8-sig"
)

merge_df = pd.DataFrame(
    merge_records,
    columns=[
        "Image_A",
        "Image_B",
        "Reason",
        "pHash_Distance",
        "SSIM"
    ]
)

merge_df.to_csv(
    OUTPUT_DIR / "group_merge_records.csv",
    index=False,
    encoding="utf-8-sig"
)

review_columns = [
    "Image_A",
    "Image_B",
    "Index_A",
    "Index_B",
    "pHash_Distance",
    "SSIM",
    "Reason"
]

review_df = pd.DataFrame(
    review_records,
    columns=review_columns
)

# 僅保留重新劃分後仍跨集合的疑似影像配對
cross_split_reviews = []

for record in review_records:

    i = record["Index_A"]
    j = record["Index_B"]

    split_a = SPLITS[
        best_assignment[group_ids[i]]
    ]

    split_b = SPLITS[
        best_assignment[group_ids[j]]
    ]

    if split_a != split_b:

        cross_split_reviews.append({
            **record,
            "New_Split_A": split_a,
            "New_Split_B": split_b
        })

review_df.to_csv(
    OUTPUT_DIR / "similarity_review.csv",
    index=False,
    encoding="utf-8-sig"
)

cross_review_df = pd.DataFrame(
    cross_split_reviews,
    columns=review_columns + [
        "New_Split_A",
        "New_Split_B"
    ]
)

cross_review_df.to_csv(
    OUTPUT_DIR / "cross_split_review.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    annotation_issues,
    columns=[
        "Split",
        "File",
        "Line",
        "Issue"
    ]
).to_csv(
    OUTPUT_DIR / "annotation_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

group_summary = (
    manifest_df
    .groupby(["Group_ID", "New_Split"])
    .size()
    .reset_index(name="Images")
)

group_summary.to_csv(
    OUTPUT_DIR / "source_group_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

# 檢查已建立的群組是否被拆散
group_overlap = (
    manifest_df
    .groupby("Group_ID")["New_Split"]
    .nunique()
)

mixed_groups = int(
    (group_overlap > 1).sum()
)


# ============================================================
# 12. 資料集及類別分布統計
# ============================================================

original_distribution = np.zeros(
    (3, NC + 1),
    dtype=int
)

for record in records:

    split_id = SPLITS.index(
        record["Original_Split"]
    )

    original_distribution[split_id, 0] += 1

    original_distribution[split_id, 1:] += (
        record["Counts"]
    )

summary = pd.DataFrame({
    "Split": SPLITS,
    "Original_Images": original_distribution[:, 0],
    "Rebuilt_Images": final_features[:, 0],
    "Target_Ratio": TARGET_RATIOS,
    "Actual_Ratio": final_features[:, 0] / N,
    "Independent_Groups": [
        int(np.sum(best_assignment == s))
        for s in range(3)
    ]
})

distribution = pd.DataFrame(
    final_features[:, 1:].T,
    index=names,
    columns=SPLITS
)

distribution["Total"] = distribution.sum(axis=1)

distribution["Source_Groups"] = class_group_counts

distribution.index.name = "Class"

summary.to_csv(
    OUTPUT_DIR / "split_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

distribution.to_csv(
    OUTPUT_DIR / "class_distribution_v2.csv",
    encoding="utf-8-sig"
)


# ============================================================
# 13. 圖表設定
# ============================================================

from matplotlib import font_manager

font_path = Path("C:/Windows/Fonts/kaiu.ttf")

if font_path.exists():

    font_manager.fontManager.addfont(
        str(font_path)
    )

    font_name = font_manager.FontProperties(
        fname=str(font_path)
    ).get_name()

    plt.rcParams["font.family"] = font_name

plt.rcParams["font.size"] = 12
plt.rcParams["axes.unicode_minus"] = False

split_colors = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c"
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


# ============================================================
# 14. V1 與 V2 資料集劃分比較
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5.5)
)

x = np.arange(3)

width = 0.35

old_bars = axes[0].bar(
    x - width / 2,
    original_distribution[:, 0],
    width,
    label="V1",
    color="#1f77b4",
    edgecolor="black"
)

new_bars = axes[0].bar(
    x + width / 2,
    final_features[:, 0],
    width,
    label="V2",
    color="#ff7f0e",
    edgecolor="black"
)

axes[0].bar_label(
    old_bars,
    padding=3
)

axes[0].bar_label(
    new_bars,
    padding=3
)

axes[0].set_xticks(
    x,
    SPLITS
)

axes[0].set_ylabel("影像數量（張）")

axes[0].set_title(
    "(a) 重新劃分前後影像數量"
)

axes[0].set_ylim(
    0,
    max(
        original_distribution[:, 0].max(),
        final_features[:, 0].max()
    ) * 1.18
)

axes[0].legend()

axes[0].grid(
    axis="y",
    alpha=0.2
)

axes[1].pie(
    final_features[:, 0],
    labels=SPLITS,
    colors=split_colors,
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={
        "width": 0.42,
        "edgecolor": "white"
    }
)

axes[1].text(
    0,
    0.08,
    f"{N:,}",
    ha="center",
    fontsize=25
)

axes[1].text(
    0,
    -0.12,
    "影像總數",
    ha="center"
)

axes[1].set_title(
    "(b) V2 資料集劃分比例"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "01_Dataset_Split_Comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 15. V2 四組類別分布圖
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

plot_data = [
    final_features[0, 1:],
    final_features[1, 1:],
    final_features[2, 1:],
    final_features[:, 1:].sum(axis=0)
]

titles = [
    "(a) 訓練集類別分布",
    "(b) 驗證集類別分布",
    "(c) 測試集類別分布",
    "(d) 全部資料集類別分布"
]

for ax, counts, title in zip(
    axes.flat,
    plot_data,
    titles
):

    colors = [
        class_colors[i % len(class_colors)]
        for i in range(NC)
    ]

    bars = ax.barh(
        names,
        counts,
        color=colors,
        edgecolor="black"
    )

    total = max(int(counts.sum()), 1)

    labels = [
        f"{value:,} ({value / total:.1%})"
        for value in counts
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=5
    )

    ax.invert_yaxis()

    ax.set_xlim(
        0,
        max(counts.max(), 1) * 1.35
    )

    ax.set_xlabel("瑕疵標註數量（個）")

    ax.set_title(title)

    ax.grid(
        axis="x",
        alpha=0.2
    )

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "02_Class_Distribution_V2.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 16. 同源候選群組分析圖
# ============================================================

sizes = np.array([
    len(members)
    for members in group_members
])

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5.5)
)

size_categories = [
    "1",
    "2–5",
    "6–10",
    "11–20",
    ">20"
]

size_counts = [
    np.sum(sizes == 1),
    np.sum((sizes >= 2) & (sizes <= 5)),
    np.sum((sizes >= 6) & (sizes <= 10)),
    np.sum((sizes >= 11) & (sizes <= 20)),
    np.sum(sizes > 20)
]

bars = axes[0].bar(
    size_categories,
    size_counts,
    color="#1f77b4",
    edgecolor="black"
)

axes[0].bar_label(
    bars,
    padding=3
)

axes[0].set_ylim(
    0,
    max(size_counts) * 1.2
)

axes[0].set_xlabel("群組內影像數量")

axes[0].set_ylabel("群組數量")

axes[0].set_title(
    "(a) 同源候選群組規模分布"
)

bars = axes[1].barh(
    names,
    class_group_counts,
    color=[
        class_colors[i % len(class_colors)]
        for i in range(NC)
    ],
    edgecolor="black"
)

axes[1].bar_label(
    bars,
    padding=5
)

axes[1].invert_yaxis()

axes[1].set_xlim(
    0,
    max(class_group_counts.max(), 1) * 1.2
)

axes[1].set_xlabel("候選來源群組數量")

axes[1].set_title(
    "(b) 各瑕疵類別來源群組數"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "03_Source_Group_Analysis.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# ============================================================
# 17. 最終結果
# ============================================================

print("\n" + "=" * 60)
print("V2 資料集重新建置結果")
print("=" * 60)

print("原始影像總數：", N)
print("重新建置影像總數：", final_features[:, 0].sum())
print("來源候選群組數：", G)
print("最大群組影像數：", sizes.max())
print("Polygon 轉換數量：", total_polygons)
print("已分組影像跨集合群組數：", mixed_groups)
print("待確認影像配對數：", len(review_records))
print("仍跨集合的待確認配對數：", len(cross_split_reviews))

print("\n資料集分布：")
print(summary.to_string(index=False))

print("\n各類別標註與來源群組數：")
print(distribution.to_string())

print("\n類別完整性檢查：")

for class_id, name in enumerate(names):

    missing_splits = [
        SPLITS[s]
        for s in range(3)
        if final_features[s, class_id + 1] == 0
    ]

    if missing_splits:

        print(
            f"WARNING: {name} 缺少於 "
            f"{', '.join(missing_splits)}"
        )

    else:
        print(f"{name}: OK")

print("\n資料集儲存位置：", NEW_DATA_DIR)
print("統計結果儲存位置：", OUTPUT_DIR)

print("\n資料集 V2 初步重新建置完成！")

print(
    "注意：候選群組不等於已確認的獨立來源，"
    "請完成 07e 獨立性檢查後再進行訓練。"
)
