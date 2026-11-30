from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
import hashlib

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

DATA_DIR = BASE_DIR / "dataset_v2"

REBUILD_DIR = (
    BASE_DIR / "results" / "Dataset_Rebuild"
)

V1_CHECK_DIR = (
    BASE_DIR / "results" / "Dataset_Overlap_Check"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "Dataset_Verification_V2"
)

PREVIEW_DIR = OUTPUT_DIR / "Review_Preview"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid", "test"]

PAIRS = [
    ("train", "valid"),
    ("train", "test"),
    ("valid", "test")
]

PHASH_THRESHOLD = 8
REVIEW_THRESHOLD = 12

SSIM_HIGH = 0.90
SSIM_REVIEW = 0.75

THUMB_SIZE = 128

ORB_SIZE = 640
ORB_FEATURES = 1500

MAX_PREVIEWS = 15

IMAGE_EXTENSIONS = [
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
]

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})


# ============================================================
# 2. 讀取資料集與來源紀錄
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

manifest = pd.read_csv(
    REBUILD_DIR / "dataset_manifest.csv",
    dtype={
        "Group_ID": str,
        "Source": str,
        "New_File": str
    },
    keep_default_na=False
)

manifest_lookup = {}

for _, row in manifest.iterrows():

    key = (
        row["New_Split"],
        row["New_File"]
    )

    if key in manifest_lookup:

        raise ValueError(
            f"Manifest存在重複紀錄：{key}"
        )

    manifest_lookup[key] = row.to_dict()

print("=" * 60)
print("PCB Dataset V2 Verification")
print("=" * 60)


# ============================================================
# 3. 共用影像函數
# ============================================================

def read_image(path):

    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            f"無法讀取影像：{path}"
        )

    return image


def get_transforms(image):

    rotations = [
        np.rot90(image, k)
        for k in range(4)
    ]

    transforms = rotations + [
        np.fliplr(img)
        for img in rotations
    ]

    return [
        np.ascontiguousarray(img)
        for img in transforms
    ]


TRANSFORM_NAMES = [
    "Original",
    "Rotate90",
    "Rotate180",
    "Rotate270",
    "Flip",
    "Rotate90_Flip",
    "Rotate180_Flip",
    "Rotate270_Flip"
]


def calculate_phash(image):

    small = cv2.resize(
        image,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    dct = cv2.dct(
        np.float32(small)
    )

    low = dct[:8, :8].flatten()

    median = np.median(low[1:])

    bits = low > median
    bits[0] = False

    value = 0

    for bit in bits:

        value = (
            (value << 1) | int(bit)
        )

    return np.uint64(value)


BIT_COUNT_TABLE = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8
)


def bit_count_array(values):

    if hasattr(np, "bitwise_count"):

        return np.bitwise_count(values)

    values = np.ascontiguousarray(values)

    bytes_array = values.view(
        np.uint8
    ).reshape(
        values.shape + (8,)
    )

    return BIT_COUNT_TABLE[
        bytes_array
    ].sum(axis=-1)


# ============================================================
# 4. 驗證 Bounding Box 標註
# ============================================================

def check_label(label_path):

    counts = np.zeros(NC, dtype=int)
    issues = []

    if not label_path.exists():

        return counts, [
            "Missing label file"
        ]

    seen = set()

    lines = label_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line_number, line in enumerate(
        lines, 1
    ):

        if not line.strip():
            continue

        try:

            parts = line.split()

            if len(parts) != 5:

                raise ValueError(
                    "Not YOLO Bounding Box format"
                )

            class_id = int(parts[0])

            coords = np.array(
                [float(x) for x in parts[1:]]
            )

            if not 0 <= class_id < NC:

                raise ValueError(
                    "Invalid class ID"
                )

            if not np.all(np.isfinite(coords)):

                raise ValueError(
                    "Non-finite coordinates"
                )

            if np.any(coords < 0) or np.any(coords > 1):

                raise ValueError(
                    "Coordinates outside [0, 1]"
                )

            xc, yc, w, h = coords

            if w <= 0 or h <= 0:

                raise ValueError(
                    "Invalid box size"
                )

            tolerance = 1e-6

            if (
                xc - w / 2 < -tolerance or
                yc - h / 2 < -tolerance or
                xc + w / 2 > 1 + tolerance or
                yc + h / 2 > 1 + tolerance
            ):

                raise ValueError(
                    "Box exceeds image boundary"
                )

            key = (
                class_id,
                *coords.tolist()
            )

            if key in seen:

                raise ValueError(
                    "Duplicate annotation"
                )

            seen.add(key)

            counts[class_id] += 1

        except (ValueError, IndexError) as e:

            issues.append(
                f"Line {line_number}: {e}"
            )

    return counts, issues


# ============================================================
# 5. 建立 V2 影像索引
# ============================================================

def build_index():

    dataset = {}
    integrity_records = []
    annotation_issues = []

    observed_keys = set()

    for split in SPLITS:

        print(f"\n檢查資料集：{split}")

        image_dir = (
            DATA_DIR / split / "images"
        )

        label_dir = (
            DATA_DIR / split / "labels"
        )

        images = sorted([
            p for p in image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        records = []
        total_counts = np.zeros(NC, dtype=int)

        image_stems = {
            p.stem for p in images
        }

        orphan_labels = [
            p.name for p in label_dir.glob("*.txt")
            if p.stem not in image_stems
        ]

        for filename in orphan_labels:

            annotation_issues.append({
                "Split": split,
                "File": filename,
                "Issue": "Orphan label file"
            })

        for index, path in enumerate(
            images, 1
        ):

            key = (split, path.name)

            observed_keys.add(key)

            if key not in manifest_lookup:

                raise ValueError(
                    f"缺少來源紀錄：{key}"
                )

            meta = manifest_lookup[key]

            image = read_image(path)

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

            # 與07b相同的32x32多方向pHash
            hash_thumb = cv2.resize(
                gray,
                (32, 32),
                interpolation=cv2.INTER_AREA
            )

            hashes = np.array([
                calculate_phash(img)
                for img in get_transforms(hash_thumb)
            ], dtype=np.uint64)

            # SSIM使用較高解析度
            thumb = cv2.resize(
                gray,
                (THUMB_SIZE, THUMB_SIZE),
                interpolation=cv2.INTER_AREA
            )

            file_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            pixel_hasher = hashlib.sha256()

            pixel_hasher.update(
                str(image.shape).encode()
            )

            pixel_hasher.update(
                image.tobytes()
            )

            label_path = (
                label_dir / f"{path.stem}.txt"
            )

            counts, issues = check_label(
                label_path
            )

            total_counts += counts

            for issue in issues:

                annotation_issues.append({
                    "Split": split,
                    "File": label_path.name,
                    "Issue": issue
                })

            if int(counts.sum()) != int(meta["Instances"]):

                annotation_issues.append({
                    "Split": split,
                    "File": label_path.name,
                    "Issue": "Manifest annotation count mismatch"
                })

            records.append({
                "Split": split,
                "Path": path,
                "File": path.name,
                "Source": meta["Source"],
                "Group_ID": meta["Group_ID"],
                "Original_File": meta["Original_File"],
                "Original_Path": meta["Original_Path"],
                "File_Hash": file_hash,
                "Pixel_Hash": pixel_hasher.hexdigest(),
                "Hashes": hashes,
                "Thumb": thumb
            })

            if (
                index % 500 == 0
                or index == len(images)
            ):

                print(
                    f"{index}/{len(images)}"
                )

        integrity_records.append({
            "Split": split,
            "Images": len(images),
            "Instances": int(total_counts.sum()),
            "Classes_Present": int(
                np.sum(total_counts > 0)
            )
        })

        dataset[split] = records

    missing_keys = (
        set(manifest_lookup) - observed_keys
    )

    for split, filename in sorted(missing_keys):

        annotation_issues.append({
            "Split": split,
            "File": filename,
            "Issue": "Manifest image missing"
        })

    integrity = pd.DataFrame(
        integrity_records
    )

    issues = pd.DataFrame(
        annotation_issues,
        columns=[
            "Split", "File", "Issue"
        ]
    )

    integrity.to_csv(
        OUTPUT_DIR / "integrity_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    issues.to_csv(
        OUTPUT_DIR / "annotation_issues.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return dataset, integrity, issues


# ============================================================
# 6. 群組與來源完整性檢查
# ============================================================

def check_group_integrity():

    results = []

    for column in ["Group_ID", "Source"]:

        split_counts = (
            manifest.groupby(column)["New_Split"]
            .nunique()
        )

        overlap = split_counts[
            split_counts > 1
        ]

        if len(overlap):

            for key, count in overlap.items():

                results.append({
                    "Type": column,
                    "Key": key,
                    "Split_Count": count
                })

        print(
            f"{column} 跨集合數量：",
            len(overlap)
        )

    df = pd.DataFrame(
        results,
        columns=[
            "Type", "Key", "Split_Count"
        ]
    )

    df.to_csv(
        OUTPUT_DIR / "group_integrity_issues.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return df


# ============================================================
# 7. ORB 特徵點比對
# ============================================================

orb = cv2.ORB_create(
    nfeatures=ORB_FEATURES
)

matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING
)


@lru_cache(maxsize=256)
def get_orb_features(path, direction):

    image = read_image(
        Path(path)
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = get_transforms(gray)[direction]

    h, w = gray.shape

    scale = min(
        1.0,
        ORB_SIZE / max(h, w)
    )

    if scale < 1.0:

        gray = cv2.resize(
            gray,
            (
                max(1, round(w * scale)),
                max(1, round(h * scale))
            ),
            interpolation=cv2.INTER_AREA
        )

    keypoints, descriptors = (
        orb.detectAndCompute(gray, None)
    )

    return keypoints, descriptors


def compare_orb(path_a, path_b, direction):

    kp_a, des_a = get_orb_features(
        str(path_a), 0
    )

    kp_b, des_b = get_orb_features(
        str(path_b), direction
    )

    if (
        des_a is None or
        des_b is None or
        len(des_a) < 2 or
        len(des_b) < 2
    ):

        return 0, 0, 0.0

    raw_matches = matcher.knnMatch(
        des_a,
        des_b,
        k=2
    )

    good = []

    for pair in raw_matches:

        if len(pair) == 2:

            m, n = pair

            if m.distance < 0.75 * n.distance:

                good.append(m)

    if len(good) < 8:

        return len(good), 0, 0.0

    points_a = np.float32([
        kp_a[m.queryIdx].pt
        for m in good
    ]).reshape(-1, 1, 2)

    points_b = np.float32([
        kp_b[m.trainIdx].pt
        for m in good
    ]).reshape(-1, 1, 2)

    try:

        matrix, mask = cv2.findHomography(
            points_a,
            points_b,
            cv2.RANSAC,
            5.0
        )

    except cv2.error:

        return len(good), 0, 0.0

    if matrix is None or mask is None:

        return len(good), 0, 0.0

    inliers = int(mask.sum())

    ratio = inliers / len(good)

    return len(good), inliers, ratio


# ============================================================
# 8. pHash、SSIM與ORB跨集合比對
# ============================================================

def compare_splits(
    dataset,
    reference_split,
    query_split
):

    references = dataset[reference_split]
    queries = dataset[query_split]

    ref_hashes = np.array([
        item["Hashes"][0]
        for item in references
    ], dtype=np.uint64)

    source_lookup = defaultdict(list)
    pixel_lookup = defaultdict(list)
    file_lookup = defaultdict(list)

    for j, ref in enumerate(references):

        source_lookup[ref["Source"]].append(j)

        pixel_lookup[ref["Pixel_Hash"]].append(j)

        file_lookup[ref["File_Hash"]].append(j)

    output = []

    print(
        f"\n重新比對："
        f"{reference_split} vs {query_split}"
    )

    for i, query in enumerate(queries, 1):

        xor_values = np.bitwise_xor(
            query["Hashes"][:, None],
            ref_hashes[None, :]
        )

        distances = bit_count_array(
            xor_values
        )

        minimum = distances.min(axis=0)

        candidates = set(
            np.flatnonzero(
                minimum <= REVIEW_THRESHOLD
            ).tolist()
        )

        candidates.update(
            source_lookup.get(
                query["Source"], []
            )
        )

        candidates.update(
            pixel_lookup.get(
                query["Pixel_Hash"], []
            )
        )

        candidates.update(
            file_lookup.get(
                query["File_Hash"], []
            )
        )

        transforms = get_transforms(
            query["Thumb"]
        )

        for j in sorted(candidates):

            ref = references[j]

            distance = int(
                minimum[j]
            )

            same_source = (
                ref["Source"] == query["Source"]
            )

            same_group = (
                ref["Group_ID"] ==
                query["Group_ID"]
            )

            same_file = (
                ref["File_Hash"] ==
                query["File_Hash"]
            )

            same_pixels = (
                ref["Pixel_Hash"] ==
                query["Pixel_Hash"]
            )

            # 找出八種方向中最佳SSIM
            ssim_scores = [
                structural_similarity(
                    ref["Thumb"],
                    transformed,
                    data_range=255
                )
                for transformed in transforms
            ]

            best_direction = int(
                np.argmax(ssim_scores)
            )

            best_ssim = float(
                ssim_scores[best_direction]
            )

            good_matches = 0
            inliers = 0
            inlier_ratio = 0.0

            # ORB只用於較可疑的候選，
            # 避免所有配對都執行特徵點匹配
            if (
                distance <= PHASH_THRESHOLD
                or best_ssim >= SSIM_REVIEW
                or same_source
            ):

                (
                    good_matches,
                    inliers,
                    inlier_ratio
                ) = compare_orb(
                    ref["Path"],
                    query["Path"],
                    best_direction
                )

            strong_orb = (
                inliers >= 30
                and inlier_ratio >= 0.70
            )

            # 風險分級，不直接判定為同源
            if (
                same_file
                or same_pixels
                or same_group
            ):

                risk = "Critical"

            elif (
                same_source
                or (
                    distance <= PHASH_THRESHOLD
                    and best_ssim >= SSIM_HIGH
                )
            ):

                risk = "High"

            elif (
                distance <= 4
                or strong_orb
                or best_ssim >= SSIM_REVIEW
            ):

                risk = "Medium"

            else:

                risk = "Low"

            output.append({
                "Reference_Split": reference_split,
                "Reference_File": ref["File"],
                "Reference_Original": ref["Original_File"],
                "Reference_Group": ref["Group_ID"],
                "Reference_Path": str(ref["Path"]),

                "Query_Split": query_split,
                "Query_File": query["File"],
                "Query_Original": query["Original_File"],
                "Query_Group": query["Group_ID"],
                "Query_Path": str(query["Path"]),

                "Same_Source": same_source,
                "Same_Group": same_group,
                "Identical_File": same_file,
                "Identical_Pixels": same_pixels,

                "pHash_Distance": distance,
                "SSIM": best_ssim,
                "Best_Direction": best_direction,

                "ORB_Good_Matches": good_matches,
                "ORB_Inliers": inliers,
                "ORB_Inlier_Ratio": inlier_ratio,

                "Risk": risk
            })

        if (
            i % 50 == 0
            or i == len(queries)
        ):

            print(
                f"{i}/{len(queries)}"
            )

    return output


# ============================================================
# 9. 整理 V2 相似度統計
# ============================================================

PAIR_COLUMNS = [
    "Reference_Split",
    "Reference_File",
    "Reference_Original",
    "Reference_Group",
    "Reference_Path",
    "Query_Split",
    "Query_File",
    "Query_Original",
    "Query_Group",
    "Query_Path",
    "Same_Source",
    "Same_Group",
    "Identical_File",
    "Identical_Pixels",
    "pHash_Distance",
    "SSIM",
    "Best_Direction",
    "ORB_Good_Matches",
    "ORB_Inliers",
    "ORB_Inlier_Ratio",
    "Risk"
]


def summarize_results(df, dataset):

    records = []

    for reference, query in PAIRS:

        subset = df[
            (
                df["Reference_Split"] ==
                reference
            ) &
            (
                df["Query_Split"] ==
                query
            )
        ]

        total = len(dataset[query])

        # 與07b使用相同候選篩選條件
        flagged_mask = (
            subset["Same_Source"] |
            subset["Identical_Pixels"] |
            (
                subset["pHash_Distance"]
                <= PHASH_THRESHOLD
            )
        )

        flagged = subset[
            flagged_mask
        ]["Query_File"].nunique()

        row = {
            "Comparison": (
                f"{reference}_vs_{query}"
            ),

            "Query_Images": total,

            "Same_Source_Images": subset[
                subset["Same_Source"]
            ]["Query_File"].nunique(),

            "Identical_Pixel_Images": subset[
                subset["Identical_Pixels"]
            ]["Query_File"].nunique(),

            "pHash_LE4_Images": subset[
                subset["pHash_Distance"] <= 4
            ]["Query_File"].nunique(),

            "pHash_LE8_Images": subset[
                subset["pHash_Distance"] <= 8
            ]["Query_File"].nunique(),

            "pHash_LE12_Images": subset[
                subset["pHash_Distance"] <= 12
            ]["Query_File"].nunique(),

            "Flagged_Images": flagged,

            "Flagged_Ratio": (
                flagged / total
                if total > 0 else 0
            )
        }

        for risk in [
            "Critical", "High", "Medium", "Low"
        ]:

            risk_subset = subset[
                subset["Risk"] == risk
            ]

            row[f"{risk}_Pairs"] = len(
                risk_subset
            )

            row[f"{risk}_Images"] = (
                risk_subset["Query_File"]
                .nunique()
            )

        records.append(row)

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUTPUT_DIR / "overlap_summary_v2.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return summary


# ============================================================
# 10. 每張影像的最高風險
# ============================================================

RISK_ORDER = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Critical": 4
}


def create_image_risk_summary(
    df,
    dataset
):

    risks = {}

    for _, row in df.iterrows():

        for key in [
            (
                row["Reference_Split"],
                row["Reference_File"]
            ),
            (
                row["Query_Split"],
                row["Query_File"]
            )
        ]:

            previous = risks.get(key, 0)

            risks[key] = max(
                previous,
                RISK_ORDER[row["Risk"]]
            )

    reverse_order = {
        value: key
        for key, value in RISK_ORDER.items()
    }

    records = []

    for split in SPLITS:

        for item in dataset[split]:

            score = risks.get(
                (split, item["File"]),
                0
            )

            records.append({
                "Split": split,
                "File": item["File"],
                "Original_File": item["Original_File"],
                "Group_ID": item["Group_ID"],
                "Risk": reverse_order.get(
                    score, "No_Candidate"
                )
            })

    result = pd.DataFrame(
        records
    )

    result.to_csv(
        OUTPUT_DIR / "image_risk_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


# ============================================================
# 11. 輸出待人工確認配對
# ============================================================

def create_review_list(df):

    review = df[
        df["Risk"].isin([
            "Critical", "High", "Medium"
        ])
    ].copy()

    review["Risk_Score"] = (
        review["Risk"].map(RISK_ORDER)
    )

    review = review.sort_values(
        [
            "Risk_Score",
            "SSIM",
            "ORB_Inliers",
            "pHash_Distance"
        ],
        ascending=[
            False, False, False, True
        ]
    ).reset_index(drop=True)

    review.insert(
        0,
        "Review_ID",
        [
            f"R{i + 1:05d}"
            for i in range(len(review))
        ]
    )

    # 人工審查欄位
    review["Manual_Decision"] = "Pending"
    review["Notes"] = ""

    review.to_csv(
        OUTPUT_DIR / "manual_review_list.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return review


# ============================================================
# 12. 高風險影像比較圖
# ============================================================

def create_preview_images(review):

    # 優先保留不同群組配對，
    # 避免大量相同案例重複輸出
    selected = review.copy()

    selected["Group_Pair"] = selected.apply(
        lambda row: "|".join(sorted([
            str(row["Reference_Group"]),
            str(row["Query_Group"])
        ])),
        axis=1
    )

    selected = selected.drop_duplicates(
        "Group_Pair"
    ).head(MAX_PREVIEWS)

    for _, row in selected.iterrows():

        image_a = read_image(
            Path(row["Reference_Path"])
        )

        image_b = read_image(
            Path(row["Query_Path"])
        )

        direction = int(
            row["Best_Direction"]
        )

        aligned_b = get_transforms(
            image_b
        )[direction]

        fig, axes = plt.subplots(
            1, 3,
            figsize=(15, 5.5)
        )

        for ax in axes:
            ax.axis("off")

        axes[0].imshow(
            cv2.cvtColor(
                image_a,
                cv2.COLOR_BGR2RGB
            )
        )

        axes[0].set_title(
            f"(a) {row['Reference_Split'].upper()}"
        )

        axes[1].imshow(
            cv2.cvtColor(
                image_b,
                cv2.COLOR_BGR2RGB
            )
        )

        axes[1].set_title(
            f"(b) {row['Query_Split'].upper()}"
        )

        axes[2].imshow(
            cv2.cvtColor(
                aligned_b,
                cv2.COLOR_BGR2RGB
            )
        )

        axes[2].set_title(
            "(c) Transformed Query\n"
            f"{TRANSFORM_NAMES[direction]}"
        )

        fig.suptitle(
            f"{row['Review_ID']} | "
            f"Risk: {row['Risk']}\n"
            f"pHash = {row['pHash_Distance']} | "
            f"SSIM = {row['SSIM']:.3f} | "
            f"ORB Inliers = {row['ORB_Inliers']} | "
            f"Inlier Ratio = "
            f"{row['ORB_Inlier_Ratio']:.2%}",
            fontsize=14
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.86]
        )

        filename = (
            f"{row['Review_ID']}_"
            f"{row['Risk']}.png"
        )

        fig.savefig(
            PREVIEW_DIR / filename,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

        plt.close(fig)

        print(
            "比較圖完成：",
            filename
        )


# ============================================================
# 13. V1與V2比較圖表
# ============================================================

def plot_version_comparison(summary):

    old_path = (
        V1_CHECK_DIR / "overlap_summary.csv"
    )

    if not old_path.exists():

        print("找不到V1重疊統計，略過版本比較")

        return

    old = pd.read_csv(old_path)

    comparison = old.merge(
        summary,
        on="Comparison",
        suffixes=("_V1", "_V2")
    )

    comparison[
        "Ratio_Reduction_pp"
    ] = (
        comparison["Flagged_Ratio_V1"] -
        comparison["Flagged_Ratio_V2"]
    ) * 100

    comparison.to_csv(
        OUTPUT_DIR / "V1_V2_overlap_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    x = np.arange(len(comparison))

    width = 0.34

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5.5)
    )

    columns = [
        ("Same_Source_Images", "Same Source Name"),
        ("Flagged_Images", "Flagged Images")
    ]

    for ax, (column, title) in zip(
        axes, columns
    ):

        old_values = (
            comparison[f"{column}_V1"] /
            comparison["Query_Images_V1"]
        ) * 100

        new_values = (
            comparison[f"{column}_V2"] /
            comparison["Query_Images_V2"]
        ) * 100

        b1 = ax.bar(
            x - width / 2,
            old_values,
            width,
            color="#1f77b4",
            label="V1"
        )

        b2 = ax.bar(
            x + width / 2,
            new_values,
            width,
            color="#ff7f0e",
            label="V2"
        )

        ax.bar_label(
            b1,
            fmt="%.1f%%",
            padding=3
        )

        ax.bar_label(
            b2,
            fmt="%.1f%%",
            padding=3
        )

        ax.set_xticks(
            x,
            [
                label.replace("_vs_", " vs ")
                for label in comparison["Comparison"]
            ],
            rotation=15
        )

        ax.set_ylim(0, 110)
        ax.set_ylabel("Query Images (%)")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR /
        "Fig01_V1_V2_Overlap_Comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nV1與V2疑似重疊比例比較：")

    print(
        comparison[[
            "Comparison",
            "Flagged_Ratio_V1",
            "Flagged_Ratio_V2",
            "Ratio_Reduction_pp"
        ]].round(4).to_string(index=False)
    )


# ============================================================
# 14. 影像風險分布圖
# ============================================================

def plot_risk_distribution(image_risks):

    risk_names = [
        "Critical",
        "High",
        "Medium",
        "Low",
        "No_Candidate"
    ]

    colors = [
        "#8B0000",
        "#d62728",
        "#ff7f0e",
        "#9CA3AF",
        "#2ca02c"
    ]

    table = pd.crosstab(
        image_risks["Split"],
        image_risks["Risk"]
    ).reindex(
        index=SPLITS,
        columns=risk_names,
        fill_value=0
    )

    table.to_csv(
        OUTPUT_DIR / "risk_distribution.csv",
        encoding="utf-8-sig"
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for ax, split in zip(
        axes, SPLITS
    ):

        values = table.loc[
            split
        ].values

        total = values.sum()

        wedges, _ = ax.pie(
            values,
            colors=colors,
            startangle=90,
            wedgeprops={
                "width": 0.42,
                "edgecolor": "white"
            }
        )

        ax.text(
            0, 0.08,
            f"{total}",
            ha="center",
            fontsize=22
        )

        ax.text(
            0, -0.15,
            "Images",
            ha="center"
        )

        ax.set_title(split.upper())

        labels = [
            f"{name}: {value}"
            for name, value
            in zip(risk_names, values)
        ]

        ax.legend(
            wedges,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.25),
            fontsize=10
        )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR /
        "Fig02_V2_Risk_Distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return table


# ============================================================
# 15. 主程式
# ============================================================

if __name__ == "__main__":

    # STEP 1：檔案及標註完整性
    dataset, integrity, issues = build_index()

    print("\n資料集完整性統計：")

    print(
        integrity.to_string(index=False)
    )

    print(
        "標註與檔案問題：",
        len(issues)
    )

    # STEP 2：群組來源檢查
    group_issues = check_group_integrity()

    # STEP 3：重新搜尋跨集合相似影像
    all_pairs = []

    for reference, query in PAIRS:

        records = compare_splits(
            dataset,
            reference,
            query
        )

        all_pairs.extend(records)

    df = pd.DataFrame(
        all_pairs,
        columns=PAIR_COLUMNS
    )

    # 確保無候選配對時仍能正常統計
    boolean_columns = [
        "Same_Source",
        "Same_Group",
        "Identical_File",
        "Identical_Pixels"
    ]

    for column in boolean_columns:

        df[column] = df[column].astype(bool)

    for column in [
        "pHash_Distance",
        "SSIM",
        "ORB_Inliers"
    ]:

        df[column] = pd.to_numeric(
            df[column]
        )

    df.to_csv(
        OUTPUT_DIR / "similarity_pairs_v2.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # STEP 4：跨集合重疊統計
    summary = summarize_results(
        df,
        dataset
    )

    # STEP 5：每張影像風險統計
    image_risks = create_image_risk_summary(
        df,
        dataset
    )

    # STEP 6：人工確認清單
    review = create_review_list(df)

    # STEP 7：代表性高風險比較圖
    create_preview_images(review)

    # STEP 8：版本比較與風險圖表
    plot_version_comparison(summary)

    risk_table = plot_risk_distribution(
        image_risks
    )

    # ========================================================
    # 16. 最終驗證結果
    # ========================================================

    print("\n" + "=" * 60)
    print("V2 資料集驗證結果")
    print("=" * 60)

    print(
        "V2影像總數：",
        integrity["Images"].sum()
    )

    print(
        "V2瑕疵標註總數：",
        integrity["Instances"].sum()
    )

    print(
        "標註與檔案問題數：",
        len(issues)
    )

    print(
        "群組與來源完整性問題數：",
        len(group_issues)
    )

    print(
        "跨集合完全相同檔案配對：",
        int(df["Identical_File"].sum())
    )

    print(
        "跨集合完全相同像素配對：",
        int(df["Identical_Pixels"].sum())
    )

    print(
        "相似候選配對數：",
        len(df)
    )

    print(
        "待人工確認配對數：",
        len(review)
    )

    print("\nV2跨集合重疊統計：")

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\n各資料集影像風險分布：")

    print(risk_table.to_string())

    print("\n七種類別完整性：")

    for _, row in integrity.iterrows():

        status = (
            "OK"
            if row["Classes_Present"] == NC
            else "WARNING"
        )

        print(
            row["Split"],
            f"{row['Classes_Present']}/{NC}",
            status
        )

    basic_ok = (
        len(issues) == 0
        and len(group_issues) == 0
        and integrity["Images"].sum() == len(manifest)
        and integrity["Instances"].sum() == manifest["Instances"].sum()
        and (integrity["Classes_Present"] == NC).all()
    )

    critical_or_high = len(
        df[df["Risk"].isin([
            "Critical", "High"
        ])]
    )

    print("\n基本完整性檢查：")

    if basic_ok:

        print("PASS")

    else:

        print("FAIL：請先處理資料問題")

    print(
        "Critical與High風險配對數：",
        critical_or_high
    )

    if not basic_ok or critical_or_high > 0:

        print(
            "建議：先暫停正式模型訓練，"
            "處理完整性及高風險配對。"
        )

    elif len(review) > 0:

        print(
            "建議：完成剩餘候選影像人工確認，"
            "再決定是否開始訓練。"
        )

    else:

        print(
            "目前規則未發現高風險配對，"
            "但不代表完全排除資料洩漏。"
        )

    print("\n結果儲存位置：")
    print(OUTPUT_DIR)

    print("\nV2資料集驗證完成！")
    print("=" * 60)
