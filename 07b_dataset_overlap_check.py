
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
import hashlib

# ==========================================
# 0. 專案設定
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"

ERROR_DIR = (
    BASE_DIR / "results" / "Error_Analysis"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "Dataset_Overlap_Check"
)

PREVIEW_DIR = OUTPUT_DIR / "Overlap_Preview"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid", "test"]

IMAGE_EXTENSIONS = [
    ".jpg", ".jpeg", ".png"
]

# pHash 漢明距離門檻
HIGH_SIMILARITY = 4
SIMILARITY_THRESHOLD = 8
REVIEW_THRESHOLD = 12

# 各種比對類型最多輸出幾張比較圖
MAX_PREVIEWS = 10

# 讀取資料集類別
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

CLASS_NAMES = names

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})


# ==========================================
# 1. 共用影像處理函數
# ==========================================

def read_image(path):

    image = cv2.imdecode(
        np.fromfile(
            str(path),
            dtype=np.uint8
        ),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            f"無法讀取影像：{path}"
        )

    return image


def get_images(folder):

    return sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ])


# 取得 Roboflow 原始檔名前綴
def get_source_name(path):

    name = path.stem.lower()

    if ".rf." in name:

        name = name.split(".rf.")[0]

    return name


# ==========================================
# 2. Perceptual Hash 計算
# ==========================================

def calculate_phash(image):

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    else:

        gray = image

    # 統一縮放成32×32
    gray = cv2.resize(
        gray,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    gray = np.float32(gray)

    # 離散餘弦轉換 DCT
    dct = cv2.dct(gray)

    # 取出低頻區域
    low_frequency = (
        dct[:8, :8].flatten()
    )

    # 排除直流分量後計算中位數
    median = np.median(
        low_frequency[1:]
    )

    hash_bits = (
        low_frequency > median
    ).astype(np.uint8)

    # 避免直流分量影響
    hash_bits[0] = 0

    return hash_bits


# ==========================================
# 3. 多方向pHash
# ==========================================

def calculate_orientation_hashes(image):

    # 先縮小灰階影像，減少運算量
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(
        gray,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    orientations = [
        ("Original", gray),

        ("Rotate90",
         cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)),

        ("Rotate180",
         cv2.rotate(gray, cv2.ROTATE_180)),

        ("Rotate270",
         cv2.rotate(
             gray,
             cv2.ROTATE_90_COUNTERCLOCKWISE
         )),

        ("FlipHorizontal",
         cv2.flip(gray, 1)),

        ("FlipVertical",
         cv2.flip(gray, 0)),

        ("Transpose",
         cv2.transpose(gray)),

        ("AntiTranspose",
         cv2.flip(cv2.transpose(gray), -1))
    ]

    hashes = []

    for _, transformed in orientations:

        hashes.append(
            calculate_phash(transformed)
        )

    return np.stack(hashes)


# ==========================================
# 4. 建立資料集影像索引
# ==========================================

def build_image_index():

    dataset = {}

    for split in SPLITS:

        print(f"\n開始建立影像索引：{split}")

        image_dir = (
            DATA_DIR / split / "images"
        )

        images = get_images(image_dir)

        records = []

        for index, path in enumerate(
            images, 1
        ):

            image = read_image(path)

            phashes = (
                calculate_orientation_hashes(
                    image
                )
            )

            # 將解碼後像素納入完全相同影像檢查
            pixel_hasher = hashlib.sha256()

            pixel_hasher.update(
                str(image.shape).encode()
            )

            pixel_hasher.update(
                image.tobytes()
            )

            records.append({
                "Split": split,
                "File": path.name,
                "Path": path,
                "Source": get_source_name(path),
                "Pixel_Hash": pixel_hasher.hexdigest(),
                "Hash": phashes
            })

            if (
                index % 500 == 0
                or index == len(images)
            ):

                print(
                    f"{index}/{len(images)}"
                )

        dataset[split] = records

    return dataset


# ==========================================
# 5. 比對跨資料集影像
# ==========================================

def compare_splits(
    dataset,
    reference_split,
    query_split
):

    references = dataset[reference_split]
    queries = dataset[query_split]

    print(
        f"\n開始比對："
        f"{reference_split} vs {query_split}"
    )

    # 參考影像保留8種方向
    ref_hashes = np.stack([
        item["Hash"]
        for item in references
    ])

    ref_sources = defaultdict(list)
    ref_pixels = defaultdict(list)

    for index, item in enumerate(references):

        ref_sources[item["Source"]].append(
            index
        )

        ref_pixels[item["Pixel_Hash"]].append(
            index
        )

    records = []

    for index, query in enumerate(
        queries, 1
    ):

        # 以原始方向比對參考影像8種方向
        query_hash = query["Hash"][0]

        distances = np.count_nonzero(
            ref_hashes != query_hash,
            axis=2
        ).min(axis=1)

        # 找出pHash相似候選
        similar_ids = set(
            np.flatnonzero(
                distances <= REVIEW_THRESHOLD
            ).tolist()
        )

        # 相同原始檔名前綴
        source_ids = set(
            ref_sources.get(
                query["Source"], []
            )
        )

        # 解碼後像素完全相同
        pixel_ids = set(
            ref_pixels.get(
                query["Pixel_Hash"], []
            )
        )

        candidate_ids = (
            similar_ids |
            source_ids |
            pixel_ids
        )

        for ref_id in sorted(candidate_ids):

            ref = references[ref_id]

            distance = int(
                distances[ref_id]
            )

            same_source = (
                ref["Source"] == query["Source"]
            )

            same_pixels = (
                ref["Pixel_Hash"]
                == query["Pixel_Hash"]
            )

            if same_pixels:

                similarity = "Identical Pixels"

            elif distance <= HIGH_SIMILARITY:

                similarity = "Highly Similar"

            elif distance <= SIMILARITY_THRESHOLD:

                similarity = "Similar"

            elif distance <= REVIEW_THRESHOLD:

                similarity = "Review"

            else:

                similarity = "Filename Only"

            records.append({
                "Reference_Split": reference_split,
                "Reference_File": ref["File"],
                "Query_Split": query_split,
                "Query_File": query["File"],
                "Same_Source_Name": same_source,
                "Same_Decoded_Pixels": same_pixels,
                "pHash_Distance": distance,
                "Similarity": similarity
            })

        if (
            index % 50 == 0
            or index == len(queries)
        ):

            print(
                f"{index}/{len(queries)}"
            )

    return records


# ==========================================
# 6. 輸出來源重疊統計
# ==========================================

def summarize_overlap(df, dataset):

    summary_records = []

    pairs = [
        ("train", "valid"),
        ("train", "test"),
        ("valid", "test")
    ]

    for reference, query in pairs:

        subset = df[
            (
                df["Reference_Split"]
                == reference
            ) &
            (
                df["Query_Split"]
                == query
            )
        ]

        total = len(dataset[query])

        source_count = subset[
            subset["Same_Source_Name"]
        ]["Query_File"].nunique()

        identical_count = subset[
            subset["Same_Decoded_Pixels"]
        ]["Query_File"].nunique()

        highly_similar = subset[
            subset["pHash_Distance"]
            <= HIGH_SIMILARITY
        ]["Query_File"].nunique()

        similar = subset[
            subset["pHash_Distance"]
            <= SIMILARITY_THRESHOLD
        ]["Query_File"].nunique()

        review_count = subset[
            subset["pHash_Distance"]
            <= REVIEW_THRESHOLD
        ]["Query_File"].nunique()

        # 保守候選排除條件
        flagged = subset[
            subset["Same_Source_Name"] |
            subset["Same_Decoded_Pixels"] |
            (
                subset["pHash_Distance"]
                <= SIMILARITY_THRESHOLD
            )
        ]["Query_File"].nunique()

        summary_records.append({
            "Comparison": f"{reference}_vs_{query}",
            "Query_Images": total,
            "Same_Source_Images": source_count,
            "Identical_Pixel_Images": identical_count,
            "pHash_LE4_Images": highly_similar,
            "pHash_LE8_Images": similar,
            "pHash_LE12_Images": review_count,
            "Flagged_Images": flagged,
            "Flagged_Ratio": flagged / total
        })

    summary = pd.DataFrame(summary_records)

    summary.to_csv(
        OUTPUT_DIR / "overlap_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n跨資料集來源重疊統計：")

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    return summary


# ==========================================
# 7. 產生候選影像比較圖
# ==========================================

def create_overlap_previews(df, dataset):

    lookup = {
        (item["Split"], item["File"]): item["Path"]
        for split in SPLITS
        for item in dataset[split]
    }

    pairs = [
        ("train", "valid"),
        ("train", "test"),
        ("valid", "test")
    ]

    preview_records = []

    for reference, query in pairs:

        subset = df[
            (
                df["Reference_Split"]
                == reference
            ) &
            (
                df["Query_Split"]
                == query
            )
        ].copy()

        if subset.empty:

            continue

        # 分開呈現不同候選類型
        categories = {
            "Same_Source": subset[
                subset["Same_Source_Name"]
            ],

            "Visual_Only": subset[
                (~subset["Same_Source_Name"]) &
                (
                    subset["pHash_Distance"]
                    <= SIMILARITY_THRESHOLD
                )
            ]
        }

        for category, candidates in categories.items():

            selected = (
                candidates.sort_values([
                    "pHash_Distance"
                ])
                .drop_duplicates("Query_File")
                .head(MAX_PREVIEWS)
            )

            for number, (_, row) in enumerate(
                selected.iterrows(), 1
            ):

                ref_path = lookup[
                    (
                        row["Reference_Split"],
                        row["Reference_File"]
                    )
                ]

                query_path = lookup[
                    (
                        row["Query_Split"],
                        row["Query_File"]
                    )
                ]

                ref_img = read_image(ref_path)
                query_img = read_image(query_path)

                fig, axes = plt.subplots(
                    1, 2,
                    figsize=(11, 5)
                )

                axes[0].imshow(
                    cv2.cvtColor(
                        ref_img,
                        cv2.COLOR_BGR2RGB
                    )
                )

                axes[0].set_title(
                    f"(a) {reference.upper()}"
                )

                axes[1].imshow(
                    cv2.cvtColor(
                        query_img,
                        cv2.COLOR_BGR2RGB
                    )
                )

                axes[1].set_title(
                    f"(b) {query.upper()}"
                )

                for ax in axes:

                    ax.axis("off")

                fig.suptitle(
                    "PCB Dataset Overlap Analysis\n"
                    f"pHash Distance = "
                    f"{row['pHash_Distance']} | "
                    f"Same Source = "
                    f"{row['Same_Source_Name']}",
                    fontsize=14
                )

                fig.tight_layout(
                    rect=[0, 0, 1, 0.90]
                )

                filename = (
                    f"{reference}_vs_{query}_"
                    f"{category}_{number:02d}.png"
                )

                fig.savefig(
                    PREVIEW_DIR / filename,
                    dpi=250,
                    bbox_inches="tight",
                    facecolor="white"
                )

                plt.close(fig)

                preview_records.append({
                    "Figure": filename,
                    **row.to_dict()
                })

                print(
                    "比較圖完成：",
                    filename
                )

    columns = [
        "Figure",
        *df.columns.tolist()
    ]

    pd.DataFrame(
        preview_records,
        columns=columns
    ).to_csv(
        OUTPUT_DIR / "preview_index.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ==========================================
# 8. 篩選候選獨立測試集
# ==========================================

def screen_test_dataset(df, dataset):

    # 驗證集也曾參與模型選擇
    # 因此測試集需同時比對train及valid

    test_pairs = df[
        df["Query_Split"] == "test"
    ].copy()

    suspicious = test_pairs[
        test_pairs["Same_Source_Name"] |
        test_pairs["Same_Decoded_Pixels"] |
        (
            test_pairs["pHash_Distance"]
            <= SIMILARITY_THRESHOLD
        )
    ]

    review_pairs = test_pairs[
        test_pairs["pHash_Distance"]
        <= REVIEW_THRESHOLD
    ]

    flagged_files = set(
        suspicious["Query_File"]
    )

    review_files = set(
        review_pairs["Query_File"]
    )

    records = []

    kept_images = []

    for item in dataset["test"]:

        filename = item["File"]

        if filename in flagged_files:

            status = "Flagged"

        elif filename in review_files:

            status = "Needs_Review"

        else:

            status = "Candidate_Independent"

            kept_images.append(item)

        records.append({
            "Image": filename,
            "Source": item["Source"],
            "Status": status
        })

    screening = pd.DataFrame(records)

    screening.to_csv(
        OUTPUT_DIR / "test_screening_status.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 只建立候選清單，不搬移或刪除影像
    pd.DataFrame(
        {
            "Image": [
                item["File"]
                for item in kept_images
            ]
        }
    ).to_csv(
        OUTPUT_DIR / "candidate_test_images.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n測試集篩選結果：")

    print(
        screening["Status"]
        .value_counts()
        .to_string()
    )

    return screening, kept_images


# ==========================================
# 9. 候選測試集類別分布
# ==========================================

def count_annotations(images):

    counts = Counter()

    for item in images:

        label_path = (
            DATA_DIR / "test" / "labels" /
            f"{Path(item['File']).stem}.txt"
        )

        if not label_path.exists():

            raise FileNotFoundError(
                label_path
            )

        seen = set()

        for line in label_path.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            if not line.strip():

                continue

            parts = line.split()

            class_id = int(parts[0])

            coords = tuple(
                float(x) for x in parts[1:]
            )

            if not 0 <= class_id < len(CLASS_NAMES):

                raise ValueError(
                    f"無效類別：{label_path}"
                )

            if not all(
                np.isfinite(x) and 0 <= x <= 1
                for x in coords
            ):

                raise ValueError(
                    f"無效座標：{label_path}"
                )

            if not (
                len(coords) == 4 or
                (
                    len(coords) >= 6 and
                    len(coords) % 2 == 0
                )
            ):

                raise ValueError(
                    f"無效標註格式：{label_path}"
                )

            key = (
                class_id,
                *coords
            )

            if key in seen:

                continue

            seen.add(key)

            counts[class_id] += 1

    return counts


def analyze_remaining_classes(
    dataset,
    kept_images
):

    original_counts = count_annotations(
        dataset["test"]
    )

    remaining_counts = count_annotations(
        kept_images
    )

    records = []

    for class_id, name in enumerate(
        CLASS_NAMES
    ):

        original = original_counts[class_id]

        remaining = remaining_counts[class_id]

        records.append({
            "Class": name,
            "Original_Instances": original,
            "Candidate_Instances": remaining,
            "Excluded_From_Candidates": (
                original - remaining
            ),
            "Remaining_Ratio": (
                remaining / original
                if original > 0 else np.nan
            )
        })

    distribution = pd.DataFrame(records)

    distribution.to_csv(
        OUTPUT_DIR /
        "candidate_test_class_distribution.csv",

        index=False,
        encoding="utf-8-sig"
    )

    print("\n候選獨立測試集類別分布：")

    print(
        distribution.round(4).to_string(
            index=False
        )
    )

    return distribution


# ==========================================
# 10. 繪製資料重疊研究圖表
# ==========================================

def create_summary_figures(
    summary,
    screening,
    distribution
):

    # --------------------------------------
    # 圖1：跨資料集來源重疊比較
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    x = np.arange(len(summary))

    columns = [
        "Same_Source_Images",
        "pHash_LE4_Images",
        "pHash_LE8_Images",
        "pHash_LE12_Images"
    ]

    labels = [
        "Same Source Name",
        "pHash Distance <= 4",
        "pHash Distance <= 8",
        "pHash Distance <= 12"
    ]

    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728"
    ]

    width = 0.18

    for i, column in enumerate(columns):

        values = summary[column].values

        bars = ax.bar(
            x + (i - 1.5) * width,
            values,
            width=width,
            color=colors[i],
            label=labels[i]
        )

        for bar, value in zip(bars, values):

            ax.text(
                bar.get_x() +
                bar.get_width() / 2,

                value + 3,
                str(value),

                ha="center",
                fontsize=10
            )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Train vs Valid",
        "Train vs Test",
        "Valid vs Test"
    ])

    ax.set_ylabel("Number of Query Images")

    ax.set_title(
        "Cross-split Dataset Overlap Analysis"
    )

    ax.set_ylim(
        0,
        summary[columns].to_numpy().max() * 1.2 + 25
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR /
        "Fig01_Dataset_Overlap_Comparison.png",

        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # --------------------------------------
    # 圖2：測試集篩選結果
    # --------------------------------------

    status_order = [
        "Flagged",
        "Needs_Review",
        "Candidate_Independent"
    ]

    counts = (
        screening["Status"]
        .value_counts()
        .reindex(
            status_order,
            fill_value=0
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.pie(
        counts.values,

        colors=[
            "#d62728",
            "#ff7f0e",
            "#2ca02c"
        ],

        startangle=90,

        wedgeprops={
            "width": 0.45,
            "edgecolor": "white"
        }
    )

    total = counts.sum()

    ax.text(
        0, 0.08,
        str(total),
        ha="center",
        fontsize=24
    )

    ax.text(
        0, -0.15,
        "Test Images",
        ha="center"
    )

    legend_labels = [

        f"{name}: {count} "
        f"({count / total:.1%})"

        for name, count in counts.items()
    ]

    ax.legend(
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12)
    )

    ax.set_title(
        "Test Dataset Screening"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR /
        "Fig02_Test_Dataset_Screening.png",

        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # --------------------------------------
    # 圖3：篩選前後類別分布比較
    # --------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    y = np.arange(
        len(distribution)
    )

    original = distribution[
        "Original_Instances"
    ].values

    candidate = distribution[
        "Candidate_Instances"
    ].values

    bars1 = ax.barh(
        y - 0.18,
        original,
        height=0.35,
        color="#1f77b4",
        label="Original Test Dataset"
    )

    bars2 = ax.barh(
        y + 0.18,
        candidate,
        height=0.35,
        color="#2ca02c",
        label="Candidate Independent Dataset"
    )

    for bars in [bars1, bars2]:

        for bar in bars:

            value = bar.get_width()

            ax.text(
                value + 3,
                bar.get_y() + bar.get_height() / 2,
                f"{int(value)}",
                va="center",
                fontsize=11
            )

    ax.set_yticks(y)

    ax.set_yticklabels(
        distribution["Class"]
    )

    ax.invert_yaxis()

    ax.set_xlabel("Number of Annotations")

    ax.set_title(
        "Class Distribution Before and After Screening"
    )

    ax.set_xlim(
        0, max(original) * 1.3
    )

    ax.legend()

    ax.grid(
        axis="x",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR /
        "Fig03_Remaining_Class_Distribution.png",

        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n資料重疊分析圖表繪製完成！")


# ==========================================
# 11. 主程式
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("PCB Dataset Overlap Check")
    print("=" * 60)

    # 讀取07的完全重複檔案檢查結果
    exact_path = (
        ERROR_DIR /
        "exact_duplicate_candidates.csv"
    )

    if exact_path.exists():

        exact_df = pd.read_csv(exact_path)

        print(
            "07 完全相同檔案組數：",
            exact_df["Match_Key"].nunique()
        )

    # 讀取07的來源重疊檢查結果
    source_path = (
        ERROR_DIR /
        "source_overlap_candidates.csv"
    )

    if source_path.exists():

        source_df = pd.read_csv(source_path)

        print(
            "07 相同來源前綴組數：",
            source_df["Match_Key"].nunique()
        )

    # STEP 1：建立全部影像索引
    dataset = build_image_index()

    # STEP 2：三組跨資料集比對
    all_records = []

    pairs = [
        ("train", "valid"),
        ("train", "test"),
        ("valid", "test")
    ]

    for reference, query in pairs:

        records = compare_splits(
            dataset,
            reference,
            query
        )

        all_records.extend(records)

    columns = [
        "Reference_Split",
        "Reference_File",
        "Query_Split",
        "Query_File",
        "Same_Source_Name",
        "Same_Decoded_Pixels",
        "pHash_Distance",
        "Similarity"
    ]

    df = pd.DataFrame(
        all_records,
        columns=columns
    )

    df.to_csv(
        OUTPUT_DIR /
        "image_overlap_candidates.csv",

        index=False,
        encoding="utf-8-sig"
    )

    # STEP 3：重疊統計
    summary = summarize_overlap(
        df,
        dataset
    )

    # STEP 4：輸出實際比較圖片
    create_overlap_previews(
        df,
        dataset
    )

    # STEP 5：篩選候選獨立測試影像
    screening, kept_images = (
        screen_test_dataset(
            df,
            dataset
        )
    )

    # STEP 6：分析剩餘類別數量
    distribution = analyze_remaining_classes(
        dataset,
        kept_images
    )

    # STEP 7：繪製研究圖表
    create_summary_figures(
        summary,
        screening,
        distribution
    )

    print("\n" + "=" * 60)

    print("資料集來源重疊檢查完成！")

    print(
        "候選獨立測試影像數量：",
        len(kept_images)
    )

    print(
        "原始測試影像數量：",
        len(dataset["test"])
    )

    print(
        "結果儲存位置：",
        OUTPUT_DIR
    )

    print("=" * 60)

    print(
        "注意：以上結果屬於疑似重疊篩選，"
        "仍須人工確認。"
    )
