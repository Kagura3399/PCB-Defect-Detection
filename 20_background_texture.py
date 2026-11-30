"""
20 | Defect-Background Texture Analysis
PCB Defect Detection Research

研究目的：
1. 比較瑕疵與未標註背景區域的紋理特徵
2. 分析影像前處理對特徵可區分程度的影響
3. 探索特徵差異與新增漏檢之間的關聯
4. 以影像群聚統計處理樣本相依性
"""

from pathlib import Path
import json
import time
import hashlib

import cv2
import numpy as np
import pandas as pd

from skimage.feature import graycomatrix, graycoprops

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# 1. 基本設定
# ==================================================

ROOT = Path(__file__).resolve().parent

PREP = ROOT / "experiments_final"

RESEARCH = ROOT / "results" / "research_analysis"

SOURCE = RESEARCH / "02_Detection"

OUT = RESEARCH / "06_Background"

GROUPS = [
    "A_Original",
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined"
]

SHORT = {
    "A_Original": "Original",
    "B_Gaussian": "Gaussian",
    "C_CLAHE": "CLAHE",
    "D_Combined": "Combined"
}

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

CLASSES = [
    "Short_circuit",
    "damged",
    "lack_of_part",
    "miss_welding",
    "redundant",
    "slug",
    "spillover"
]

SIZES = ["Small", "Medium", "Large"]

LEVELS = 32
DISTANCES = [1, 2, 4]
ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]

EXPECTED_IMAGES = 440
EXPECTED_ROI = 1569

SEED = 42
N_BOOT = 5000
N_PERM = 10000

# 背景候選框與瑕疵框的安全間距
SAFETY_RATIO = 0.10

# 每個瑕疵最多選取三個背景區域
MAX_BACKGROUNDS = 3

# 背景候選框搜尋範圍
SEARCH_RINGS = [1, 1.5, 2, 2.5, 3, 4]

# 每個搜尋半徑使用 16 個方向
SEARCH_ANGLES = np.linspace(
    0, 2*np.pi, 16, endpoint=False
)

EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}

COLORS = [
    "#444444",
    "#718BA4",
    "#8DA79A",
    "#B99A89"
]

KEY = ["Image_ID", "ROI_ID", "Class_ID"]

plt.rcParams["font.family"] = [
    "DFKai-SB",
    "Microsoft JhengHei",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

rng = np.random.default_rng(SEED)


# ==================================================
# 2. 共用函式
# ==================================================

def save_csv(df, name):

    df.to_csv(
        OUT / name,
        index=False,
        encoding="utf-8-sig"
    )


def save_fig(fig, name):

    fig.savefig(
        OUT / name,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def read_image(path):

    data = np.fromfile(
        str(path),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise RuntimeError(
            f"無法讀取影像：{path}"
        )

    return image


def image_map(group):

    folder = PREP / group / "images"

    paths = sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTS
    )

    result = {
        p.stem: p for p in paths
    }

    assert len(paths) == EXPECTED_IMAGES
    assert len(result) == EXPECTED_IMAGES

    return result


def get_box(row):

    return tuple(
        int(round(float(row[c])))
        for c in ["X1", "Y1", "X2", "Y2"]
    )


def crop(image, box):

    x1, y1, x2, y2 = box

    return image[y1:y2, x1:x2]


def overlap(a, b):

    return (
        min(a[2], b[2]) > max(a[0], b[0])
        and
        min(a[3], b[3]) > max(a[1], b[1])
    )


def expand_box(box, width, height):

    x1, y1, x2, y2 = box

    mx = max(
        2,
        int(np.ceil((x2-x1)*SAFETY_RATIO))
    )

    my = max(
        2,
        int(np.ceil((y2-y1)*SAFETY_RATIO))
    )

    return (
        max(0, x1-mx),
        max(0, y1-my),
        min(width, x2+mx),
        min(height, y2+my)
    )


def inside_image(box, width, height):

    x1, y1, x2, y2 = box

    return (
        0 <= x1 < x2 <= width
        and
        0 <= y1 < y2 <= height
    )


# ==================================================
# 3. 背景候選框選擇
# ==================================================

def select_backgrounds(
    defect_box,
    forbidden_boxes,
    width,
    height
):

    x1, y1, x2, y2 = defect_box

    bw = x2-x1
    bh = y2-y1

    cx = (x1+x2)/2
    cy = (y1+y2)/2

    candidates = []
    visited = set()

    for ring in SEARCH_RINGS:

        for angle in SEARCH_ANGLES:

            dx = ring*bw*np.cos(angle)
            dy = ring*bh*np.sin(angle)

            bx1 = int(round(
                cx+dx-bw/2
            ))

            by1 = int(round(
                cy+dy-bh/2
            ))

            candidate = (
                bx1,
                by1,
                bx1+bw,
                by1+bh
            )

            if candidate in visited:
                continue

            visited.add(candidate)

            if not inside_image(
                candidate,
                width,
                height
            ):
                continue

            if any(
                overlap(candidate, b)
                for b in forbidden_boxes
            ):
                continue

            distance = np.hypot(
                dx/bw,
                dy/bh
            )

            candidates.append((
                float(distance),
                candidate
            ))

    # 僅依幾何距離排序，不依紋理或辨識結果選擇
    candidates.sort(
        key=lambda item: (
            item[0],
            item[1]
        )
    )

    selected = []

    for distance, box in candidates:

        # 同一瑕疵的背景樣本彼此不重疊
        if any(
            overlap(box, old_box)
            for _, old_box in selected
        ):
            continue

        selected.append((
            distance,
            box
        ))

        if len(selected) >= MAX_BACKGROUNDS:
            break

    return selected


# ==================================================
# 4. GLCM 與邊緣特徵
# ==================================================

def texture_features(image):

    if image.size == 0:
        raise ValueError("Empty ROI")

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    if min(gray.shape) <= max(DISTANCES):
        raise ValueError(
            "ROI too small for GLCM"
        )

    quantized = (
        gray.astype(np.uint16)
        * LEVELS // 256
    ).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=DISTANCES,
        angles=ANGLES,
        levels=LEVELS,
        symmetric=True,
        normed=True
    )

    result = {}

    properties = {
        "Contrast": "contrast",
        "Dissimilarity": "dissimilarity",
        "Homogeneity": "homogeneity",
        "Energy": "energy",
        "Correlation": "correlation"
    }

    for name, prop in properties.items():

        result[name] = float(
            graycoprops(
                glcm, prop
            ).mean()
        )

    # 分別計算每個距離與角度的 entropy，再取平均
    safe = np.where(
        glcm > 0,
        glcm,
        1.0
    )

    entropy = -np.sum(
        glcm*np.log2(safe),
        axis=(0, 1)
    )

    result["Entropy"] = float(
        entropy.mean()
    )

    gx = cv2.Sobel(
        gray,
        cv2.CV_64F,
        1, 0,
        ksize=3
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_64F,
        0, 1,
        ksize=3
    )

    result["Sobel"] = float(
        np.hypot(gx, gy).mean()
    )

    result["Laplacian"] = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    result["Gray_Mean"] = float(
        gray.mean()
    )

    result["Gray_Std"] = float(
        gray.std()
    )

    assert np.isfinite(
        list(result.values())
    ).all()

    return result


# ==================================================
# 5. 載入並驗證原始資料
# ==================================================

def load_data():

    df = pd.read_csv(
        SOURCE / "texture_detection_merged.csv"
    )

    assert len(df) == 6276

    assert not df.duplicated(
        ["Group"] + KEY
    ).any()

    original = df[
        df["Group"] == "A_Original"
    ].copy()

    assert len(original) == EXPECTED_ROI

    original = original.sort_values(
        KEY
    ).reset_index(drop=True)

    for group in GROUPS:

        sub = df[
            df["Group"] == group
        ].sort_values(KEY).reset_index(drop=True)

        assert len(sub) == EXPECTED_ROI

        assert original[KEY].equals(
            sub[KEY]
        )

        assert np.allclose(
            original[
                ["X1", "Y1", "X2", "Y2"]
            ],
            sub[
                ["X1", "Y1", "X2", "Y2"]
            ],
            atol=0,
            rtol=0
        )

    return df, original


# ==================================================
# 6. 建立固定背景座標
# ==================================================

def build_background_plan(original, maps):

    plans = []
    coverage = []

    grouped = original.groupby(
        "Image_ID",
        sort=True
    )

    for index, (image_id, rows) in enumerate(
        grouped, 1
    ):

        image = read_image(
            maps["A_Original"][image_id]
        )

        height, width = image.shape[:2]

        all_boxes = [
            get_box(row)
            for _, row in rows.iterrows()
        ]

        for box in all_boxes:

            assert inside_image(
                box, width, height
            )

        forbidden = [
            expand_box(box, width, height)
            for box in all_boxes
        ]

        for _, row in rows.iterrows():

            box = get_box(row)

            backgrounds = select_backgrounds(
                box,
                forbidden,
                width,
                height
            )

            base = {
                "Image_ID": image_id,
                "ROI_ID": int(row["ROI_ID"]),
                "Class_ID": int(row["Class_ID"]),
                "Class": row["Class"],
                "Size_Group": row["Size_Group"],
                "Relative_Area": row["Relative_Area"],
                "Defect_X1": box[0],
                "Defect_Y1": box[1],
                "Defect_X2": box[2],
                "Defect_Y2": box[3]
            }

            coverage.append({
                **base,
                "Background_Count": len(backgrounds),
                "Eligible": int(
                    len(backgrounds) > 0
                )
            })

            for bg_id, (distance, bg) in enumerate(
                backgrounds
            ):

                assert bg[2]-bg[0] == box[2]-box[0]
                assert bg[3]-bg[1] == box[3]-box[1]

                assert not any(
                    overlap(bg, b)
                    for b in forbidden
                )

                plans.append({
                    **base,
                    "Background_ID": bg_id,
                    "Normalized_Distance": distance,
                    "BG_X1": bg[0],
                    "BG_Y1": bg[1],
                    "BG_X2": bg[2],
                    "BG_Y2": bg[3]
                })

        if index % 100 == 0:

            print(
                f"背景座標搜尋："
                f"{index}/{grouped.ngroups}"
            )

    plan = pd.DataFrame(plans)
    coverage = pd.DataFrame(coverage)

    assert len(coverage) == EXPECTED_ROI

    assert not plan.duplicated(
        KEY + ["Background_ID"]
    ).any()

    return plan, coverage


# ==================================================
# 7. 四組影像紋理分析
# ==================================================

def extract_all_features(plan, maps):

    rows = []

    grouped = plan.groupby(
        "Image_ID",
        sort=True
    )

    for group in GROUPS:

        print(
            f"\n========== {group} =========="
        )

        for index, (image_id, image_plan) in enumerate(
            grouped, 1
        ):

            image = read_image(
                maps[group][image_id]
            )

            original = read_image(
                maps["A_Original"][image_id]
            )

            assert image.shape == original.shape

            height, width = image.shape[:2]

            # 避免同一瑕疵重複計算特徵
            defect_cache = {}

            for _, p in image_plan.iterrows():

                roi_id = int(p["ROI_ID"])

                defect_box = tuple(
                    int(p[f"Defect_{c}"])
                    for c in ["X1", "Y1", "X2", "Y2"]
                )

                bg_box = tuple(
                    int(p[f"BG_{c}"])
                    for c in ["X1", "Y1", "X2", "Y2"]
                )

                assert inside_image(
                    defect_box, width, height
                )

                assert inside_image(
                    bg_box, width, height
                )

                if roi_id not in defect_cache:

                    defect_cache[roi_id] = (
                        texture_features(
                            crop(image, defect_box)
                        )
                    )

                defect = defect_cache[roi_id]

                background = texture_features(
                    crop(image, bg_box)
                )

                record = {
                    "Group": group,
                    **p.to_dict()
                }

                for feature in (
                    FEATURES + ["Gray_Mean", "Gray_Std"]
                ):

                    d = defect[feature]
                    b = background[feature]

                    record[f"Defect_{feature}"] = d
                    record[f"BG_{feature}"] = b

                    record[f"SignedGap_{feature}"] = d-b

                    record[f"AbsGap_{feature}"] = abs(d-b)

                rows.append(record)

            if index % 50 == 0:

                print(
                    f"紋理分析："
                    f"{index}/{grouped.ngroups}"
                )

    result = pd.DataFrame(rows)

    assert len(result) == len(plan)*4

    assert not result.duplicated(
        ["Group"] + KEY + ["Background_ID"]
    ).any()

    return result


# ==================================================
# 8. Original 特徵尺度標準化
# ==================================================

def standardize_distance(raw):

    original = raw[
        raw["Group"] == "A_Original"
    ]

    # 瑕疵特徵每個 ROI 只計算一次
    defects = original.drop_duplicates(KEY)

    # 每個 ROI 的背景特徵先平均
    backgrounds = original.groupby(
        KEY,
        as_index=False
    )[
        [f"BG_{f}" for f in FEATURES]
    ].mean()

    scales = {}
    scale_rows = []

    for feature in FEATURES:

        values = np.concatenate([
            defects[f"Defect_{feature}"].to_numpy(),
            backgrounds[f"BG_{feature}"].to_numpy()
        ])

        scale = float(
            values.std(ddof=1)
        )

        usable = (
            np.isfinite(scale)
            and scale > 1e-12
        )

        scale_rows.append({
            "Feature": feature,
            "Original_SD": scale,
            "Included": usable
        })

        if usable:
            scales[feature] = scale

    assert len(scales) > 0

    distance_matrix = np.column_stack([

        raw[f"SignedGap_{feature}"].to_numpy()
        / scale

        for feature, scale in scales.items()

    ])

    raw = raw.copy()

    # 標準化 Euclidean distance
    raw["Feature_Distance"] = np.sqrt(
        np.sum(distance_matrix**2, axis=1)
    )

    return raw, pd.DataFrame(scale_rows)


# ==================================================
# 9. 彙整至逐瑕疵層級
# ==================================================

def aggregate_roi(raw, detection):

    metric_cols = [
        c for c in raw.columns
        if c.startswith((
            "Defect_",
            "BG_",
            "SignedGap_",
            "AbsGap_"
        ))
        and not c.endswith((
            "_X1", "_Y1", "_X2", "_Y2"
        ))
    ]

    metric_cols += ["Feature_Distance"]

    group_key = ["Group"] + KEY

    roi = raw.groupby(
        group_key,
        as_index=False
    )[metric_cols].mean()

    counts = raw.groupby(
        group_key,
        as_index=False
    ).agg(
        Background_Count=(
            "Background_ID", "size"
        ),
        Mean_BG_Distance=(
            "Normalized_Distance", "mean"
        )
    )

    roi = roi.merge(
        counts,
        on=group_key,
        validate="one_to_one"
    )

    cols = group_key + [
        "Class",
        "Size_Group",
        "Relative_Area",
        "Status",
        "Detected",
        "Confidence",
        "Matched_IoU"
    ]

    roi = roi.merge(
        detection[cols],
        on=group_key,
        validate="one_to_one"
    )

    assert len(roi) == (
        raw[KEY].drop_duplicates().shape[0]*4
    )

    return roi


# ==================================================
# 10. 與第 15 階段特徵交叉檢查
# ==================================================

def check_previous_texture(roi, detection):

    old = detection[
        ["Group"] + KEY + FEATURES
    ]

    check = roi.merge(
        old,
        on=["Group"] + KEY,
        validate="one_to_one"
    )

    rows = []

    for group in GROUPS:

        sub = check[
            check["Group"] == group
        ]

        for feature in FEATURES:

            new = sub[
                f"Defect_{feature}"
            ].to_numpy()

            previous = sub[
                feature
            ].to_numpy()

            difference = new-previous

            rows.append({
                "Group": group,
                "Feature": feature,
                "N": len(sub),
                "Mean_Absolute_Difference":
                    float(np.abs(difference).mean()),
                "Max_Absolute_Difference":
                    float(np.abs(difference).max()),
                "All_Close": bool(
                    np.allclose(
                        new,
                        previous,
                        atol=1e-5,
                        rtol=1e-5
                    )
                )
            })

    return pd.DataFrame(rows)


# ==================================================
# 11. 建立配對資料
# ==================================================

def build_paired(roi):

    original = roi[
        roi["Group"] == "A_Original"
    ].drop(columns="Group")

    metrics = [
        "Feature_Distance"
    ]

    for feature in (
        FEATURES + ["Gray_Mean", "Gray_Std"]
    ):

        metrics.extend([
            f"Defect_{feature}",
            f"BG_{feature}",
            f"SignedGap_{feature}",
            f"AbsGap_{feature}"
        ])

    paired = roi[
        roi["Group"] != "A_Original"
    ].merge(
        original[
            KEY + metrics + [
                "Detected",
                "Confidence",
                "Matched_IoU"
            ]
        ],
        on=KEY,
        suffixes=("", "_Original"),
        validate="many_to_one"
    )

    for metric in metrics:

        paired[f"Delta_{metric}"] = (
            paired[metric]
            - paired[f"{metric}_Original"]
        )

    paired["Transition"] = np.select(
        [
            (paired["Detected_Original"] == 1)
            & (paired["Detected"] == 1),

            (paired["Detected_Original"] == 1)
            & (paired["Detected"] == 0),

            (paired["Detected_Original"] == 0)
            & (paired["Detected"] == 1)
        ],
        [
            "TP_to_TP",
            "TP_to_FN",
            "FN_to_TP"
        ],
        default="FN_to_FN"
    )

    return paired


# ==================================================
# 12. 影像群聚配對統計
# ==================================================

def cluster_paired_test(df, metric):

    sub = df[
        ["Image_ID", metric]
    ].dropna()

    agg = sub.groupby(
        "Image_ID"
    )[metric].agg(
        ["sum", "count"]
    )

    sums = agg["sum"].to_numpy(
        dtype=float
    )

    counts = agg["count"].to_numpy(
        dtype=float
    )

    n_images = len(agg)

    if n_images < 2:

        return {
            "N": len(sub),
            "Images": n_images,
            "Mean_Difference": np.nan,
            "CI_Lower": np.nan,
            "CI_Upper": np.nan,
            "P_Value": np.nan
        }

    observed = sums.sum()/counts.sum()

    bootstrap = []

    for start in range(0, N_BOOT, 250):

        batch = min(
            250, N_BOOT-start
        )

        indices = rng.integers(
            0,
            n_images,
            size=(batch, n_images)
        )

        values = (
            sums[indices].sum(axis=1)
            / counts[indices].sum(axis=1)
        )

        bootstrap.extend(values)

    ci = np.percentile(
        bootstrap,
        [2.5, 97.5]
    )

    extreme = 0

    for start in range(0, N_PERM, 250):

        batch = min(
            250, N_PERM-start
        )

        signs = rng.choice(
            [-1, 1],
            size=(batch, n_images)
        )

        simulated = (
            (signs*sums).sum(axis=1)
            / counts.sum()
        )

        extreme += int(
            (
                np.abs(simulated)
                >= abs(observed)-1e-12
            ).sum()
        )

    p = (extreme+1)/(N_PERM+1)

    return {
        "N": len(sub),
        "Images": n_images,
        "Mean_Difference": observed,
        "CI_Lower": float(ci[0]),
        "CI_Upper": float(ci[1]),
        "P_Value": p
    }


def holm_adjust(values):

    values = np.asarray(
        values, dtype=float
    )

    output = np.full(
        len(values), np.nan
    )

    valid = np.flatnonzero(
        np.isfinite(values)
    )

    if len(valid) == 0:
        return output

    order = valid[
        np.argsort(values[valid])
    ]

    m = len(order)

    adjusted = np.maximum.accumulate(
        [
            (m-i)*values[idx]
            for i, idx in enumerate(order)
        ]
    )

    output[order] = np.minimum(
        adjusted, 1
    )

    return output


def run_statistics(paired):

    rows = []

    metrics = [
        "Delta_Feature_Distance"
    ] + [
        f"Delta_AbsGap_{f}"
        for f in FEATURES
    ]

    for group in GROUPS[1:]:

        sub = paired[
            paired["Group"] == group
        ]

        for metric in metrics:

            result = cluster_paired_test(
                sub, metric
            )

            rows.append({
                "Group": group,
                "Metric": metric,
                **result
            })

    stats = pd.DataFrame(rows)

    # 全部 27 項比較使用同一 Holm 校正族群
    stats["P_Holm"] = holm_adjust(
        stats["P_Value"]
    )

    stats["Significant"] = (
        stats["P_Holm"] < 0.05
    )

    return stats


# ==================================================
# 13. 新增漏檢與穩定辨識比較
# ==================================================

def transition_effect(df, metric):

    stable = df[
        df["Transition"] == "TP_to_TP"
    ]

    lost = df[
        df["Transition"] == "TP_to_FN"
    ]

    a = stable[metric].dropna().to_numpy()
    b = lost[metric].dropna().to_numpy()

    if len(a) < 2 or len(b) < 2:
        return None

    difference = b.mean()-a.mean()

    pooled_sd = np.sqrt(
        (
            (len(a)-1)*a.var(ddof=1)
            + (len(b)-1)*b.var(ddof=1)
        )
        / (len(a)+len(b)-2)
    )

    effect = (
        difference/pooled_sd
        if pooled_sd > 1e-12
        else np.nan
    )

    sub = df[
        df["Transition"].isin([
            "TP_to_TP",
            "TP_to_FN"
        ])
    ].dropna(subset=[metric])

    image_ids = sorted(
        sub["Image_ID"].unique()
    )

    matrices = []

    for transition in [
        "TP_to_TP", "TP_to_FN"
    ]:

        agg = sub[
            sub["Transition"] == transition
        ].groupby("Image_ID")[metric].agg(
            ["sum", "count"]
        )

        agg = agg.reindex(
            image_ids,
            fill_value=0
        )

        matrices.append(
            agg.to_numpy(dtype=float)
        )

    stable_matrix, lost_matrix = matrices

    bootstrap = []

    n_images = len(image_ids)

    for start in range(0, N_BOOT, 250):

        batch = min(
            250, N_BOOT-start
        )

        indices = rng.integers(
            0,
            n_images,
            size=(batch, n_images)
        )

        s = stable_matrix[
            indices
        ].sum(axis=1)

        l = lost_matrix[
            indices
        ].sum(axis=1)

        valid = (
            (s[:, 1] > 0)
            & (l[:, 1] > 0)
        )

        values = (
            l[valid, 0]/l[valid, 1]
            - s[valid, 0]/s[valid, 1]
        )

        bootstrap.extend(values)

    if len(bootstrap) >= 100:

        ci = np.percentile(
            bootstrap,
            [2.5, 97.5]
        )

    else:
        ci = [np.nan, np.nan]

    return {
        "Stable_N": len(a),
        "Lost_N": len(b),
        "Stable_Mean": a.mean(),
        "Lost_Mean": b.mean(),
        "Lost_Minus_Stable": difference,
        "Cohen_d": effect,
        "CI_Lower": ci[0],
        "CI_Upper": ci[1],
        "Valid_Bootstrap": len(bootstrap)
    }


def analyze_transitions(paired):

    rows = []

    metrics = [
        "Delta_Feature_Distance"
    ] + [
        f"Delta_AbsGap_{f}"
        for f in FEATURES
    ]

    for group in GROUPS[1:]:

        sub = paired[
            paired["Group"] == group
        ]

        for metric in metrics:

            result = transition_effect(
                sub, metric
            )

            if result is not None:

                rows.append({
                    "Group": group,
                    "Metric": metric,
                    **result
                })

    return pd.DataFrame(rows)


# ==================================================
# 14. 樣本涵蓋率與選樣偏差檢查
# ==================================================

def coverage_summary(coverage, original):

    merged = coverage.merge(
        original[
            KEY + ["Detected", "Confidence"]
        ],
        on=KEY,
        validate="one_to_one"
    )

    rows = []

    for variable in [
        "Class",
        "Size_Group",
        "Detected"
    ]:

        for value, sub in merged.groupby(variable):

            rows.append({
                "Variable": variable,
                "Category": str(value),
                "Total_ROI": len(sub),
                "Eligible_ROI":
                    int(sub["Eligible"].sum()),
                "Coverage_Rate":
                    sub["Eligible"].mean(),
                "Mean_BG_Count":
                    sub["Background_Count"].mean()
            })

    bias = merged.groupby(
        "Eligible",
        as_index=False
    ).agg(
        N=("ROI_ID", "size"),
        Images=("Image_ID", "nunique"),
        Original_Recall=("Detected", "mean"),
        Mean_Relative_Area=("Relative_Area", "mean"),
        Median_Relative_Area=("Relative_Area", "median")
    )

    return pd.DataFrame(rows), bias


# ==================================================
# 15. 影像層級背景變化與 FP 關聯
# ==================================================

def analyze_image_fp(paired):

    # 這是鄰近背景的代理指標，
    # 不是直接分析 FP 框內的特徵。
    image_data = pd.read_csv(
        SOURCE / "image_detection.csv"
    )

    original = image_data[
        image_data["Group"] == "A_Original"
    ][["Image_ID", "FP"]]

    processed = image_data[
        image_data["Group"] != "A_Original"
    ].merge(
        original,
        on="Image_ID",
        suffixes=("", "_Original"),
        validate="many_to_one"
    )

    processed["Delta_FP"] = (
        processed["FP"]
        - processed["FP_Original"]
    )

    bg_metrics = [
        "Delta_BG_Contrast",
        "Delta_BG_Entropy",
        "Delta_BG_Sobel",
        "Delta_BG_Laplacian"
    ]

    bg = paired.groupby(
        ["Group", "Image_ID"],
        as_index=False
    )[bg_metrics].mean()

    merged = processed.merge(
        bg,
        on=["Group", "Image_ID"],
        validate="one_to_one"
    )

    rows = []

    for group in GROUPS[1:]:

        sub = merged[
            merged["Group"] == group
        ]

        for metric in bg_metrics:

            rho = sub[
                [metric, "Delta_FP"]
            ].corr(
                method="spearman"
            ).iloc[0, 1]

            rows.append({
                "Group": group,
                "Metric": metric,
                "Images": len(sub),
                "Spearman_Rho": rho
            })

    return merged, pd.DataFrame(rows)


# ==================================================
# 16. 摘要表格
# ==================================================

def build_summary(roi):

    metrics = [
        "Feature_Distance"
    ]

    for feature in FEATURES:

        metrics.extend([
            f"Defect_{feature}",
            f"BG_{feature}",
            f"AbsGap_{feature}"
        ])

    rows = []

    for group in GROUPS:

        sub = roi[
            roi["Group"] == group
        ]

        for metric in metrics:

            rows.append({
                "Group": group,
                "Metric": metric,
                "N": len(sub),
                "Mean": sub[metric].mean(),
                "Median": sub[metric].median(),
                "SD": sub[metric].std()
            })

    return pd.DataFrame(rows)


# ==================================================
# 17. 圖表：瑕疵與背景特徵
# ==================================================

def plot_defect_background(roi):

    fig, axes = plt.subplots(
        2, 4,
        figsize=(16, 9)
    )

    x = np.arange(4)

    for ax, feature in zip(
        axes.ravel(), FEATURES
    ):

        defect = []
        background = []

        for group in GROUPS:

            sub = roi[
                roi["Group"] == group
            ]

            defect.append(
                sub[f"Defect_{feature}"].mean()
            )

            background.append(
                sub[f"BG_{feature}"].mean()
            )

        ax.bar(
            x-0.18,
            defect,
            width=0.36,
            color="#566E85",
            label="Defect"
        )

        ax.bar(
            x+0.18,
            background,
            width=0.36,
            color="#BBBBBB",
            label="Background"
        )

        ax.set_title(feature)

        ax.set_xticks(
            x,
            [SHORT[g] for g in GROUPS],
            rotation=25
        )

        ax.grid(
            axis="y",
            alpha=0.2
        )

    handles, labels = (
        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False
    )

    fig.suptitle(
        "瑕疵與未標註背景之紋理特徵比較",
        fontsize=18
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.94]
    )

    save_fig(
        fig,
        "Fig01_Defect_Background_Texture.png"
    )


# ==================================================
# 18. 圖表：特徵差異
# ==================================================

def plot_feature_gap(roi):

    fig, axes = plt.subplots(
        2, 4,
        figsize=(16, 9)
    )

    for ax, feature in zip(
        axes.ravel(), FEATURES
    ):

        values = [

            roi.loc[
                roi["Group"] == g,
                f"AbsGap_{feature}"
            ].mean()

            for g in GROUPS

        ]

        ax.bar(
            range(4),
            values,
            color=COLORS
        )

        ax.set_title(feature)

        ax.set_xticks(
            range(4),
            [SHORT[g] for g in GROUPS],
            rotation=25
        )

        ax.grid(
            axis="y",
            alpha=0.2
        )

    fig.suptitle(
        "瑕疵與背景之平均絕對特徵差異",
        fontsize=18
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    save_fig(
        fig,
        "Fig02_Absolute_Feature_Gap.png"
    )


# ==================================================
# 19. 圖表：綜合特徵距離
# ==================================================

def plot_distance(roi):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    values = [

        roi.loc[
            roi["Group"] == group,
            "Feature_Distance"
        ].to_numpy()

        for group in GROUPS

    ]

    boxes = ax.boxplot(
        values,
        patch_artist=True,
        showfliers=False,
        widths=0.55
    )

    for patch, color in zip(
        boxes["boxes"], COLORS
    ):

        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    ax.set_xticks(
        range(1, 5),
        [SHORT[g] for g in GROUPS]
    )

    ax.set_ylabel(
        "Standardized Feature Distance"
    )

    ax.set_title(
        "瑕疵與背景之標準化特徵距離"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    save_fig(
        fig,
        "Fig03_Feature_Distance.png"
    )


# ==================================================
# 20. 圖表：配對差異信賴區間
# ==================================================

def plot_distance_ci(stats):

    sub = stats[
        stats["Metric"] == "Delta_Feature_Distance"
    ].reset_index(drop=True)

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for i, row in sub.iterrows():

        mean = row["Mean_Difference"]

        lo = row["CI_Lower"]
        hi = row["CI_Upper"]

        ax.hlines(
            i, lo, hi,
            color=COLORS[i+1],
            linewidth=2
        )

        ax.scatter(
            mean, i,
            color=COLORS[i+1],
            s=65,
            zorder=3
        )

        ax.text(
            1.02, i,
            f"Holm p={row['P_Holm']:.4f}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=10
        )

    ax.axvline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_yticks(
        range(len(sub)),
        [SHORT[g] for g in sub["Group"]]
    )

    ax.set_xlabel(
        "Paired Feature Distance Difference"
    )

    ax.set_title(
        "綜合特徵距離變化與 95% 信賴區間"
    )

    ax.invert_yaxis()

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.subplots_adjust(
        left=0.17,
        right=0.73
    )

    save_fig(
        fig,
        "Fig04_Distance_Confidence_Interval.png"
    )


# ==================================================
# 21. 圖表：新增漏檢效果量
# ==================================================

def plot_effect_heatmap(effects):

    metrics = [
        "Delta_Feature_Distance"
    ] + [
        f"Delta_AbsGap_{f}"
        for f in FEATURES
    ]

    pivot = effects.pivot(
        index="Metric",
        columns="Group",
        values="Cohen_d"
    ).reindex(
        index=metrics,
        columns=GROUPS[1:]
    )

    data = pivot.to_numpy()

    finite = np.abs(
        data[np.isfinite(data)]
    )

    vmax = max(
        0.5,
        float(finite.max())
        if len(finite) else 0.5
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    im = ax.imshow(
        data,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        aspect="auto"
    )

    ax.set_xticks(
        range(3),
        [SHORT[g] for g in GROUPS[1:]]
    )

    ax.set_yticks(
        range(len(metrics)),
        [
            "Feature Distance"
        ] + FEATURES
    )

    for i in range(data.shape[0]):

        for j in range(data.shape[1]):

            value = data[i, j]

            if np.isfinite(value):

                ax.text(
                    j, i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if abs(value) > 0.65*vmax
                        else "black"
                    )
                )

    fig.colorbar(
        im,
        ax=ax,
        label="Cohen's d (Lost - Stable)"
    )

    ax.set_title(
        "新增漏檢與穩定辨識之特徵差異效果量"
    )

    fig.tight_layout()

    save_fig(
        fig,
        "Fig05_Transition_Effect_Size.png"
    )


# ==================================================
# 22. 圖表：背景取樣涵蓋率
# ==================================================

def plot_coverage(coverage_table):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.5)
    )

    for ax, variable, order in zip(
        axes,
        ["Class", "Size_Group"],
        [CLASSES, SIZES]
    ):

        sub = coverage_table[
            coverage_table["Variable"] == variable
        ].set_index(
            "Category"
        ).reindex(order)

        values = (
            sub["Coverage_Rate"]*100
        )

        ax.barh(
            range(len(order)),
            values,
            color="#8298AD"
        )

        ax.set_yticks(
            range(len(order)),
            order
        )

        ax.set_xlim(0, 115)

        ax.set_xlabel(
            "Coverage Rate (%)"
        )

        ax.invert_yaxis()

        for i, value in enumerate(values):

            if np.isfinite(value):

                n = int(
                    sub["Eligible_ROI"].iloc[i]
                )

                total = int(
                    sub["Total_ROI"].iloc[i]
                )

                ax.text(
                    value+1,
                    i,
                    f"{n}/{total}",
                    va="center",
                    fontsize=9
                )

        ax.grid(
            axis="x",
            alpha=0.2
        )

    fig.suptitle(
        "不同瑕疵類別與尺寸之背景取樣涵蓋率"
    )

    fig.tight_layout()

    save_fig(
        fig,
        "Fig06_Background_Coverage.png"
    )


# ==================================================
# 23. 圖表：實際背景取樣位置
# ==================================================

def plot_sampling_examples(plan, maps):

    # 固定亂數種子選取案例，
    # 不依辨識成功或失敗挑選。
    candidates = plan.drop_duplicates(KEY)

    selected = candidates.sample(
        n=min(6, len(candidates)),
        random_state=SEED
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(14, 10)
    )

    for ax, (_, row) in zip(
        axes.ravel(),
        selected.iterrows()
    ):

        image_id = row["Image_ID"]
        roi_id = row["ROI_ID"]

        image = read_image(
            maps["A_Original"][image_id]
        ).copy()

        defect_box = tuple(
            int(row[f"Defect_{c}"])
            for c in ["X1", "Y1", "X2", "Y2"]
        )

        x1, y1, x2, y2 = defect_box

        cv2.rectangle(
            image,
            (x1, y1),
            (x2-1, y2-1),
            (0, 0, 255),
            3
        )

        sub = plan[
            (plan["Image_ID"] == image_id)
            & (plan["ROI_ID"] == roi_id)
        ]

        for _, bg in sub.iterrows():

            bx1 = int(bg["BG_X1"])
            by1 = int(bg["BG_Y1"])
            bx2 = int(bg["BG_X2"])
            by2 = int(bg["BG_Y2"])

            cv2.rectangle(
                image,
                (bx1, by1),
                (bx2-1, by2-1),
                (255, 200, 0),
                3
            )

        ax.imshow(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )
        )

        ax.set_title(
            f"{image_id}\n"
            f"{row['Class']} | ROI {roi_id}",
            fontsize=10
        )

        ax.axis("off")

    fig.suptitle(
        "背景取樣案例：紅框為瑕疵，藍框為背景"
    )

    fig.tight_layout()

    save_fig(
        fig,
        "Fig07_Background_Sampling_Examples.png"
    )


# ==================================================
# 24. 主程式
# ==================================================

def main():

    start = time.perf_counter()

    if OUT.exists():

        raise FileExistsError(
            f"輸出資料夾已存在：{OUT}\n"
            "請先備份或重新命名。"
        )

    print(
        "\n========== 資料檢查 =========="
    )

    detection, original = load_data()

    maps = {
        group: image_map(group)
        for group in GROUPS
    }

    for group in GROUPS:

        assert set(maps[group]) == set(
            maps["A_Original"]
        )

    assert set(
        original["Image_ID"]
    ).issubset(
        maps["A_Original"]
    )

    print("四組影像一致性驗證通過")
    print(f"原始瑕疵數量：{len(original)}")

    print(
        "\n========== 建立背景座標 =========="
    )

    plan, coverage = build_background_plan(
        original, maps
    )

    eligible = int(
        coverage["Eligible"].sum()
    )

    print(f"符合背景取樣條件：{eligible}")
    print(f"無合適背景：{EXPECTED_ROI-eligible}")
    print(f"背景 ROI 數量：{len(plan)}")
    print(f"涵蓋率：{eligible/EXPECTED_ROI:.2%}")

    if eligible == 0:

        raise RuntimeError(
            "無可用背景樣本，停止實驗。"
        )

    print(
        "\n========== 紋理特徵擷取 =========="
    )

    raw = extract_all_features(
        plan, maps
    )

    raw, scales = standardize_distance(
        raw
    )

    roi = aggregate_roi(
        raw, detection
    )

    assert len(roi) == eligible*4

    print(
        "\n========== 既有特徵交叉檢查 =========="
    )

    texture_check = check_previous_texture(
        roi, detection
    )

    print(
        texture_check.groupby(
            "Feature"
        ).agg(
            All_Close=("All_Close", "all"),
            Max_Difference=(
                "Max_Absolute_Difference", "max"
            )
        ).to_string()
    )

    if not texture_check["All_Close"].all():

        print(
            "\n注意：部分特徵與第 15 階段不同。"
            "\n本實驗使用同一函式重新計算"
            "瑕疵與背景特徵，"
            "\n不直接混用兩階段的特徵數值。"
        )

    paired = build_paired(roi)

    assert len(paired) == eligible*3

    print(
        "\n========== 影像群聚統計 =========="
    )

    stats = run_statistics(
        paired
    )

    effects = analyze_transitions(
        paired
    )

    coverage_table, bias = coverage_summary(
        coverage, original
    )

    image_fp, fp_corr = analyze_image_fp(
        paired
    )

    summary = build_summary(roi)

    transition_summary = paired.groupby(
        ["Group", "Transition"],
        as_index=False
    ).agg(
        N=("ROI_ID", "size"),
        Images=("Image_ID", "nunique"),
        Mean_Delta_Distance=(
            "Delta_Feature_Distance", "mean"
        ),
        Median_Delta_Distance=(
            "Delta_Feature_Distance", "median"
        )
    )

    print(
        "\n========== 輸出研究成果 =========="
    )

    OUT.mkdir(parents=True)

    save_csv(
        plan,
        "background_sampling_plan.csv"
    )

    save_csv(
        coverage,
        "background_coverage.csv"
    )

    save_csv(
        coverage_table,
        "coverage_summary.csv"
    )

    save_csv(
        bias,
        "sampling_bias_summary.csv"
    )

    save_csv(
        raw,
        "background_patch_features.csv"
    )

    save_csv(
        roi,
        "background_roi_features.csv"
    )

    save_csv(
        scales,
        "feature_standardization.csv"
    )

    save_csv(
        paired,
        "paired_background_features.csv"
    )

    save_csv(
        summary,
        "background_feature_summary.csv"
    )

    save_csv(
        stats,
        "background_paired_statistics.csv"
    )

    save_csv(
        effects,
        "background_transition_effects.csv"
    )

    save_csv(
        transition_summary,
        "background_transition_summary.csv"
    )

    save_csv(
        texture_check,
        "previous_texture_check.csv"
    )

    save_csv(
        image_fp,
        "background_image_fp.csv"
    )

    save_csv(
        fp_corr,
        "background_fp_correlations.csv"
    )

    plot_defect_background(roi)
    plot_feature_gap(roi)
    plot_distance(roi)
    plot_distance_ci(stats)
    plot_effect_heatmap(effects)
    plot_coverage(coverage_table)
    plot_sampling_examples(plan, maps)

    metadata = {
        "groups": GROUPS,
        "images_per_group": EXPECTED_IMAGES,
        "total_defect_roi": EXPECTED_ROI,
        "eligible_roi": eligible,
        "excluded_roi": EXPECTED_ROI-eligible,
        "coverage_rate": eligible/EXPECTED_ROI,
        "background_patches": len(plan),
        "patch_observations": len(raw),
        "roi_observations": len(roi),
        "paired_observations": len(paired),
        "levels": LEVELS,
        "distances": DISTANCES,
        "angles_degrees": [0, 45, 90, 135],
        "safety_ratio": SAFETY_RATIO,
        "max_backgrounds": MAX_BACKGROUNDS,
        "search_rings": SEARCH_RINGS,
        "search_directions": 16,
        "seed": SEED,
        "bootstrap_iterations": N_BOOT,
        "permutation_iterations": N_PERM,
        "holm_family_size": len(stats),
        "background_definition":
            "Unannotated nearby image regions",
        "selection_rule":
            "Geometry only, fixed across groups",
        "feature_distance":
            "Euclidean distance standardized using "
            "Original pooled defect/background SD",
        "previous_texture_all_close": bool(
            texture_check["All_Close"].all()
        ),
        "source_csv_sha256": hashlib.sha256(
            (
                SOURCE
                / "texture_detection_merged.csv"
            ).read_bytes()
        ).hexdigest(),
        "limitations": [
            "Unannotated background is not "
            "confirmed defect-free.",
            "Background patches may contain "
            "different PCB component structures.",
            "Geometric selection does not guarantee "
            "semantic equivalence.",
            "Eligible ROI may differ systematically "
            "from excluded ROI.",
            "Background patches may be reused "
            "across different defects.",
            "Image-cluster bootstrap assumes "
            "independent image clusters.",
            "Sign-flip permutation assumes "
            "exchangeability under the null.",
            "Transition effect confidence intervals "
            "are exploratory and unadjusted.",
            "Feature distance does not account for "
            "feature covariance.",
            "Image-level FP correlations are "
            "descriptive and not FP-region analysis.",
            "Traditional texture distance is not "
            "YOLO internal feature separability.",
            "Residual cross-split similarity "
            "not fully excluded."
        ]
    }

    (OUT / "run_metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        "\n========== 背景涵蓋率 =========="
    )

    print(
        coverage_table.round(5).to_string(
            index=False
        )
    )

    print(
        "\n========== 選樣偏差檢查 =========="
    )

    print(
        bias.round(5).to_string(
            index=False
        )
    )

    print(
        "\n========== 綜合特徵距離 =========="
    )

    print(
        summary[
            summary["Metric"] == "Feature_Distance"
        ].round(5).to_string(index=False)
    )

    print(
        "\n========== 配對統計結果 =========="
    )

    print(
        stats.round(5).to_string(
            index=False
        )
    )

    print(
        "\n========== 新增漏檢效果量 =========="
    )

    print(
        effects.round(5).to_string(
            index=False
        )
    )

    print(
        "\n========== 背景特徵與 FP 關聯 =========="
    )

    print(
        fp_corr.round(5).to_string(
            index=False
        )
    )

    print(
        "\n========== 辨識轉換摘要 =========="
    )

    print(
        transition_summary.round(5).to_string(
            index=False
        )
    )

    print(
        "\n========== 實驗完成 =========="
    )

    print(f"符合條件瑕疵：{eligible}")
    print(f"背景樣本：{len(plan)}")
    print(f"Patch 觀測：{len(raw)}")
    print(f"ROI 觀測：{len(roi)}")
    print(f"配對觀測：{len(paired)}")

    print(
        f"總運算時間："
        f"{(time.perf_counter()-start)/60:.2f} 分鐘"
    )

    print(f"輸出位置：{OUT}")


if __name__ == "__main__":

    main()
