"""
20b | Background Validation and Robustness Analysis

執行方式：
python 20b_background_validation.py --stage prepare
python 20b_background_validation.py --stage analyze

V1：原始實驗20
V2：統一實驗15特徵計算方式
V3：人工確認之PCB板內背景
"""

from pathlib import Path
import argparse
import ast
import importlib
import hashlib
import json
import time

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from skimage.feature import graycomatrix, graycoprops


# ==================================================
# 1. 基本設定
# ==================================================

ROOT = Path(__file__).resolve().parent

RESEARCH = ROOT / "results" / "research_analysis"

SOURCE15 = ROOT / "15_texture_analysis.py"

SOURCE20 = ROOT / "20_background_texture.py"

OLD = RESEARCH / "06_Background"

OUT = RESEARCH / "06b_Background_Validation"

PREPARE = OUT / "01_Prepare"

FINAL = OUT / "02_Analysis"

REVIEW = PREPARE / "background_review.csv"

GROUPS = [
    "A_Original",
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined"
]

SHORT = [
    "Original",
    "Gaussian",
    "CLAHE",
    "Combined"
]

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

KEY = [
    "Image_ID",
    "ROI_ID",
    "Class_ID"
]

PATCH_KEY = KEY + ["Background_ID"]

SEED = 42

# 每張審查圖包含12個背景樣本
PATCHES_PER_PAGE = 12

plt.rcParams["font.family"] = [
    "DFKai-SB",
    "Microsoft JhengHei",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False

plt.rcParams["font.size"] = 11


# ==================================================
# 2. 共用工具
# ==================================================

def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_csv(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def save_fig(fig, path):

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def load_module20():

    module = importlib.import_module(
        "20_background_texture"
    )

    assert module.GROUPS == GROUPS
    assert module.FEATURES == FEATURES

    return module


# ==================================================
# 3. 安全擷取實驗15函式
# ==================================================

def load_texture15():

    source = SOURCE15.read_text(
        encoding="utf-8-sig"
    )

    tree = ast.parse(source)

    required = {
        "read_image",
        "calculate_features"
    }

    selected = [

        node for node in tree.body

        if isinstance(node, ast.FunctionDef)
        and node.name in required

    ]

    assert {
        node.name for node in selected
    } == required

    # 只執行指定函式定義
    # 不執行實驗15的主程式
    extracted = ast.Module(
        body=selected,
        type_ignores=[]
    )

    namespace = {
        "cv2": cv2,
        "np": np,
        "graycomatrix": graycomatrix,
        "graycoprops": graycoprops,
        "FEATURES": FEATURES,
        "LEVELS": 32,
        "DISTANCES": [1, 2, 4],
        "ANGLES": [
            0,
            np.pi/4,
            np.pi/2,
            3*np.pi/4
        ]
    }

    exec(
        compile(
            extracted,
            str(SOURCE15),
            "exec"
        ),
        namespace
    )

    return (
        namespace["read_image"],
        namespace["calculate_features"]
    )


# ==================================================
# 4. 影像讀取與裁切
# ==================================================

def read_color(path):

    image = cv2.imdecode(
        np.fromfile(
            str(path),
            dtype=np.uint8
        ),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise RuntimeError(
            f"影像讀取失敗：{path}"
        )

    return image


def get_box(row, prefix):

    return tuple(

        int(row[f"{prefix}_{c}"])

        for c in [
            "X1", "Y1", "X2", "Y2"
        ]

    )


def crop(image, box):

    x1, y1, x2, y2 = box

    return image[y1:y2, x1:x2]


def verify_box(box, image):

    x1, y1, x2, y2 = box

    h, w = image.shape[:2]

    assert 0 <= x1 < x2 <= w
    assert 0 <= y1 < y2 <= h


# ==================================================
# 5. 既有資料一致性驗證
# ==================================================

def load_inputs(module20):

    detection, original = (
        module20.load_data()
    )

    plan = read_csv(
        OLD / "background_sampling_plan.csv"
    )

    old_raw = read_csv(
        OLD / "background_patch_features.csv"
    )

    maps = {

        group: module20.image_map(group)

        for group in GROUPS

    }

    assert len(detection) == 6276

    assert not plan.duplicated(
        PATCH_KEY
    ).any()

    assert not old_raw.duplicated(
        ["Group"] + PATCH_KEY
    ).any()

    assert len(old_raw) == len(plan)*4

    original_index = original.set_index(KEY)

    for _, row in plan.iterrows():

        key = tuple(
            row[c] for c in KEY
        )

        gt = original_index.loc[key]

        expected = tuple(

            int(gt[c])

            for c in [
                "X1", "Y1", "X2", "Y2"
            ]

        )

        assert get_box(
            row, "Defect"
        ) == expected

        d = get_box(row, "Defect")
        b = get_box(row, "BG")

        assert d[2]-d[0] == b[2]-b[0]
        assert d[3]-d[1] == b[3]-b[1]

    for group in GROUPS:

        sub = old_raw[
            old_raw["Group"] == group
        ]

        check = plan.merge(
            sub,
            on=PATCH_KEY,
            suffixes=("_Plan", "_Old"),
            validate="one_to_one"
        )

        assert len(check) == len(plan)

        for prefix in ["Defect", "BG"]:

            for c in [
                "X1", "Y1", "X2", "Y2"
            ]:

                name = f"{prefix}_{c}"

                assert np.array_equal(
                    check[f"{name}_Plan"],
                    check[f"{name}_Old"]
                )

    return (
        detection,
        original,
        plan,
        old_raw,
        maps
    )


# ==================================================
# 6. 灰階解碼差異驗證
# ==================================================

def compare_decoding(
    maps,
    plan,
    read_gray
):

    rows = []

    image_ids = sorted(
        plan["Image_ID"].unique()
    )

    for group in GROUPS:

        for image_id in image_ids:

            path = maps[group][image_id]

            direct = read_gray(path)

            converted = cv2.cvtColor(
                read_color(path),
                cv2.COLOR_BGR2GRAY
            )

            assert direct.shape == converted.shape

            difference = (
                direct.astype(np.int16)
                - converted.astype(np.int16)
            )

            q1 = (
                direct.astype(np.uint16)
                * 32 // 256
            )

            q2 = (
                converted.astype(np.uint16)
                * 32 // 256
            )

            rows.append({
                "Group": group,
                "Image_ID": image_id,
                "Pixels": direct.size,
                "Different_Pixels":
                    int(np.count_nonzero(difference)),
                "Different_Pixel_Rate":
                    float(np.mean(difference != 0)),
                "Mean_Absolute_Difference":
                    float(np.abs(difference).mean()),
                "Max_Absolute_Difference":
                    int(np.abs(difference).max()),
                "Quantized_Different_Rate":
                    float(np.mean(q1 != q2))
            })

    return pd.DataFrame(rows)


# ==================================================
# 7. 使用實驗15重新計算V2
# ==================================================

def calculate_v2(
    plan,
    maps,
    read_gray,
    calculate_features
):

    rows = []

    grouped = plan.groupby(
        "Image_ID",
        sort=True
    )

    for group in GROUPS:

        print(f"\n重新計算：{group}")

        for index, (image_id, sub) in enumerate(
            grouped, 1
        ):

            gray = read_gray(
                maps[group][image_id]
            )

            cache = {}

            for _, row in sub.iterrows():

                roi_id = int(row["ROI_ID"])

                defect_box = get_box(
                    row, "Defect"
                )

                bg_box = get_box(
                    row, "BG"
                )

                verify_box(
                    defect_box, gray
                )

                verify_box(
                    bg_box, gray
                )

                if roi_id not in cache:

                    d = crop(
                        gray, defect_box
                    )

                    f = calculate_features(d)

                    f["Gray_Mean"] = float(
                        d.mean()
                    )

                    f["Gray_Std"] = float(
                        d.std()
                    )

                    cache[roi_id] = f

                defect = cache[roi_id]

                b = crop(gray, bg_box)

                background = calculate_features(b)

                background["Gray_Mean"] = float(
                    b.mean()
                )

                background["Gray_Std"] = float(
                    b.std()
                )

                record = {
                    "Group": group,
                    **row.to_dict()
                }

                for feature in FEATURES + [
                    "Gray_Mean",
                    "Gray_Std"
                ]:

                    dv = defect[feature]
                    bv = background[feature]

                    record[f"Defect_{feature}"] = dv
                    record[f"BG_{feature}"] = bv

                    record[f"SignedGap_{feature}"] = (
                        dv-bv
                    )

                    record[f"AbsGap_{feature}"] = (
                        abs(dv-bv)
                    )

                rows.append(record)

            if index % 50 == 0:

                print(
                    f"{index}/{grouped.ngroups}"
                )

    raw = pd.DataFrame(rows)

    assert len(raw) == len(plan)*4

    assert np.isfinite(

        raw[
            [
                f"{prefix}_{feature}"

                for prefix in ["Defect", "BG"]

                for feature in FEATURES
            ]
        ].to_numpy()

    ).all()

    return raw


# ==================================================
# 8. 固定標準化尺度
# ==================================================

def apply_fixed_scale(raw, scales):

    raw = raw.copy()

    included = scales[
        scales["Included"] == True
    ]

    matrix = []

    for _, row in included.iterrows():

        feature = row["Feature"]

        sd = float(row["Original_SD"])

        assert sd > 0

        matrix.append(

            raw[
                f"SignedGap_{feature}"
            ].to_numpy()/sd

        )

    assert len(matrix) > 0

    matrix = np.column_stack(matrix)

    raw["Feature_Distance"] = np.sqrt(
        np.sum(matrix**2, axis=1)
    )

    return raw


# ==================================================
# 9. 特徵一致性比較圖
# ==================================================

def plot_consistency(before, after):

    b = before.groupby(
        "Feature"
    )["Mean_Absolute_Difference"].mean()

    a = after.groupby(
        "Feature"
    )["Mean_Absolute_Difference"].mean()

    b = b.reindex(FEATURES)
    a = a.reindex(FEATURES)

    fig, axes = plt.subplots(
        2, 4,
        figsize=(13, 7)
    )

    for ax, feature in zip(
        axes.ravel(), FEATURES
    ):

        values = [
            b[feature],
            a[feature]
        ]

        ax.bar(
            [0, 1],
            values,
            color=["0.65", "0.25"]
        )

        ax.set_xticks(
            [0, 1],
            ["V1", "V2"]
        )

        ax.set_title(feature)

        ax.set_ylabel("MAE")

        ax.ticklabel_format(
            axis="y",
            style="sci",
            scilimits=(-3, 3)
        )

        ax.grid(
            axis="y",
            alpha=0.2
        )

    fig.suptitle(
        "與實驗15之特徵計算一致性比較"
    )

    fig.tight_layout()

    save_fig(
        fig,
        PREPARE / "Fig01_Texture_Consistency.png"
    )


# ==================================================
# 10. 建立人工背景審查資料
# ==================================================

def build_review(plan, maps):

    folder = PREPARE / "Review_Sheets"

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    review = plan.sort_values(
        PATCH_KEY
    ).reset_index(drop=True)

    review.insert(
        0,
        "Review_ID",
        np.arange(1, len(review)+1)
    )

    review["Page"] = (
        (review["Review_ID"]-1)
        // PATCHES_PER_PAGE + 1
    )

    review["Review_Status"] = "pending"

    review["Review_Note"] = ""

    save_csv(
        review,
        REVIEW
    )

    for page, sub in review.groupby("Page"):

        fig, axes = plt.subplots(
            4, 6,
            figsize=(15, 10)
        )

        axes = axes.ravel()

        for ax in axes:

            ax.axis("off")

        cache = {}

        for i, (_, row) in enumerate(
            sub.iterrows()
        ):

            image_id = row["Image_ID"]

            if image_id not in cache:

                cache[image_id] = read_color(
                    maps["A_Original"][image_id]
                )

            image = cache[image_id]

            defect = get_box(
                row, "Defect"
            )

            background = get_box(
                row, "BG"
            )

            # 左圖：背景所在位置與影像上下文
            context = image.copy()

            for box, color in [

                (defect, (0, 0, 255)),

                (background, (255, 180, 0))

            ]:

                x1, y1, x2, y2 = box

                cv2.rectangle(
                    context,
                    (x1, y1),
                    (x2-1, y2-1),
                    color,
                    3
                )

            ax1 = axes[i*2]

            ax1.imshow(
                cv2.cvtColor(
                    context,
                    cv2.COLOR_BGR2RGB
                )
            )

            ax1.set_title(
                f"ID {row['Review_ID']}\n"
                f"{image_id}",
                fontsize=8
            )

            # 右圖：實際背景裁切
            ax2 = axes[i*2+1]

            ax2.imshow(
                cv2.cvtColor(
                    crop(image, background),
                    cv2.COLOR_BGR2RGB
                )
            )

            ax2.set_title(
                "Background ROI",
                fontsize=8
            )

        fig.suptitle(
            f"背景人工審查｜Page {page:04d}\n"
            "紅框：瑕疵；藍框：背景"
        )

        fig.tight_layout()

        save_fig(
            fig,
            folder / f"Review_{page:04d}.png"
        )

        if page % 20 == 0:

            print(
                f"背景審查圖："
                f"{page}/{review['Page'].max()}"
            )

    return review


# ==================================================
# 11. Prepare 階段
# ==================================================

def prepare():

    start = time.perf_counter()

    if PREPARE.exists():

        raise FileExistsError(
            f"資料夾已存在：{PREPARE}"
        )

    module20 = load_module20()

    read_gray, calculate_features = (
        load_texture15()
    )

    (
        detection,
        original,
        plan,
        old_raw,
        maps

    ) = load_inputs(module20)

    PREPARE.mkdir(parents=True)

    print(
        "\n========== 灰階解碼驗證 =========="
    )

    decoding = compare_decoding(
        maps,
        plan,
        read_gray
    )

    save_csv(
        decoding,
        PREPARE / "gray_decoding_comparison.csv"
    )

    decoding_summary = decoding.groupby(
        "Group",
        as_index=False
    ).agg(
        Images=("Image_ID", "nunique"),
        Mean_Pixel_Difference_Rate=(
            "Different_Pixel_Rate", "mean"
        ),
        Mean_Quantized_Difference_Rate=(
            "Quantized_Different_Rate", "mean"
        ),
        Max_Pixel_Difference=(
            "Max_Absolute_Difference", "max"
        )
    )

    save_csv(
        decoding_summary,
        PREPARE / "gray_decoding_summary.csv"
    )

    print(
        decoding_summary.to_string(index=False)
    )

    print(
        "\n========== V2 特徵重新計算 =========="
    )

    v2 = calculate_v2(
        plan,
        maps,
        read_gray,
        calculate_features
    )

    v2, scales = (
        module20.standardize_distance(v2)
    )

    roi = module20.aggregate_roi(
        v2,
        detection
    )

    check = module20.check_previous_texture(
        roi,
        detection
    )

    save_csv(
        check,
        PREPARE / "texture_consistency_check.csv"
    )

    save_csv(
        scales,
        PREPARE / "fixed_feature_scales.csv"
    )

    save_csv(
        v2,
        PREPARE / "v2_patch_features.csv"
    )

    save_csv(
        roi,
        PREPARE / "v2_roi_features.csv"
    )

    print(
        "\n========== 特徵一致性檢查 =========="
    )

    print(
        check.to_string(index=False)
    )

    before = read_csv(
        OLD / "previous_texture_check.csv"
    )

    plot_consistency(
        before,
        check
    )

    if not check["All_Close"].all():

        raise RuntimeError(
            "特徵仍未完全一致。"
            "請先檢查texture_consistency_check.csv，"
            "暫停後續分析。"
        )

    # 先輸出V2統計，不必等待人工審查
    paired = module20.build_paired(roi)

    stats = module20.run_statistics(
        paired
    )

    effects = module20.analyze_transitions(
        paired
    )

    save_csv(
        stats,
        PREPARE / "v2_paired_statistics.csv"
    )

    save_csv(
        effects,
        PREPARE / "v2_transition_effects.csv"
    )

    print(
        "\n========== V2 綜合距離 =========="
    )

    print(

        stats[
            stats["Metric"]
            == "Delta_Feature_Distance"
        ].round(6).to_string(index=False)

    )

    print(
        "\n========== 建立背景審查圖 =========="
    )

    review = build_review(
        plan,
        maps
    )

    metadata = {
        "source15_sha256": sha256(SOURCE15),
        "source20_sha256": sha256(SOURCE20),
        "sampling_plan_sha256": sha256(
            OLD / "background_sampling_plan.csv"
        ),
        "v2_patch_sha256": sha256(
            PREPARE / "v2_patch_features.csv"
        ),
        "all_texture_checks_passed":
            bool(check["All_Close"].all()),
        "background_patches": len(plan),
        "review_pages":
            int(review["Page"].max()),
        "review_method":
            "Manual assessment using Original only",
        "scale_reference":
            "V2 Original pooled SD"
    }

    (
        PREPARE / "prepare_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        "\n========== Prepare 完成 =========="
    )

    print(
        "特徵一致性："
        f"{check['All_Close'].sum()}/{len(check)}"
    )

    print(
        f"背景審查樣本：{len(review)}"
    )

    print(
        f"審查圖數量：{review['Page'].max()}"
    )

    print(
        f"運算時間："
        f"{(time.perf_counter()-start)/60:.2f}分鐘"
    )

    print(f"輸出位置：{PREPARE}")


# ==================================================
# 12. 人工審查結果驗證
# ==================================================

def validate_review(plan):

    review = read_csv(REVIEW)

    assert not review.duplicated(
        PATCH_KEY
    ).any()

    assert len(review) == len(plan)

    review["Review_Status"] = (

        review["Review_Status"]
        .fillna("pending")
        .astype(str)
        .str.strip()
        .str.lower()

    )

    allowed = {
        "accept",
        "reject",
        "uncertain",
        "pending"
    }

    assert set(
        review["Review_Status"]
    ).issubset(allowed)

    check = plan.merge(
        review,
        on=PATCH_KEY,
        suffixes=("_Plan", "_Review"),
        validate="one_to_one"
    )

    assert len(check) == len(plan)

    for prefix in ["Defect", "BG"]:

        for c in [
            "X1", "Y1", "X2", "Y2"
        ]:

            name = f"{prefix}_{c}"

            assert np.array_equal(
                check[f"{name}_Plan"],
                check[f"{name}_Review"]
            )

    print(
        review["Review_Status"].value_counts()
    )

    if (
        review["Review_Status"] == "pending"
    ).any():

        raise RuntimeError(
            "仍有未審查樣本。"
            "請完成背景審查後再執行analyze。"
        )

    accepted = review[
        review["Review_Status"] == "accept"
    ][PATCH_KEY]

    if accepted.empty:

        raise RuntimeError(
            "沒有通過審查的背景樣本。"
        )

    return review, accepted


# ==================================================
# 13. 共同樣本與統計分析
# ==================================================

def analyze_version(
    module20,
    raw,
    detection,
    version,
    scope
):

    roi = module20.aggregate_roi(
        raw,
        detection
    )

    paired = module20.build_paired(
        roi
    )

    # 每組比較使用相同亂數起點
    module20.rng = np.random.default_rng(
        SEED
    )

    stats = module20.run_statistics(
        paired
    )

    effects = module20.analyze_transitions(
        paired
    )

    summary = module20.build_summary(
        roi
    )

    for df in [
        stats, effects, summary
    ]:

        df.insert(0, "Version", version)
        df.insert(1, "Scope", scope)

    return (
        roi,
        paired,
        stats,
        effects,
        summary
    )


# ==================================================
# 14. 穩健性圖表
# ==================================================

def plot_robustness(stats):

    sub = stats[

        (stats["Scope"] == "Common_ROI")

        &

        (
            stats["Metric"]
            == "Delta_Feature_Distance"
        )

    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    versions = ["V1", "V2", "V3"]

    offsets = [-0.20, 0, 0.20]

    colors = ["0.7", "0.4", "0.1"]

    for version, offset, color in zip(
        versions,
        offsets,
        colors
    ):

        v = sub[
            sub["Version"] == version
        ].set_index("Group").reindex(
            GROUPS[1:]
        )

        y = np.arange(3)+offset

        ax.hlines(
            y,
            v["CI_Lower"],
            v["CI_Upper"],
            color=color,
            linewidth=2
        )

        ax.scatter(
            v["Mean_Difference"],
            y,
            color=color,
            label=version,
            s=40
        )

    ax.axvline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_yticks(
        range(3),
        SHORT[1:]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Paired Feature Distance Difference"
    )

    ax.set_title(
        "共同瑕疵樣本之特徵距離穩健性比較"
    )

    ax.legend(frameon=False)

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    save_fig(
        fig,
        FINAL / "Fig02_Statistical_Robustness.png"
    )


def plot_coverage(coverage):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    sub = coverage[
        coverage["Variable"] == "Class"
    ]

    table = sub.pivot(
        index="Category",
        columns="Version",
        values="Coverage_Rate"
    )

    table = table.reindex(
        columns=["V2", "V3"]
    )

    table.mul(100).plot.barh(
        ax=ax,
        color=["0.65", "0.25"]
    )

    ax.set_xlim(0, 105)

    ax.set_xlabel("Coverage (%)")

    ax.set_ylabel("")

    ax.set_title(
        "人工審查前後之類別涵蓋率"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    save_fig(
        fig,
        FINAL / "Fig01_Coverage_Comparison.png"
    )


def plot_transition_effects(effects):

    sub = effects[

        (effects["Scope"] == "Common_ROI")

        &

        (
            effects["Metric"]
            == "Delta_Feature_Distance"
        )

    ]

    table = sub.pivot(
        index="Group",
        columns="Version",
        values="Cohen_d"
    )

    table = table.reindex(
        index=GROUPS[1:],
        columns=["V1", "V2", "V3"]
    )

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    table.plot.bar(
        ax=ax,
        color=["0.75", "0.45", "0.15"]
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xticklabels(
        SHORT[1:],
        rotation=0
    )

    ax.set_ylabel(
        "Cohen's d (Lost - Stable)"
    )

    ax.set_xlabel("")

    ax.set_title(
        "新增漏檢效果量之穩健性比較"
    )

    fig.tight_layout()

    save_fig(
        fig,
        FINAL / "Fig03_Transition_Robustness.png"
    )


# ==================================================
# 15. Analyze 階段
# ==================================================

def analyze():

    start = time.perf_counter()

    if FINAL.exists():

        raise FileExistsError(
            f"資料夾已存在：{FINAL}"
        )

    module20 = load_module20()

    (
        detection,
        original,
        plan,
        v1,
        maps

    ) = load_inputs(module20)

    metadata = json.loads(

        (
            PREPARE / "prepare_metadata.json"
        ).read_text(encoding="utf-8")

    )

    assert metadata[
        "all_texture_checks_passed"
    ]

    assert metadata[
        "source15_sha256"
    ] == sha256(SOURCE15)

    assert metadata[
        "source20_sha256"
    ] == sha256(SOURCE20)

    assert metadata[
        "sampling_plan_sha256"
    ] == sha256(
        OLD / "background_sampling_plan.csv"
    )

    assert metadata[
        "v2_patch_sha256"
    ] == sha256(
        PREPARE / "v2_patch_features.csv"
    )

    v2 = read_csv(
        PREPARE / "v2_patch_features.csv"
    )

    scales = read_csv(
        PREPARE / "fixed_feature_scales.csv"
    )

    review, accepted = validate_review(
        plan
    )

    # V3僅保留人工確認的背景
    v3 = v2.merge(
        accepted,
        on=PATCH_KEY,
        validate="many_to_one"
    )

    assert len(v3) == len(accepted)*4

    # 所有版本使用相同V2尺度
    v1 = apply_fixed_scale(v1, scales)
    v2 = apply_fixed_scale(v2, scales)
    v3 = apply_fixed_scale(v3, scales)

    common = v3[KEY].drop_duplicates()

    assert len(common) > 0

    datasets = [

        ("V1", "All_Eligible", v1),

        ("V2", "All_Eligible", v2),

        ("V3", "All_Eligible", v3),

        (
            "V1",
            "Common_ROI",
            v1.merge(
                common,
                on=KEY,
                validate="many_to_one"
            )
        ),

        (
            "V2",
            "Common_ROI",
            v2.merge(
                common,
                on=KEY,
                validate="many_to_one"
            )
        ),

        (
            "V3",
            "Common_ROI",
            v3
        )

    ]

    FINAL.mkdir(parents=True)

    all_stats = []
    all_effects = []
    all_summary = []
    sample_rows = []

    for version, scope, raw in datasets:

        print(
            f"\n========== "
            f"{version} / {scope} =========="
        )

        (
            roi,
            paired,
            stats,
            effects,
            summary

        ) = analyze_version(
            module20,
            raw,
            detection,
            version,
            scope
        )

        save_csv(
            roi,
            FINAL / f"{version}_{scope}_roi.csv"
        )

        save_csv(
            paired,
            FINAL / f"{version}_{scope}_paired.csv"
        )

        all_stats.append(stats)
        all_effects.append(effects)
        all_summary.append(summary)

        sample_rows.append({
            "Version": version,
            "Scope": scope,
            "Defect_ROI":
                raw[KEY].drop_duplicates().shape[0],
            "Background_Patches":
                raw[PATCH_KEY].drop_duplicates().shape[0],
            "Images":
                raw["Image_ID"].nunique()
        })

    stats = pd.concat(
        all_stats,
        ignore_index=True
    )

    effects = pd.concat(
        all_effects,
        ignore_index=True
    )

    summary = pd.concat(
        all_summary,
        ignore_index=True
    )

    samples = pd.DataFrame(
        sample_rows
    )

    # --------------------------------------------------
    # V2與V3涵蓋率及選樣偏差
    # --------------------------------------------------

    coverage_tables = []
    bias_tables = []

    for version, raw in [
        ("V2", v2),
        ("V3", v3)
    ]:

        coverage = original[
            KEY + [
                "Class",
                "Size_Group",
                "Relative_Area"
            ]
        ].copy()

        counts = raw[
            raw["Group"] == "A_Original"
        ].groupby(
            KEY,
            as_index=False
        ).size().rename(
            columns={
                "size": "Background_Count"
            }
        )

        coverage = coverage.merge(
            counts,
            on=KEY,
            how="left",
            validate="one_to_one"
        )

        coverage["Background_Count"] = (

            coverage["Background_Count"]
            .fillna(0)
            .astype(int)

        )

        coverage["Eligible"] = (

            coverage["Background_Count"] > 0

        ).astype(int)

        table, bias = (
            module20.coverage_summary(
                coverage,
                original
            )
        )

        table.insert(
            0, "Version", version
        )

        bias.insert(
            0, "Version", version
        )

        coverage_tables.append(table)
        bias_tables.append(bias)

    coverage_table = pd.concat(
        coverage_tables,
        ignore_index=True
    )

    bias_table = pd.concat(
        bias_tables,
        ignore_index=True
    )

    save_csv(
        stats,
        FINAL / "robustness_statistics.csv"
    )

    save_csv(
        effects,
        FINAL / "robustness_transition_effects.csv"
    )

    save_csv(
        summary,
        FINAL / "robustness_feature_summary.csv"
    )

    save_csv(
        samples,
        FINAL / "robustness_sample_summary.csv"
    )

    save_csv(
        coverage_table,
        FINAL / "robustness_coverage.csv"
    )

    save_csv(
        bias_table,
        FINAL / "robustness_sampling_bias.csv"
    )

    save_csv(
        review,
        FINAL / "completed_background_review.csv"
    )

    save_csv(
        accepted,
        FINAL / "accepted_background_patches.csv"
    )

    plot_coverage(coverage_table)

    plot_robustness(stats)

    plot_transition_effects(effects)

    final_metadata = {
        "seed": SEED,
        "review_sha256": sha256(REVIEW),
        "accepted_backgrounds": len(accepted),
        "common_roi": len(common),
        "review_status_counts":
            review["Review_Status"]
            .value_counts().to_dict(),
        "fixed_scale":
            "V2 Original pooled SD",
        "holm_correction":
            "27 comparisons within each analysis",
        "limitations": [
            "Manual review does not guarantee "
            "background is defect-free.",
            "Background structures are not "
            "necessarily semantically matched.",
            "V3 removes rejected and uncertain "
            "patches without replacing them.",
            "Common ROI analysis controls "
            "ROI composition but not patch composition.",
            "V1 values are rescaled for fair comparison "
            "and may differ from experiment20.",
            "Sensitivity analyses are exploratory.",
            "Residual cross-split similarity "
            "has not been fully excluded."
        ]
    }

    (
        FINAL / "run_metadata.json"
    ).write_text(
        json.dumps(
            final_metadata,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        "\n========== 樣本涵蓋率 =========="
    )

    print(
        samples.to_string(index=False)
    )

    print(
        "\n========== 綜合距離穩健性 =========="
    )

    print(

        stats[
            stats["Metric"]
            == "Delta_Feature_Distance"
        ].round(6).to_string(index=False)

    )

    print(
        "\n========== 選樣偏差 =========="
    )

    print(
        bias_table.round(6).to_string(index=False)
    )

    print(
        "\n========== 實驗完成 =========="
    )

    print(
        f"共同瑕疵數：{len(common)}"
    )

    print(
        f"通過審查背景數：{len(accepted)}"
    )

    print(
        f"運算時間："
        f"{(time.perf_counter()-start)/60:.2f}分鐘"
    )

    print(f"輸出位置：{FINAL}")


# ==================================================
# 16. 主程式
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["prepare", "analyze"],
        default="prepare"
    )

    args = parser.parse_args()

    if args.stage == "prepare":

        prepare()

    else:

        analyze()


if __name__ == "__main__":

    main()
