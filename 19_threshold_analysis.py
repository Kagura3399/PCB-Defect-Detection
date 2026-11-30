
"""
19 | Confidence Threshold Sensitivity Analysis
PCB Defect Detection Research

研究目的：
1. 評估不同 Confidence 門檻下的辨識效能
2. 分析 Precision、Recall、F1、FP、FN 的取捨
3. 比較不同瑕疵尺寸與類別的門檻敏感度
4. 驗證既有 Confidence = 0.25 的實驗結果
"""

from pathlib import Path
import importlib
import hashlib
import json
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ultralytics import YOLO


# ==================================================
# 1. 基本設定
# ==================================================

ROOT = Path(__file__).resolve().parent

PREP = ROOT / "experiments_final"

RESEARCH = (
    ROOT / "results" / "research_analysis"
)

SOURCE = RESEARCH / "02_Detection"

OUT = RESEARCH / "05_Threshold"

WEIGHTS = (
    ROOT / "results"
    / "PCB_YOLO26s_Final_Exploratory"
    / "weights" / "best.pt"
)

EXPECTED_HASH = (
    "dfa1c2dbe8c2ccc81fc441d91b5ec68a20"
    "bd7206959df598a9a8eb57ac816524"
)

old = importlib.import_module(
    "10b_error_analysis_final"
)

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

CLASSES = [
    "Short_circuit",
    "damged",
    "lack_of_part",
    "miss_welding",
    "redundant",
    "slug",
    "spillover"
]

SIZES = [
    "Small",
    "Medium",
    "Large"
]

THRESHOLDS = np.round(
    np.arange(0.05, 1.00, 0.05),
    2
)

LOW_CONF = 0.001
BASE_CONF = 0.25

MATCH_IOU = 0.50
NMS_IOU = 0.70

IMGSZ = 640
BATCH = 8
DEVICE = "0"
MAX_DET = 300

EXPECTED_IMAGES = 440
EXPECTED_ROI = 1569

BASELINE = {

    "A_Original": (1449, 108, 120),

    "B_Gaussian": (1436, 84, 133),

    "C_CLAHE": (1414, 114, 155),

    "D_Combined": (1420, 116, 149)

}

COLORS = {

    "A_Original": "#333333",

    "B_Gaussian": "#52789E",

    "C_CLAHE": "#65927B",

    "D_Combined": "#B07860"

}

STYLES = {

    "A_Original": "-",

    "B_Gaussian": "--",

    "C_CLAHE": "-.",

    "D_Combined": ":"

}

MARKERS = {

    "A_Original": "o",

    "B_Gaussian": "s",

    "C_CLAHE": "^",

    "D_Combined": "D"

}

plt.rcParams["font.family"] = [
    "DFKai-SB",
    "Microsoft JhengHei",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12


# ==================================================
# 2. 共用函式
# ==================================================

def save_csv(df, filename):

    df.to_csv(

        OUT / filename,

        index=False,

        encoding="utf-8-sig"

    )


def save_fig(fig, filename):

    fig.savefig(

        OUT / filename,

        dpi=300,

        bbox_inches="tight",

        facecolor="white"

    )

    plt.close(fig)


def divide(a, b):

    return a / b if b > 0 else np.nan


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


def get_paths(group):

    folder = PREP / group / "images"

    paths = sorted([

        p for p in folder.iterdir()

        if p.is_file()

        and p.suffix.lower() in old.EXTS

    ])

    assert len(paths) == EXPECTED_IMAGES

    assert len({
        p.stem for p in paths
    }) == EXPECTED_IMAGES

    return paths


def get_prediction_array(result):

    if (

        result.boxes is None

        or len(result.boxes) == 0

    ):

        return np.empty(
            (0, 6),
            dtype=np.float32
        )

    return np.column_stack([

        result.boxes.cls.cpu().numpy(),

        result.boxes.xyxy.cpu().numpy(),

        result.boxes.conf.cpu().numpy()

    ]).astype(np.float32)


def filter_predictions(pred, threshold):

    # 與 Ultralytics 的 confidence 篩選一致
    return pred[
        pred[:, 5] > threshold
    ]


# ==================================================
# 3. 載入第 16 階段 ROI 資料
# ==================================================

def load_reference():

    merged = pd.read_csv(

        SOURCE / "texture_detection_merged.csv"

    )

    image_data = pd.read_csv(

        SOURCE / "image_detection.csv"

    )

    assert len(merged) == 6276

    assert len(image_data) == 1760

    assert not merged.duplicated([

        "Group",

        "Image_ID",

        "GT_Index"

    ]).any()

    assert not image_data.duplicated([

        "Group",

        "Image_ID"

    ]).any()

    reference = {}

    for group in GROUPS:

        subset = merged[
            merged["Group"] == group
        ]

        assert len(subset) == EXPECTED_ROI

        reference[group] = {

            str(image_id):

                rows.sort_values(
                    "GT_Index"
                ).reset_index(drop=True)

            for image_id, rows in

            subset.groupby("Image_ID")

        }

    return merged, image_data, reference


# ==================================================
# 4. 固定模型推論
# ==================================================

def infer_group(model, group, conf):

    paths = get_paths(group)

    cache = {}

    for start in range(
        0, len(paths), BATCH
    ):

        chunk = paths[
            start:start + BATCH
        ]

        results = model.predict(

            source=[
                str(p) for p in chunk
            ],

            batch=BATCH,

            imgsz=IMGSZ,

            conf=conf,

            iou=NMS_IOU,

            max_det=MAX_DET,

            augment=False,

            device=DEVICE,

            verbose=False,

            save=False

        )

        assert len(results) == len(chunk)

        for path, result in zip(
            chunk, results
        ):

            assert (
                Path(result.path).stem
                == path.stem
            )

            h, w = result.orig_shape

            label_path = (

                PREP / group / "labels"

                / f"{path.stem}.txt"

            )

            assert label_path.exists()

            gt = old.read_gt(
                label_path, w, h
            )

            pred = get_prediction_array(
                result
            )

            cache[path.stem] = {

                "gt": gt,

                "pred": pred,

                "width": w,

                "height": h

            }

        if (

            (start + BATCH) % 80 == 0

            or start + BATCH >= len(paths)

        ):

            print(

                f"  {group} | "

                f"conf={conf:.3f} | "

                f"{min(start+BATCH, len(paths))}"

                f"/{len(paths)}"

            )

    assert len(cache) == EXPECTED_IMAGES

    assert sum(

        len(item["gt"])

        for item in cache.values()

    ) == EXPECTED_ROI

    return cache


# ==================================================
# 5. 驗證低門檻篩選與直接推論
# ==================================================

def compare_prediction_sets(a, b):

    if a.shape != b.shape:

        return False

    if len(a) == 0:

        return True

    # 排除單純預測框排序不同
    order_a = np.lexsort((

        a[:, 4],

        a[:, 3],

        a[:, 2],

        a[:, 1],

        a[:, 5],

        a[:, 0]

    ))

    order_b = np.lexsort((

        b[:, 4],

        b[:, 3],

        b[:, 2],

        b[:, 1],

        b[:, 5],

        b[:, 0]

    ))

    a = a[order_a]
    b = b[order_b]

    same_class = np.array_equal(

        a[:, 0],

        b[:, 0]

    )

    same_boxes = np.allclose(

        a[:, 1:5],

        b[:, 1:5],

        atol=1e-3,

        rtol=0

    )

    same_conf = np.allclose(

        a[:, 5],

        b[:, 5],

        atol=1e-5,

        rtol=0

    )

    return bool(

        same_class

        and same_boxes

        and same_conf

    )


def validate_prediction_cache(
    low_cache,
    direct_cache,
    group
):

    checks = []

    assert set(low_cache) == set(direct_cache)

    for image_id in sorted(low_cache):

        low = low_cache[image_id]

        direct = direct_cache[image_id]

        assert np.array_equal(

            low["gt"],

            direct["gt"]

        )

        filtered = filter_predictions(

            low["pred"],

            BASE_CONF

        )

        same = compare_prediction_sets(

            filtered,

            direct["pred"]

        )

        checks.append({

            "Group": group,

            "Image_ID": image_id,

            "Filtered_Predictions":
                len(filtered),

            "Direct_Predictions":
                len(direct["pred"]),

            "Prediction_Set_Match": same,

            "Low_Conf_MaxDet_Reached":

                len(low["pred"]) >= MAX_DET

        })

    return pd.DataFrame(checks)


# ==================================================
# 6. 單張影像的瑕疵配對
# ==================================================

def match_image(gt, pred):

    tp, wrong, missed, extra = (

        old.associate(

            gt,

            pred,

            MATCH_IOU

        )

    )

    status = np.full(

        len(gt),

        "FN",

        dtype=object

    )

    confidence = np.full(

        len(gt),

        np.nan

    )

    matched_iou = np.full(

        len(gt),

        np.nan

    )

    for gi, pi, overlap in tp:

        gi = int(gi)
        pi = int(pi)

        status[gi] = "TP"

        confidence[gi] = float(
            pred[pi, 5]
        )

        matched_iou[gi] = float(
            overlap
        )

    for gi, pi, overlap in wrong:

        gi = int(gi)
        pi = int(pi)

        status[gi] = "Wrong_Class"

        confidence[gi] = float(
            pred[pi, 5]
        )

        matched_iou[gi] = float(
            overlap
        )

    tp_count = len(tp)

    fp_count = len(extra) + len(wrong)

    fn_count = len(missed) + len(wrong)

    assert tp_count + fn_count == len(gt)

    assert tp_count + fp_count == len(pred)

    return {

        "TP": tp_count,

        "FP": fp_count,

        "FN": fn_count,

        "Wrong_Class": len(wrong),

        "Unmatched_FP": len(extra),

        "Unmatched_FN": len(missed),

        "Status": status,

        "Confidence": confidence,

        "Matched_IoU": matched_iou

    }


# ==================================================
# 7. 評估不同 Confidence 門檻
# ==================================================

def evaluate_thresholds(
    group,
    cache,
    reference
):

    image_rows = []
    roi_rows = []

    for threshold in THRESHOLDS:

        threshold = float(threshold)

        for image_id, item in cache.items():

            gt = item["gt"]

            pred = filter_predictions(

                item["pred"],

                threshold

            )

            result = match_image(
                gt, pred
            )

            image_rows.append({

                "Group": group,

                "Threshold": threshold,

                "Image_ID": image_id,

                "GT_Instances": len(gt),

                "Predictions": len(pred),

                "TP": result["TP"],

                "FP": result["FP"],

                "FN": result["FN"],

                "Wrong_Class":
                    result["Wrong_Class"],

                "Unmatched_FP":
                    result["Unmatched_FP"],

                "Unmatched_FN":
                    result["Unmatched_FN"]

            })

            if len(gt) == 0:

                assert image_id not in reference

                continue

            ref = reference[image_id]

            assert len(ref) == len(gt)

            for _, row in ref.iterrows():

                gi = int(row["GT_Index"])

                assert 0 <= gi < len(gt)

                assert (

                    int(gt[gi, 0])

                    == int(row["Class_ID"])

                )

                ref_box = row[

                    ["X1", "Y1", "X2", "Y2"]

                ].to_numpy(dtype=float)

                assert np.max(

                    np.abs(

                        gt[gi, 1:5] - ref_box

                    )

                ) <= 2.0

                status = result["Status"][gi]

                roi_rows.append({

                    "Group": group,

                    "Threshold": threshold,

                    "Image_ID": image_id,

                    "ROI_ID": int(row["ROI_ID"]),

                    "GT_Index": gi,

                    "Class_ID": int(
                        row["Class_ID"]
                    ),

                    "Class": row["Class"],

                    "Size_Group":
                        row["Size_Group"],

                    "Relative_Area":
                        row["Relative_Area"],

                    "Status": status,

                    "Detected": int(
                        status == "TP"
                    ),

                    "Confidence":

                        result["Confidence"][gi],

                    "Matched_IoU":

                        result["Matched_IoU"][gi]

                })

    return (

        pd.DataFrame(image_rows),

        pd.DataFrame(roi_rows)

    )


# ==================================================
# 8. 整體辨識指標
# ==================================================

def summarize_overall(image_df):

    summary = image_df.groupby([

        "Group",

        "Threshold"

    ], as_index=False)[[

        "GT_Instances",

        "Predictions",

        "TP",

        "FP",

        "FN",

        "Wrong_Class",

        "Unmatched_FP",

        "Unmatched_FN"

    ]].sum()

    summary["Precision"] = [

        divide(tp, tp + fp)

        for tp, fp in zip(

            summary["TP"],

            summary["FP"]

        )

    ]

    summary["Recall"] = [

        divide(tp, tp + fn)

        for tp, fn in zip(

            summary["TP"],

            summary["FN"]

        )

    ]

    summary["F1"] = [

        divide(

            2 * tp,

            2 * tp + fp + fn

        )

        for tp, fp, fn in zip(

            summary["TP"],

            summary["FP"],

            summary["FN"]

        )

    ]

    summary["FP_Per_Image"] = (

        summary["FP"] / EXPECTED_IMAGES

    )

    summary["FN_Per_Image"] = (

        summary["FN"] / EXPECTED_IMAGES

    )

    assert len(summary) == 76

    assert (

        summary["GT_Instances"]

        == EXPECTED_ROI

    ).all()

    return summary


# ==================================================
# 9. 尺寸與類別摘要
# ==================================================

def summarize_roi(roi_df, subgroup):

    summary = roi_df.groupby([

        "Group",

        "Threshold",

        subgroup

    ], as_index=False).agg(

        GT_Instances=("Detected", "size"),

        TP=("Detected", "sum"),

        Images=("Image_ID", "nunique")

    )

    summary["FN"] = (

        summary["GT_Instances"]

        - summary["TP"]

    )

    summary["Recall"] = (

        summary["TP"]

        / summary["GT_Instances"]

    )

    summary["Low_Sample"] = (

        summary["GT_Instances"] < 30

    )

    return summary


# ==================================================
# 10. 驗證第 16 階段基準結果
# ==================================================

def verify_baseline(
    summary,
    roi_df,
    image_df,
    reference_merged,
    reference_images
):

    checks = []

    base = summary[

        np.isclose(

            summary["Threshold"],

            BASE_CONF

        )

    ]

    for group in GROUPS:

        row = base[

            base["Group"] == group

        ].iloc[0]

        actual = (

            int(row["TP"]),

            int(row["FP"]),

            int(row["FN"])

        )

        expected = BASELINE[group]

        assert actual == expected, (

            f"{group} 基準結果不一致："

            f"{actual} != {expected}"

        )

        checks.append({

            "Group": group,

            "TP": actual[0],

            "FP": actual[1],

            "FN": actual[2],

            "Overall_Match": True

        })

    # 驗證逐影像計數
    count_cols = [

        "TP",

        "FP",

        "FN",

        "Predictions",

        "Wrong_Class",

        "Unmatched_FP",

        "Unmatched_FN"

    ]

    base_images = image_df[

        np.isclose(

            image_df["Threshold"],

            BASE_CONF

        )

    ]

    image_check = base_images.merge(

        reference_images[

            ["Group", "Image_ID"]

            + count_cols

        ],

        on=["Group", "Image_ID"],

        suffixes=("", "_Reference"),

        validate="one_to_one"

    )

    assert len(image_check) == 1760

    for col in count_cols:

        assert (

            image_check[col]

            == image_check[f"{col}_Reference"]

        ).all(), f"逐影像 {col} 不一致"

    # 驗證逐瑕疵辨識狀態
    base_roi = roi_df[

        np.isclose(

            roi_df["Threshold"],

            BASE_CONF

        )

    ]

    roi_check = base_roi.merge(

        reference_merged[[

            "Group",

            "Image_ID",

            "ROI_ID",

            "Status",

            "Detected",

            "Confidence",

            "Matched_IoU"

        ]],

        on=[

            "Group",

            "Image_ID",

            "ROI_ID"

        ],

        suffixes=("", "_Reference"),

        validate="one_to_one"

    )

    assert len(roi_check) == 6276

    assert (

        roi_check["Status"]

        == roi_check["Status_Reference"]

    ).all()

    assert (

        roi_check["Detected"]

        == roi_check["Detected_Reference"]

    ).all()

    for col in [

        "Confidence",

        "Matched_IoU"

    ]:

        assert np.allclose(

            roi_check[col],

            roi_check[f"{col}_Reference"],

            atol=1e-5,

            rtol=0,

            equal_nan=True

        ), f"{col} 不一致"

    return pd.DataFrame(checks)


# ==================================================
# 11. 門檻變化與基準比較
# ==================================================

def build_threshold_difference(summary):

    original = summary[

        summary["Group"] == "A_Original"

    ][[

        "Threshold",

        "Precision",

        "Recall",

        "F1",

        "FP",

        "FN"

    ]]

    compared = summary.merge(

        original,

        on="Threshold",

        suffixes=("", "_Original"),

        validate="many_to_one"

    )

    for metric in [

        "Precision",

        "Recall",

        "F1",

        "FP",

        "FN"

    ]:

        compared[f"Delta_{metric}"] = (

            compared[metric]

            - compared[f"{metric}_Original"]

        )

    return compared


def build_transition_summary(roi_df):

    base = roi_df[

        np.isclose(

            roi_df["Threshold"],

            BASE_CONF

        )

    ][[

        "Group",

        "Image_ID",

        "ROI_ID",

        "Detected"

    ]]

    paired = roi_df.merge(

        base,

        on=[

            "Group",

            "Image_ID",

            "ROI_ID"

        ],

        suffixes=("", "_Base"),

        validate="many_to_one"

    )

    paired["Recovered"] = (

        (paired["Detected_Base"] == 0)

        & (paired["Detected"] == 1)

    ).astype(int)

    paired["Lost"] = (

        (paired["Detected_Base"] == 1)

        & (paired["Detected"] == 0)

    ).astype(int)

    return paired.groupby([

        "Group",

        "Threshold"

    ], as_index=False).agg(

        Recovered=("Recovered", "sum"),

        Lost=("Lost", "sum")

    )


# ==================================================
# 12. 描述性門檻摘要
# ==================================================

def summarize_robustness(summary, difference):

    rows = []

    for group in GROUPS:

        sub = summary[

            summary["Group"] == group

        ].sort_values("Threshold")

        delta = difference[

            difference["Group"] == group

        ]

        best = sub.sort_values(

            ["F1", "Threshold"],

            ascending=[False, True]

        ).iloc[0]

        rows.append({

            "Group": group,

            "Mean_Grid_Recall":
                sub["Recall"].mean(),

            "Mean_Grid_F1":
                sub["F1"].mean(),

            "Mean_Grid_Precision":
                sub["Precision"].mean(),

            "Recall_Below_Original_Count":

                int((

                    delta["Delta_Recall"]

                    < -1e-12

                ).sum()),

            "F1_Below_Original_Count":

                int((

                    delta["Delta_F1"]

                    < -1e-12

                ).sum()),

            "Descriptive_Max_F1_Threshold":

                float(best["Threshold"]),

            "Descriptive_Max_F1":

                float(best["F1"])

        })

    return pd.DataFrame(rows)


# ==================================================
# 13. 繪圖共用設定
# ==================================================

def format_axis(ax, ylabel):

    ax.set_xlabel("Confidence Threshold")

    ax.set_ylabel(ylabel)

    ax.set_xlim(0.025, 0.975)

    ax.set_xticks([

        0.05, 0.15, 0.25,

        0.35, 0.45, 0.55,

        0.65, 0.75, 0.85, 0.95

    ])

    ax.axvline(

        BASE_CONF,

        color="#999999",

        linestyle="--",

        linewidth=1.1

    )

    ax.grid(

        True,

        alpha=0.20,

        linestyle="--"

    )

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)


def plot_group_lines(ax, df, metric):

    for group in GROUPS:

        sub = df[

            df["Group"] == group

        ].sort_values("Threshold")

        ax.plot(

            sub["Threshold"],

            sub[metric],

            label=SHORT[group],

            color=COLORS[group],

            linestyle=STYLES[group],

            marker=MARKERS[group],

            markersize=4,

            linewidth=1.8

        )


# ==================================================
# 14. 整體指標曲線
# ==================================================

def plot_metric(
    summary,
    metric,
    title,
    filename
):

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    plot_group_lines(
        ax, summary, metric
    )

    format_axis(
        ax, metric
    )

    ax.set_ylim(0, 1.03)

    ax.set_title(
        title,
        fontsize=16
    )

    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    save_fig(
        fig, filename
    )


# ==================================================
# 15. Precision-Recall 取捨
# ==================================================

def plot_precision_recall(summary):

    fig, ax = plt.subplots(
        figsize=(7.5, 6)
    )

    for group in GROUPS:

        sub = summary[

            summary["Group"] == group

        ].sort_values("Threshold")

        ax.plot(

            sub["Recall"],

            sub["Precision"],

            color=COLORS[group],

            linestyle=STYLES[group],

            marker=MARKERS[group],

            markersize=4,

            linewidth=1.8,

            label=SHORT[group]

        )

        base = sub[

            np.isclose(

                sub["Threshold"],

                BASE_CONF

            )

        ].iloc[0]

        ax.scatter(

            base["Recall"],

            base["Precision"],

            color=COLORS[group],

            edgecolor="black",

            s=80,

            zorder=5

        )

    ax.set_xlabel("Micro Recall")

    ax.set_ylabel("Micro Precision")

    ax.set_xlim(0, 1.03)

    ax.set_ylim(0, 1.03)

    ax.set_title(

        "不同辨識門檻之 Precision–Recall 取捨"

    )

    ax.grid(alpha=0.2)

    ax.legend(frameon=False)

    fig.tight_layout()

    save_fig(

        fig,

        "Fig04_Precision_Recall.png"

    )


# ==================================================
# 16. FP 與 FN 比較
# ==================================================

def plot_fp_fn(summary):

    fig, axes = plt.subplots(

        1, 2,

        figsize=(13, 5.5)

    )

    for ax, metric, title in zip(

        axes,

        ["FP", "FN"],

        ["誤檢數量", "漏檢數量"]

    ):

        plot_group_lines(
            ax, summary, metric
        )

        format_axis(
            ax, metric
        )

        ax.set_title(title)

        ax.legend(
            frameon=False,
            fontsize=10
        )

    fig.suptitle(

        "辨識門檻與誤檢、漏檢之取捨",

        fontsize=17

    )

    fig.tight_layout()

    save_fig(

        fig,

        "Fig05_FP_FN_Tradeoff.png"

    )


# ==================================================
# 17. 瑕疵尺寸 Recall
# ==================================================

def plot_size_recall(size_summary):

    fig, axes = plt.subplots(

        1, 3,

        figsize=(16, 5),

        sharey=True

    )

    for ax, size in zip(
        axes, SIZES
    ):

        sub = size_summary[

            size_summary["Size_Group"]

            == size

        ]

        n = int(

            sub["GT_Instances"].iloc[0]

        )

        plot_group_lines(
            ax, sub, "Recall"
        )

        format_axis(
            ax, "Recall"
        )

        ax.set_ylim(0, 1.03)

        ax.set_title(

            f"{size} (n={n})"

        )

        ax.tick_params(
            axis="x",
            labelrotation=45
        )

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    fig.legend(

        handles,

        labels,

        loc="lower center",

        ncol=4,

        frameon=False

    )

    fig.suptitle(

        "不同尺寸瑕疵之門檻敏感度",

        fontsize=17

    )

    fig.tight_layout(

        rect=[0, 0.09, 1, 0.94]

    )

    save_fig(

        fig,

        "Fig06_Size_Recall.png"

    )


# ==================================================
# 18. Recall 相對原始影像差異
# ==================================================

def plot_recall_difference(difference):

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    for group in GROUPS[1:]:

        sub = difference[

            difference["Group"] == group

        ].sort_values("Threshold")

        ax.plot(

            sub["Threshold"],

            sub["Delta_Recall"] * 100,

            color=COLORS[group],

            linestyle=STYLES[group],

            marker=MARKERS[group],

            markersize=4,

            linewidth=1.8,

            label=SHORT[group]

        )

    ax.axhline(

        0,

        color="black",

        linewidth=1

    )

    format_axis(

        ax,

        "Recall Difference (pp)"

    )

    ax.set_title(

        "各前處理相對原始影像之 Recall 差異"

    )

    ax.legend(frameon=False)

    fig.tight_layout()

    save_fig(

        fig,

        "Fig07_Recall_Difference.png"

    )


# ==================================================
# 19. 各瑕疵類別 Recall
# ==================================================

def plot_class_recall(class_summary):

    fig, axes = plt.subplots(

        2, 4,

        figsize=(16, 9),

        sharey=True

    )

    axes = axes.ravel()

    for i, cls in enumerate(CLASSES):

        ax = axes[i]

        sub = class_summary[

            class_summary["Class"] == cls

        ]

        n = int(

            sub["GT_Instances"].iloc[0]

        )

        plot_group_lines(

            ax, sub, "Recall"

        )

        format_axis(
            ax, "Recall"
        )

        ax.set_ylim(0, 1.03)

        ax.set_title(

            f"{cls} (n={n})"

            + (" *" if n < 30 else "")

        )

        ax.tick_params(

            axis="x",

            labelrotation=45,

            labelsize=9

        )

    axes[-1].axis("off")

    handles, labels = (

        axes[0].get_legend_handles_labels()

    )

    axes[-1].legend(

        handles,

        labels,

        loc="center",

        frameon=False

    )

    fig.suptitle(

        "各瑕疵類別之辨識門檻敏感度",

        fontsize=18

    )

    fig.text(

        0.5, 0.015,

        "* 樣本數少於 30，僅供描述性比較",

        ha="center",

        fontsize=11

    )

    fig.tight_layout(

        rect=[0, 0.04, 1, 0.94]

    )

    save_fig(

        fig,

        "Fig08_Class_Recall.png"

    )


# ==================================================
# 20. 主程式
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

    actual_hash = sha256_file(
        WEIGHTS
    )

    assert actual_hash == EXPECTED_HASH

    print("模型權重驗證通過")

    merged, ref_images, reference = (

        load_reference()

    )

    original_ids = {

        p.stem

        for p in get_paths("A_Original")

    }

    for group in GROUPS:

        assert {

            p.stem

            for p in get_paths(group)

        } == original_ids

    print("四組測試影像一致性驗證通過")

    print(f"Confidence 門檻：{THRESHOLDS}")

    print(

        f"實驗組合："

        f"{len(THRESHOLDS) * len(GROUPS)}"

    )

    model = YOLO(str(WEIGHTS))

    image_frames = []
    roi_frames = []
    prediction_checks = []

    # ----------------------------------------------
    # 20.1 推論與門檻驗證
    # ----------------------------------------------

    for group in GROUPS:

        print(

            f"\n========== {group} =========="

        )

        print("低門檻推論")

        low_cache = infer_group(

            model,

            group,

            LOW_CONF

        )

        print("基準門檻直接推論")

        direct_cache = infer_group(

            model,

            group,

            BASE_CONF

        )

        check = validate_prediction_cache(

            low_cache,

            direct_cache,

            group

        )

        prediction_checks.append(check)

        mismatch = check[

            ~check["Prediction_Set_Match"]

        ]

        capped = check[

            check["Low_Conf_MaxDet_Reached"]

        ]

        print(

            "預測框一致性："

            f"{check['Prediction_Set_Match'].sum()}"

            f"/{len(check)}"

        )

        print(

            "低門檻達到 max_det 上限影像："

            f"{len(capped)}"

        )

        if not mismatch.empty:

            print(

                mismatch.head(10).to_string(

                    index=False

                )

            )

            raise RuntimeError(

                f"{group} 低門檻篩選與"

                "直接推論不一致。"

                "停止分析，避免產生錯誤結果。"

            )

        if not capped.empty:

            print(

                "注意：部分影像達到 max_det 上限，"

                "低門檻結果可能受候選框截斷影響。"

            )

        print("開始 19 組門檻配對分析")

        image_df, roi_df = evaluate_thresholds(

            group,

            low_cache,

            reference[group]

        )

        image_frames.append(image_df)

        roi_frames.append(roi_df)

        print(

            f"影像資料：{len(image_df)} 筆"

        )

        print(

            f"ROI 資料：{len(roi_df)} 筆"

        )

        del low_cache, direct_cache

    # ----------------------------------------------
    # 20.2 合併資料
    # ----------------------------------------------

    print(

        "\n========== 合併實驗資料 =========="

    )

    image_df = pd.concat(

        image_frames,

        ignore_index=True

    )

    roi_df = pd.concat(

        roi_frames,

        ignore_index=True

    )

    prediction_checks = pd.concat(

        prediction_checks,

        ignore_index=True

    )

    assert len(image_df) == 33440

    assert len(roi_df) == 119244

    assert len(prediction_checks) == 1760

    assert not roi_df.duplicated([

        "Group",

        "Threshold",

        "Image_ID",

        "ROI_ID"

    ]).any()

    summary = summarize_overall(
        image_df
    )

    # ----------------------------------------------
    # 20.3 基準結果驗證
    # ----------------------------------------------

    print(

        "\n========== 基準一致性驗證 =========="

    )

    baseline_check = verify_baseline(

        summary,

        roi_df,

        image_df,

        merged,

        ref_images

    )

    print(

        baseline_check.to_string(

            index=False

        )

    )

    print("逐影像 1,760 筆驗證通過")

    print("逐瑕疵 6,276 筆驗證通過")

    # ----------------------------------------------
    # 20.4 分組摘要
    # ----------------------------------------------

    size_summary = summarize_roi(

        roi_df,

        "Size_Group"

    )

    class_summary = summarize_roi(

        roi_df,

        "Class"

    )

    difference = build_threshold_difference(

        summary

    )

    transitions = build_transition_summary(

        roi_df

    )

    robustness = summarize_robustness(

        summary,

        difference

    )

    # ----------------------------------------------
    # 20.5 輸出資料
    # ----------------------------------------------

    OUT.mkdir(parents=True)

    save_csv(

        image_df,

        "threshold_image_results.csv"

    )

    save_csv(

        roi_df,

        "threshold_roi_results.csv"

    )

    save_csv(

        summary,

        "threshold_overall_summary.csv"

    )

    save_csv(

        size_summary,

        "threshold_size_summary.csv"

    )

    save_csv(

        class_summary,

        "threshold_class_summary.csv"

    )

    save_csv(

        difference,

        "threshold_difference.csv"

    )

    save_csv(

        transitions,

        "threshold_transition_summary.csv"

    )

    save_csv(

        robustness,

        "threshold_robustness_summary.csv"

    )

    save_csv(

        baseline_check,

        "baseline_validation.csv"

    )

    save_csv(

        prediction_checks,

        "prediction_equivalence_check.csv"

    )

    # ----------------------------------------------
    # 20.6 繪製研究圖表
    # ----------------------------------------------

    print(

        "\n========== 輸出研究圖表 =========="

    )

    plot_metric(

        summary,

        "Recall",

        "辨識門檻與召回率之關係",

        "Fig01_Confidence_Recall.png"

    )

    plot_metric(

        summary,

        "Precision",

        "辨識門檻與精確率之關係",

        "Fig02_Confidence_Precision.png"

    )

    plot_metric(

        summary,

        "F1",

        "辨識門檻與 F1-score 之關係",

        "Fig03_Confidence_F1.png"

    )

    plot_precision_recall(summary)

    plot_fp_fn(summary)

    plot_size_recall(size_summary)

    plot_recall_difference(difference)

    plot_class_recall(class_summary)

    # ----------------------------------------------
    # 20.7 實驗設定紀錄
    # ----------------------------------------------

    metadata = {

        "model": str(WEIGHTS),

        "model_sha256": actual_hash,

        "groups": GROUPS,

        "thresholds": THRESHOLDS.tolist(),

        "low_inference_confidence": LOW_CONF,

        "baseline_confidence": BASE_CONF,

        "matching_iou": MATCH_IOU,

        "nms_iou": NMS_IOU,

        "imgsz": IMGSZ,

        "batch": BATCH,

        "device": DEVICE,

        "max_det": MAX_DET,

        "images_per_group": EXPECTED_IMAGES,

        "roi_per_group": EXPECTED_ROI,

        "evaluation_combinations": 76,

        "prediction_equivalence": "Passed",

        "baseline_validation": "Passed",

        "low_conf_maxdet_images": int(

            prediction_checks[

                "Low_Conf_MaxDet_Reached"

            ].sum()

        ),

        "metric_type": (

            "Fixed IoU micro-averaged "

            "object detection metrics"

        ),

        "hypotheses": [

            "H5: Original has better overall "

            "performance at most thresholds.",

            "H6: Lower confidence thresholds "

            "may recover missed defects but "

            "increase false positives.",

            "H7: Defect size groups may show "

            "different threshold sensitivity."

        ],

        "limitations": [

            "Exploratory analysis on the same "

            "test dataset.",

            "Maximum test F1 is descriptive "

            "and not an independently "

            "validated deployment threshold.",

            "Low-confidence prediction filtering "

            "verified against direct inference "

            "at confidence 0.25 only.",

            "Candidate truncation at max_det "

            "may affect low-threshold results.",

            "Threshold-grid averages are "

            "descriptive, not AP or mAP.",

            "Precision-Recall curves use fixed "

            "IoU matching and are not the "

            "Ultralytics AP calculation.",

            "Size and class comparisons are "

            "descriptive and may be confounded.",

            "Residual cross-split similarity "

            "not fully verified."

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

    # ----------------------------------------------
    # 20.8 顯示主要實驗結果
    # ----------------------------------------------

    print(

        "\n========== 主要門檻比較 =========="

    )

    selected = summary[

        summary["Threshold"].isin([

            0.05,

            0.10,

            0.15,

            0.25,

            0.50,

            0.75,

            0.90

        ])

    ]

    print(

        selected[[

            "Group",

            "Threshold",

            "TP",

            "FP",

            "FN",

            "Precision",

            "Recall",

            "F1"

        ]].round(5).to_string(index=False)

    )

    print(

        "\n========== 門檻穩健性摘要 =========="

    )

    print(

        robustness.round(5).to_string(

            index=False

        )

    )

    print(

        "\n========== 低門檻漏檢挽回 =========="

    )

    print(

        transitions[

            transitions["Threshold"].isin([

                0.05,

                0.10,

                0.15,

                0.25

            ])

        ].to_string(index=False)

    )

    print(

        "\n========== 小型瑕疵 Recall =========="

    )

    print(

        size_summary[

            (

                size_summary["Size_Group"]

                == "Small"

            )

            & (

                size_summary["Threshold"].isin([

                    0.05,

                    0.10,

                    0.15,

                    0.25,

                    0.50,

                    0.75

                ])

            )

        ][[

            "Group",

            "Threshold",

            "GT_Instances",

            "TP",

            "FN",

            "Recall"

        ]].round(5).to_string(index=False)

    )

    print(

        "\n========== 實驗完成 =========="

    )

    print("門檻數量：19")

    print("實驗組合：76")

    print(f"影像資料：{len(image_df)} 筆")

    print(f"ROI 資料：{len(roi_df)} 筆")

    print("基準驗證：全部通過")

    print(

        f"總運算時間："

        f"{(time.perf_counter()-start)/60:.2f}"

        " 分鐘"

    )

    print(f"輸出位置：{OUT}")


if __name__ == "__main__":

    main()
