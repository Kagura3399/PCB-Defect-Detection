"""
18 | 代表性瑕疵案例分析
PCB Defect Detection Research

研究目的：
1. 將 GLCM 紋理特徵與實際瑕疵影像連結
2. 比較四組影像前處理之辨識結果
3. 呈現新增漏檢、改善漏檢及穩定辨識案例
4. 使用明確篩選規則，降低主觀挑選偏差
"""

from pathlib import Path
import importlib
import json
import time

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from ultralytics import YOLO


# ==================================================
# 1. 基本設定
# ==================================================

ROOT = Path(__file__).resolve().parent

PREP = ROOT / "experiments_final"

SOURCE = (
    ROOT / "results" / "research_analysis"
    / "02_Detection"
)

OUT = (
    ROOT / "results" / "research_analysis"
    / "04_Cases"
)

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

CONF = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.70

IMGSZ = 640
BATCH = 8
DEVICE = "0"
MAX_DET = 300

EXPECTED_ROI = 1569
EXPECTED_IMAGES = 440

# 裁切區域向外擴張比例
PADDING_RATIO = 0.65
MIN_PADDING = 20

# 配對數值容許誤差
CONF_TOL = 1e-5
IOU_TOL = 1e-5

GT_COLOR = "#22B573"
PRED_COLOR = "#FF7043"
OTHER_COLOR = "#F2C94C"

plt.rcParams["font.family"] = [
    "DFKai-SB",
    "Microsoft JhengHei",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11


# ==================================================
# 2. 案例篩選規則
# ==================================================

CASE_SPECS = [

    {
        "Case_ID": "Case01",
        "Title": "Gaussian 新增漏檢",
        "Group": "B_Gaussian",
        "Transition": "TP_to_FN",
        "Features": [
            "Delta_Contrast",
            "Delta_Laplacian",
            "Delta_Sobel"
        ]
    },

    {
        "Case_ID": "Case02",
        "Title": "CLAHE 新增漏檢",
        "Group": "C_CLAHE",
        "Transition": "TP_to_FN",
        "Features": [
            "Delta_Homogeneity",
            "Delta_Entropy",
            "Delta_Energy"
        ]
    },

    {
        "Case_ID": "Case03",
        "Title": "Combined 小型瑕疵漏檢",
        "Group": "D_Combined",
        "Transition": "TP_to_FN",
        "Size_Group": "Small",
        "Features": [
            "Delta_Contrast",
            "Delta_Laplacian",
            "Delta_Entropy",
            "Relative_Area"
        ]
    },

    {
        "Case_ID": "Case04",
        "Title": "Combined 改善缺件辨識",
        "Group": "D_Combined",
        "Transition": "FN_to_TP",
        "Class": "lack_of_part",
        "Features": [
            "Delta_Contrast",
            "Delta_Homogeneity",
            "Delta_Laplacian"
        ]
    },

    {
        "Case_ID": "Case05",
        "Title": "四組穩定辨識對照",
        "Group": "A_Original",
        "Transition": "All_TP",
        "Features": [
            "Contrast",
            "Homogeneity",
            "Entropy",
            "Laplacian",
            "Relative_Area"
        ]
    }

]


# ==================================================
# 3. 共用函式
# ==================================================

def save_csv(df, filename):

    df.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )


def save_fig(fig, path):

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def read_image(path):

    # 支援 Windows 中文路徑
    data = np.fromfile(
        str(path),
        dtype=np.uint8
    )

    img = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    if img is None:
        raise RuntimeError(
            f"無法讀取影像：{path}"
        )

    return cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )


def image_paths(group):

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


def roi_key(row):

    return (
        str(row["Image_ID"]),
        int(row["ROI_ID"])
    )


def status_name(status):

    names = {
        "TP": "TP",
        "FN": "FN",
        "Wrong_Class": "Wrong class"
    }

    return names.get(
        status,
        str(status)
    )


def fmt(value, digits=3):

    if pd.isna(value):
        return "—"

    return f"{float(value):.{digits}f}"


# ==================================================
# 4. 代表性案例選擇
# ==================================================

def select_representative(
    candidates,
    features,
    used_images
):

    candidates = candidates.copy()

    if candidates.empty:
        raise RuntimeError(
            "找不到符合篩選條件的案例"
        )

    candidate_count = len(candidates)

    # 使用候選群體的中位數與 IQR
    # 進行穩健尺度標準化
    values = candidates[
        features
    ].astype(float)

    assert np.isfinite(
        values.to_numpy()
    ).all()

    medians = values.median()

    iqr = (
        values.quantile(0.75)
        - values.quantile(0.25)
    )

    valid_features = [
        f for f in features
        if iqr[f] > 1e-12
    ]

    if valid_features:

        standardized = (

            values[valid_features]

            - medians[valid_features]

        ) / iqr[valid_features]

        candidates["Selection_Score"] = (

            np.sqrt(

                (
                    standardized ** 2
                ).mean(axis=1)

            )

        )

    else:

        candidates["Selection_Score"] = 0.0

    # 優先選擇不同影像
    # 避免五個案例集中於同一張 PCB
    unused = candidates[
        ~candidates["Image_ID"].isin(
            used_images
        )
    ]

    if not unused.empty:

        pool = unused
        reused = False

    else:

        pool = candidates
        reused = True

    # 固定排序，確保結果可重現
    selected = pool.sort_values(

        [
            "Selection_Score",
            "Image_ID",
            "ROI_ID"
        ],

        kind="stable"

    ).iloc[0].copy()

    selected["Candidate_Count"] = (
        candidate_count
    )

    selected["Reused_Image"] = reused

    selected["Selection_Features"] = (
        ", ".join(valid_features)
    )

    return selected


def choose_cases(paired, merged):

    original = merged[
        merged["Group"] == "A_Original"
    ].copy()

    # 找出四組皆正確辨識的 ROI
    stable = merged.groupby(

        ["Image_ID", "ROI_ID"]

    )["Detected"].agg(
        ["sum", "count"]
    ).reset_index()

    stable = stable[
        (stable["sum"] == 4)
        & (stable["count"] == 4)
    ]

    stable_original = original.merge(

        stable[
            ["Image_ID", "ROI_ID"]
        ],

        on=["Image_ID", "ROI_ID"],

        validate="one_to_one"

    )

    cases = []
    used_images = set()

    for spec in CASE_SPECS:

        if spec["Transition"] == "All_TP":

            candidates = (
                stable_original.copy()
            )

        else:

            candidates = paired[

                (
                    paired["Group"]
                    == spec["Group"]
                )

                & (

                    paired["Transition"]
                    == spec["Transition"]

                )

            ].copy()

        if "Class" in spec:

            candidates = candidates[

                candidates["Class"]
                == spec["Class"]

            ]

        if "Size_Group" in spec:

            candidates = candidates[

                candidates["Size_Group"]
                == spec["Size_Group"]

            ]

        selected = select_representative(

            candidates,

            spec["Features"],

            used_images

        )

        image_id = str(
            selected["Image_ID"]
        )

        used_images.add(image_id)

        cases.append({

            "Case_ID": spec["Case_ID"],

            "Title": spec["Title"],

            "Target_Group": spec["Group"],

            "Target_Transition":
                spec["Transition"],

            "Image_ID": image_id,

            "ROI_ID": int(
                selected["ROI_ID"]
            ),

            "Class_ID": int(
                selected["Class_ID"]
            ),

            "Class": selected["Class"],

            "Size_Group":
                selected["Size_Group"],

            "Relative_Area": float(
                selected["Relative_Area"]
            ),

            "Candidate_Count": int(
                selected["Candidate_Count"]
            ),

            "Selection_Score": float(
                selected["Selection_Score"]
            ),

            "Selection_Features":
                selected["Selection_Features"],

            "Reused_Image": bool(
                selected["Reused_Image"]
            )

        })

    return pd.DataFrame(cases)


# ==================================================
# 5. 重現原始推論批次
# ==================================================

def infer_selected_images(
    model,
    group,
    selected_ids
):

    paths = image_paths(group)

    lookup = {
        p.stem: p for p in paths
    }

    assert selected_ids.issubset(
        set(lookup)
    )

    cache = {}

    # 保留原始批次的影像組成及排序
    # 避免單張推論造成 padding 差異
    for start in range(
        0, len(paths), BATCH
    ):

        chunk = paths[
            start:start + BATCH
        ]

        if not any(
            p.stem in selected_ids
            for p in chunk
        ):
            continue

        results = model.predict(

            source=[
                str(p) for p in chunk
            ],

            batch=BATCH,

            imgsz=IMGSZ,

            conf=CONF,

            iou=NMS_IOU,

            max_det=MAX_DET,

            augment=False,

            device=DEVICE,

            verbose=False,

            save=False

        )

        assert len(results) == len(chunk)

        for path, res in zip(
            chunk, results
        ):

            assert (
                Path(res.path).stem
                == path.stem
            )

            if path.stem not in selected_ids:
                continue

            h, w = res.orig_shape

            label = (
                PREP / group / "labels"
                / f"{path.stem}.txt"
            )

            gt = old.read_gt(
                label, w, h
            )

            pred = np.empty(
                (0, 6),
                dtype=np.float32
            )

            if (
                res.boxes is not None
                and len(res.boxes)
            ):

                pred = np.column_stack([

                    res.boxes.cls.cpu().numpy(),

                    res.boxes.xyxy.cpu().numpy(),

                    res.boxes.conf.cpu().numpy()

                ]).astype(np.float32)

            tp, wrong, missed, extra = (

                old.associate(
                    gt,
                    pred,
                    MATCH_IOU
                )

            )

            matches = {

                int(gi): (
                    "TP",
                    int(pi),
                    float(iou)
                )

                for gi, pi, iou in tp

            }

            matches.update({

                int(gi): (
                    "Wrong_Class",
                    int(pi),
                    float(iou)
                )

                for gi, pi, iou in wrong

            })

            cache[path.stem] = {

                "path": path,

                "gt": gt,

                "pred": pred,

                "matches": matches,

                "height": h,

                "width": w

            }

    assert set(cache) == selected_ids

    return cache


# ==================================================
# 6. 驗證案例與原始結果
# ==================================================

def verify_case(
    case,
    merged,
    inference
):

    image_id = case["Image_ID"]
    roi_id = int(case["ROI_ID"])

    rows = merged[

        (
            merged["Image_ID"]
            == image_id
        )

        & (

            merged["ROI_ID"]
            == roi_id

        )

    ].copy()

    assert len(rows) == 4

    rows = rows.set_index(
        "Group"
    ).loc[GROUPS].reset_index()

    output = []

    for _, row in rows.iterrows():

        group = row["Group"]

        info = inference[
            group
        ][image_id]

        gt = info["gt"]
        pred = info["pred"]

        gi = int(row["GT_Index"])

        assert 0 <= gi < len(gt)

        gt_box = gt[gi, 1:5]

        roi_box = row[

            ["X1", "Y1", "X2", "Y2"]

        ].to_numpy(dtype=float)

        assert (

            int(gt[gi, 0])

            == int(row["Class_ID"])

        )

        assert np.max(

            np.abs(gt_box - roi_box)

        ) <= 2.0

        status, pi, overlap = (

            info["matches"].get(

                gi,

                ("FN", None, np.nan)

            )

        )

        assert status == row["Status"], (

            f"辨識狀態不一致："

            f"{case['Case_ID']}/{group}"

        )

        record = row.to_dict()

        record["Case_ID"] = case["Case_ID"]

        record["Case_Title"] = case["Title"]

        record["GT_X1"] = float(gt_box[0])
        record["GT_Y1"] = float(gt_box[1])
        record["GT_X2"] = float(gt_box[2])
        record["GT_Y2"] = float(gt_box[3])

        record["Pred_X1"] = np.nan
        record["Pred_Y1"] = np.nan
        record["Pred_X2"] = np.nan
        record["Pred_Y2"] = np.nan

        if pi is not None:

            p = pred[pi]

            confidence = float(p[5])

            assert np.isclose(

                confidence,

                row["Confidence"],

                atol=CONF_TOL,

                rtol=0

            ), (
                f"Confidence 不一致："
                f"{case['Case_ID']}/{group}"
            )

            assert np.isclose(

                overlap,

                row["Matched_IoU"],

                atol=IOU_TOL,

                rtol=0

            ), (
                f"IoU 不一致："
                f"{case['Case_ID']}/{group}"
            )

            record["Pred_X1"] = float(p[1])
            record["Pred_Y1"] = float(p[2])
            record["Pred_X2"] = float(p[3])
            record["Pred_Y2"] = float(p[4])

        record["Verified"] = True

        output.append(record)

    return pd.DataFrame(output)


# ==================================================
# 7. 建立固定裁切區域
# ==================================================

def crop_bounds(row, width, height):

    x1 = float(row["GT_X1"])
    y1 = float(row["GT_Y1"])
    x2 = float(row["GT_X2"])
    y2 = float(row["GT_Y2"])

    box_w = x2 - x1
    box_h = y2 - y1

    padding = max(

        MIN_PADDING,

        max(box_w, box_h)
        * PADDING_RATIO

    )

    left = max(
        0,
        int(np.floor(x1 - padding))
    )

    top = max(
        0,
        int(np.floor(y1 - padding))
    )

    right = min(
        width,
        int(np.ceil(x2 + padding))
    )

    bottom = min(
        height,
        int(np.ceil(y2 + padding))
    )

    assert right > left
    assert bottom > top

    return left, top, right, bottom


def draw_box(
    ax,
    box,
    color,
    offset=(0, 0),
    linestyle="-",
    linewidth=2
):

    x1, y1, x2, y2 = box

    ox, oy = offset

    rect = Rectangle(

        (x1 - ox, y1 - oy),

        x2 - x1,

        y2 - y1,

        fill=False,

        edgecolor=color,

        linewidth=linewidth,

        linestyle=linestyle

    )

    ax.add_patch(rect)


# ==================================================
# 8. 案例影像比較圖
# ==================================================

def plot_case(
    case,
    detail,
    inference,
    folder
):

    image_id = case["Image_ID"]

    detail = detail.set_index(
        "Group"
    ).loc[GROUPS]

    ref = detail.loc[
        "A_Original"
    ]

    original_info = inference[
        "A_Original"
    ][image_id]

    h = original_info["height"]
    w = original_info["width"]

    bounds = crop_bounds(
        ref, w, h
    )

    left, top, right, bottom = bounds

    fig = plt.figure(
        figsize=(16, 11)
    )

    grid = fig.add_gridspec(

        3, 4,

        height_ratios=[
            1.0,
            1.1,
            0.95
        ],

        hspace=0.30,

        wspace=0.12

    )

    fig.suptitle(

        f"{case['Case_ID']} | "
        f"{case['Title']}\n"

        f"Image: {image_id}  |  "

        f"ROI: {case['ROI_ID']}  |  "

        f"Class: {case['Class']}  |  "

        f"Size: {case['Size_Group']}",

        fontsize=17,

        y=0.98

    )

    for i, group in enumerate(GROUPS):

        row = detail.loc[group]

        info = inference[
            group
        ][image_id]

        img = read_image(
            info["path"]
        )

        assert img.shape[:2] == (h, w)

        gt_box = row[

            [
                "GT_X1",
                "GT_Y1",
                "GT_X2",
                "GT_Y2"
            ]

        ].to_numpy(dtype=float)

        pred_box = row[

            [
                "Pred_X1",
                "Pred_Y1",
                "Pred_X2",
                "Pred_Y2"
            ]

        ].to_numpy(dtype=float)

        has_match = np.isfinite(
            pred_box
        ).all()

        # ------------------------------------------
        # 第一列：完整 PCB 影像
        # ------------------------------------------

        ax = fig.add_subplot(
            grid[0, i]
        )

        ax.imshow(img)

        draw_box(

            ax,

            gt_box,

            GT_COLOR,

            linestyle="--"

        )

        if has_match:

            draw_box(

                ax,

                pred_box,

                PRED_COLOR

            )

        # 標示下方放大區域
        draw_box(

            ax,

            bounds,

            "#FFFFFF",

            linestyle=":",

            linewidth=1.2

        )

        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)

        ax.set_title(
            SHORT[i],
            fontsize=15
        )

        ax.axis("off")

        # ------------------------------------------
        # 第二列：相同位置局部放大
        # ------------------------------------------

        ax = fig.add_subplot(
            grid[1, i]
        )

        crop = img[
            top:bottom,
            left:right
        ]

        ax.imshow(
            crop,
            interpolation="nearest"
        )

        # 顯示與裁切區域相交的其他預測框
        target_pi = info[
            "matches"
        ].get(

            int(row["GT_Index"]),

            (None, None, None)

        )[1]

        for pi, p in enumerate(
            info["pred"]
        ):

            if pi == target_pi:
                continue

            px1, py1, px2, py2 = p[1:5]

            intersects = (

                px2 > left

                and px1 < right

                and py2 > top

                and py1 < bottom

            )

            if intersects:

                draw_box(

                    ax,

                    p[1:5],

                    OTHER_COLOR,

                    offset=(left, top),

                    linestyle=":",

                    linewidth=1.1

                )

        draw_box(

            ax,

            gt_box,

            GT_COLOR,

            offset=(left, top),

            linestyle="--"

        )

        if has_match:

            draw_box(

                ax,

                pred_box,

                PRED_COLOR,

                offset=(left, top)

            )

        ax.set_xlim(
            0, right - left
        )

        ax.set_ylim(
            bottom - top, 0
        )

        status = status_name(
            row["Status"]
        )

        title_color = (

            "#207A45"

            if row["Status"] == "TP"

            else "#B03030"

        )

        ax.set_title(

            f"{status} | "

            f"Conf: {fmt(row['Confidence'])} | "

            f"IoU: {fmt(row['Matched_IoU'])}",

            color=title_color,

            fontsize=11

        )

        ax.axis("off")

    # ----------------------------------------------
    # 第三列：特徵數據比較表
    # ----------------------------------------------

    ax = fig.add_subplot(
        grid[2, :]
    )

    ax.axis("off")

    metrics = [

        ("Status", "Detection status", None),

        ("Confidence", "Confidence", 4),

        ("Matched_IoU", "IoU", 4),

        ("Contrast", "Contrast", 3),

        ("Dissimilarity", "Dissimilarity", 3),

        ("Homogeneity", "Homogeneity", 4),

        ("Energy", "Energy", 4),

        ("Correlation", "Correlation", 4),

        ("Entropy", "Entropy", 3),

        ("Sobel", "Sobel", 2),

        ("Laplacian", "Laplacian", 2)

    ]

    cells = []

    for col, label, digits in metrics:

        values = []

        for group in GROUPS:

            value = detail.loc[
                group, col
            ]

            if digits is None:

                values.append(
                    status_name(value)
                )

            else:

                values.append(
                    fmt(value, digits)
                )

        cells.append(
            [label] + values
        )

    table = ax.table(

        cellText=cells,

        colLabels=[
            "Metric"
        ] + SHORT,

        cellLoc="center",

        colLoc="center",

        loc="center",

        bbox=[0.05, 0.02, 0.90, 0.98]

    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for (r, c), cell in (
        table.get_celld().items()
    ):

        cell.set_edgecolor("#B0B0B0")
        cell.set_linewidth(0.45)

        if r == 0:

            cell.set_facecolor("#E5E5E5")

            cell.set_text_props(
                weight="bold"
            )

        elif r == 1 and c > 0:

            status = detail.loc[
                GROUPS[c - 1],
                "Status"
            ]

            cell.set_text_props(

                color=(

                    "#207A45"

                    if status == "TP"

                    else "#B03030"

                ),

                weight="bold"

            )

        elif r % 2 == 0:

            cell.set_facecolor("#F7F7F7")

    handles = [

        Line2D(

            [0], [0],

            color=GT_COLOR,

            linestyle="--",

            linewidth=2,

            label="Ground Truth"

        ),

        Line2D(

            [0], [0],

            color=PRED_COLOR,

            linewidth=2,

            label="Matched Prediction"

        ),

        Line2D(

            [0], [0],

            color=OTHER_COLOR,

            linestyle=":",

            linewidth=2,

            label="Other Predictions"

        )

    ]

    fig.legend(

        handles=handles,

        loc="lower center",

        ncol=3,

        bbox_to_anchor=(0.5, 0.005),

        frameon=False

    )

    fig.subplots_adjust(

        top=0.89,

        bottom=0.065

    )

    save_fig(

        fig,

        folder / f"{case['Case_ID']}_Comparison.png"

    )

    return bounds


# ==================================================
# 9. 純 ROI 紋理比較圖
# ==================================================

def plot_texture_crop(
    case,
    detail,
    inference,
    folder
):

    image_id = case["Image_ID"]

    detail = detail.set_index(
        "Group"
    ).loc[GROUPS]

    ref = detail.loc[
        "A_Original"
    ]

    # 使用第 15 階段的原始 ROI 整數座標
    x1 = int(ref["X1"])
    y1 = int(ref["Y1"])
    x2 = int(ref["X2"])
    y2 = int(ref["Y2"])

    fig, axes = plt.subplots(

        2, 4,

        figsize=(13, 7)

    )

    fig.suptitle(

        f"{case['Case_ID']} | "

        f"ROI 紋理與邊緣響應比較",

        fontsize=17

    )

    for i, group in enumerate(GROUPS):

        info = inference[
            group
        ][image_id]

        img = read_image(
            info["path"]
        )

        roi = img[
            y1:y2,
            x1:x2
        ]

        assert roi.size > 0

        gray = cv2.cvtColor(

            roi,

            cv2.COLOR_RGB2GRAY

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

        edge = np.sqrt(
            gx ** 2 + gy ** 2
        )

        if i == 0:
            edge_maps = []
            gray_maps = []

        gray_maps.append(gray)
        edge_maps.append(edge)

    # 四組使用相同邊緣顯示尺度
    vmax = max(

        1.0,

        max(
            float(e.max())
            for e in edge_maps
        )

    )

    for i, group in enumerate(GROUPS):

        row = detail.loc[group]

        axes[0, i].imshow(

            gray_maps[i],

            cmap="gray",

            vmin=0,

            vmax=255,

            interpolation="nearest"

        )

        axes[0, i].set_title(

            f"{SHORT[i]}\n"

            f"Contrast: "

            f"{row['Contrast']:.2f}"

        )

        axes[0, i].axis("off")

        axes[1, i].imshow(

            edge_maps[i],

            cmap="gray",

            vmin=0,

            vmax=vmax,

            interpolation="nearest"

        )

        axes[1, i].set_title(

            f"Sobel: {row['Sobel']:.2f}\n"

            f"Laplacian: "

            f"{row['Laplacian']:.2f}",

            fontsize=11

        )

        axes[1, i].axis("off")

    fig.text(

        0.015, 0.72,

        "Grayscale ROI",

        rotation=90,

        va="center",

        fontsize=11

    )

    fig.text(

        0.015, 0.30,

        "Sobel Magnitude",

        rotation=90,

        va="center",

        fontsize=11

    )

    fig.tight_layout(

        rect=[0.04, 0.02, 1, 0.93]

    )

    save_fig(

        fig,

        folder / f"{case['Case_ID']}_Texture.png"

    )


# ==================================================
# 10. 五個案例總覽
# ==================================================

def plot_overview(
    cases,
    all_details,
    inference
):

    fig, axes = plt.subplots(

        len(cases), 4,

        figsize=(14, 16),

        squeeze=False

    )

    fig.suptitle(

        "PCB 瑕疵代表性案例總覽",

        fontsize=20,

        y=0.98

    )

    for r, (_, case) in enumerate(
        cases.iterrows()
    ):

        detail = all_details[

            all_details["Case_ID"]

            == case["Case_ID"]

        ].set_index("Group")

        ref = detail.loc[
            "A_Original"
        ]

        info = inference[
            "A_Original"
        ][case["Image_ID"]]

        left, top, right, bottom = (

            crop_bounds(

                ref,

                info["width"],

                info["height"]

            )

        )

        for c, group in enumerate(GROUPS):

            ax = axes[r, c]

            row = detail.loc[group]

            info = inference[
                group
            ][case["Image_ID"]]

            img = read_image(
                info["path"]
            )

            ax.imshow(

                img[
                    top:bottom,
                    left:right
                ],

                interpolation="nearest"

            )

            gt_box = row[

                [
                    "GT_X1",
                    "GT_Y1",
                    "GT_X2",
                    "GT_Y2"
                ]

            ].to_numpy(dtype=float)

            pred_box = row[

                [
                    "Pred_X1",
                    "Pred_Y1",
                    "Pred_X2",
                    "Pred_Y2"
                ]

            ].to_numpy(dtype=float)

            draw_box(

                ax,

                gt_box,

                GT_COLOR,

                offset=(left, top),

                linestyle="--"

            )

            if np.isfinite(
                pred_box
            ).all():

                draw_box(

                    ax,

                    pred_box,

                    PRED_COLOR,

                    offset=(left, top)

                )

            ax.set_xlim(
                0, right - left
            )

            ax.set_ylim(
                bottom - top, 0
            )

            status = status_name(
                row["Status"]
            )

            ax.set_title(

                f"{SHORT[c]} | {status}\n"

                f"Conf: {fmt(row['Confidence'])}  "

                f"IoU: {fmt(row['Matched_IoU'])}",

                fontsize=10,

                color=(

                    "#207A45"

                    if row["Status"] == "TP"

                    else "#B03030"

                )

            )

            ax.set_xticks([])
            ax.set_yticks([])

            if c == 0:

                ax.set_ylabel(

                    f"{case['Case_ID']}\n"

                    f"{case['Title']}\n"

                    f"{case['Class']}",

                    fontsize=11

                )

    fig.tight_layout(

        rect=[0.02, 0.02, 1, 0.95]

    )

    save_fig(

        fig,

        OUT / "Fig01_All_Cases_Overview.png"

    )


# ==================================================
# 11. 主程式
# ==================================================

def main():

    start = time.perf_counter()

    if OUT.exists():

        raise FileExistsError(

            f"輸出資料夾已存在，"

            f"請先備份或重新命名：{OUT}"

        )

    print(
        "\n========== 資料檢查 =========="
    )

    paired = pd.read_csv(

        SOURCE / "paired_feature_detection.csv"

    )

    merged = pd.read_csv(

        SOURCE / "texture_detection_merged.csv"

    )

    assert len(paired) == 4707
    assert len(merged) == 6276

    assert not merged.duplicated([

        "Group",

        "Image_ID",

        "ROI_ID"

    ]).any()

    assert not paired.duplicated([

        "Group",

        "Image_ID",

        "ROI_ID"

    ]).any()

    assert set(
        merged["Group"]
    ) == set(GROUPS)

    assert (

        merged.groupby("Group").size()

        == EXPECTED_ROI

    ).all()

    actual_hash = old.digest(
        WEIGHTS
    )

    assert actual_hash == EXPECTED_HASH

    print("模型權重驗證通過")
    print("逐瑕疵配對資料驗證通過")

    # ----------------------------------------------
    # 11.1 選擇五個案例
    # ----------------------------------------------

    print(
        "\n========== 代表性案例篩選 =========="
    )

    cases = choose_cases(
        paired, merged
    )

    print(

        cases[[

            "Case_ID",

            "Title",

            "Image_ID",

            "ROI_ID",

            "Class",

            "Size_Group",

            "Candidate_Count",

            "Selection_Score"

        ]].round(5).to_string(index=False)

    )

    selected_ids = set(
        cases["Image_ID"]
    )

    print(

        f"\n選出 {len(cases)} 個案例，"

        f"來自 {len(selected_ids)} 張影像"

    )

    # ----------------------------------------------
    # 11.2 重新取得預測框
    # ----------------------------------------------

    print(
        "\n========== 取得實際預測框 =========="
    )

    model = YOLO(str(WEIGHTS))

    inference = {}

    for group in GROUPS:

        print(f"正在處理 {group} ...")

        inference[group] = (

            infer_selected_images(

                model,

                group,

                selected_ids

            )

        )

        print(

            f"{group}："

            f"{len(inference[group])} 張"

        )

    # ----------------------------------------------
    # 11.3 驗證與第 16 階段一致
    # ----------------------------------------------

    print(
        "\n========== 案例一致性驗證 =========="
    )

    detail_frames = []

    for _, case in cases.iterrows():

        detail = verify_case(

            case,

            merged,

            inference

        )

        detail_frames.append(detail)

        print(

            f"{case['Case_ID']}："

            f"四組辨識結果驗證通過"

        )

    all_details = pd.concat(

        detail_frames,

        ignore_index=True

    )

    assert len(all_details) == 20

    assert all_details[
        "Verified"
    ].all()

    # 驗證完成後才建立輸出資料夾
    OUT.mkdir(parents=True)

    save_csv(

        cases,

        "selected_cases.csv"

    )

    save_csv(

        all_details,

        "case_metrics.csv"

    )

    # ----------------------------------------------
    # 11.4 逐案例輸出圖表
    # ----------------------------------------------

    print(
        "\n========== 輸出案例圖表 =========="
    )

    for _, case in cases.iterrows():

        folder = OUT / case["Case_ID"]

        folder.mkdir()

        detail = all_details[

            all_details["Case_ID"]

            == case["Case_ID"]

        ].copy()

        bounds = plot_case(

            case,

            detail,

            inference,

            folder

        )

        plot_texture_crop(

            case,

            detail,

            inference,

            folder

        )

        detail.to_csv(

            folder / "metrics.csv",

            index=False,

            encoding="utf-8-sig"

        )

        # 儲存實際局部影像
        left, top, right, bottom = bounds

        for group in GROUPS:

            info = inference[
                group
            ][case["Image_ID"]]

            img = read_image(
                info["path"]
            )

            crop = img[

                top:bottom,

                left:right

            ]

            plt.imsave(

                folder / f"{group}_Crop.png",

                crop

            )

        print(

            f"{case['Case_ID']} 圖表輸出完成"

        )

    # ----------------------------------------------
    # 11.5 案例總覽
    # ----------------------------------------------

    plot_overview(

        cases,

        all_details,

        inference

    )

    # ----------------------------------------------
    # 11.6 案例特徵變化量
    # ----------------------------------------------

    base = all_details[

        all_details["Group"]

        == "A_Original"

    ][

        ["Case_ID"] + FEATURES

    ]

    changes = all_details.merge(

        base,

        on="Case_ID",

        suffixes=("", "_Original"),

        validate="many_to_one"

    )

    for feature in FEATURES:

        changes[f"Delta_{feature}"] = (

            changes[feature]

            - changes[f"{feature}_Original"]

        )

    save_csv(

        changes,

        "case_feature_changes.csv"

    )

    # ----------------------------------------------
    # 11.7 儲存實驗設定
    # ----------------------------------------------

    metadata = {

        "model": str(WEIGHTS),

        "model_sha256": actual_hash,

        "confidence": CONF,

        "matching_iou": MATCH_IOU,

        "nms_iou": NMS_IOU,

        "imgsz": IMGSZ,

        "batch": BATCH,

        "device": DEVICE,

        "max_det": MAX_DET,

        "case_count": len(cases),

        "selection_method": (

            "Minimum RMS distance from candidate "

            "feature medians after IQR scaling"

        ),

        "selection_rules": CASE_SPECS,

        "image_reuse_policy": (

            "Prefer distinct images; "

            "reuse only when unavoidable"

        ),

        "prediction_batch_policy": (

            "Preserve original sorted image "

            "batch composition"

        ),

        "confidence_tolerance": CONF_TOL,

        "iou_tolerance": IOU_TOL,

        "crop_padding_ratio": PADDING_RATIO,

        "verification": "Passed",

        "limitations": [

            "Illustrative post-hoc case analysis",

            "Not a random population sample",

            "Case selection depends on chosen features",

            "Does not establish causal mechanisms",

            "Fixed model inference-stage preprocessing",

            "Residual cross-split similarity "

            "not fully verified"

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
    # 11.8 顯示最終結果
    # ----------------------------------------------

    print(
        "\n========== 案例辨識結果 =========="
    )

    print(

        all_details[[

            "Case_ID",

            "Group",

            "Class",

            "Status",

            "Confidence",

            "Matched_IoU",

            "Contrast",

            "Homogeneity",

            "Entropy",

            "Laplacian"

        ]].round(4).to_string(index=False)

    )

    print(
        "\n========== 案例分析完成 =========="
    )

    print(f"案例數量：{len(cases)}")

    print(

        f"四組案例資料："

        f"{len(all_details)} 筆"

    )

    print(

        "原始辨識結果驗證：全部通過"

    )

    print(

        f"總運算時間："

        f"{(time.perf_counter() - start) / 60:.2f} 分鐘"

    )

    print(f"輸出位置：{OUT}")


if __name__ == "__main__":

    main()
