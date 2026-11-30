
# -*- coding: utf-8 -*-
"""
16 | 瑕疵尺寸與逐瑕疵辨識分析
PCB Defect Detection Research

研究目的：
1. 分析瑕疵尺寸與辨識召回率的關係
2. 比較影像前處理前後的辨識狀態
3. 整合 GLCM、Sobel、Laplacian 與 YOLO 辨識結果
4. 分析 Confidence 與 IoU 變化
5. 驗證與原始錯誤分析結果的一致性

固定模型、固定測試資料、固定辨識門檻
"""

from pathlib import Path
import importlib
import time
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment


# ==================================================
# 1. 基本設定
# ==================================================

# 沿用原本錯誤分析程式
old = importlib.import_module("10b_error_analysis_final")

ROOT = Path(__file__).resolve().parent

PREP = ROOT / "experiments_final"

WEIGHTS = (
    ROOT / "results"
    / "PCB_YOLO26s_Final_Exploratory"
    / "weights"
    / "best.pt"
)

TEXTURE = (
    ROOT / "results"
    / "research_analysis"
    / "01_Texture"
    / "roi_texture.csv"
)

GLOBAL_TEXTURE = (
    ROOT / "results"
    / "research_analysis"
    / "01_Texture"
    / "global_texture.csv"
)

OUT = (
    ROOT / "results"
    / "research_analysis"
    / "02_Detection"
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

KEYS = [
    "Group",
    "Image_ID",
    "ROI_ID"
]

CONF = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.70

BATCH = 8
DEVICE = "0"
IMGSZ = 640
MAX_DET = 300

EXPECTED_IMAGES = 440
EXPECTED_ROI = 1569

EXPECTED_HASH = (
    "dfa1c2dbe8c2ccc81fc441d91b5ec68a20"
    "bd7206959df598a9a8eb57ac816524"
)

# 圖表格式
plt.rcParams["font.family"] = [
    "DFKai-SB",
    "Microsoft JhengHei",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

COLORS = [
    "0.2",
    "0.4",
    "0.6",
    "0.8"
]


# ==================================================
# 2. 共用函式
# ==================================================

def save_csv(df, filename):

    df.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def get_image_paths(group):

    image_dir = PREP / group / "images"

    if not image_dir.exists():

        raise FileNotFoundError(image_dir)

    paths = sorted([
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in old.EXTS
    ])

    return paths


# ==================================================
# 3. 主程式
# ==================================================

def main():

    start_time = time.perf_counter()

    # 避免覆蓋原始實驗結果
    if OUT.exists():

        raise FileExistsError(
            f"輸出資料夾已存在，請先備份或重新命名：{OUT}"
        )

    print("\n========== 實驗資料檢查 ==========")

    if not WEIGHTS.exists():

        raise FileNotFoundError(WEIGHTS)

    if not TEXTURE.exists():

        raise FileNotFoundError(TEXTURE)

    # ----------------------------------------------
    # 3.1 讀取 ROI 紋理資料
    # ----------------------------------------------

    texture = pd.read_csv(TEXTURE)

    assert len(texture) == EXPECTED_ROI * 4, \
        "ROI 資料總筆數不正確"

    assert not texture.duplicated(KEYS).any(), \
        "ROI 資料存在重複識別編號"

    assert not texture[FEATURES].isna().any().any(), \
        "ROI 紋理特徵存在缺失值"

    original = texture[
        texture["Group"] == "A_Original"
    ].copy()

    assert len(original) == EXPECTED_ROI

    roi_ids = set(original["Image_ID"])

    # ----------------------------------------------
    # 3.2 建立完整測試影像清單
    # 修正無瑕疵標註影像造成的 AssertionError
    # ----------------------------------------------

    original_paths = get_image_paths("A_Original")

    global_ids = {
        p.stem for p in original_paths
    }

    assert len(original_paths) == EXPECTED_IMAGES

    assert len(global_ids) == EXPECTED_IMAGES

    # 如果全圖特徵 CSV 存在，進行額外核對
    if GLOBAL_TEXTURE.exists():

        global_texture = pd.read_csv(GLOBAL_TEXTURE)

        for group in GROUPS:

            group_global = global_texture[
                global_texture["Group"] == group
            ]

            assert len(group_global) == EXPECTED_IMAGES

            assert set(
                group_global["Image_ID"]
            ) == global_ids, (
                f"{group} 全圖特徵與影像檔名不一致"
            )

        print("全圖紋理資料配對檢查通過")

    else:

        print(
            "未找到 global_texture.csv，"
            "改用 A_Original 完整影像清單驗證"
        )

    assert roi_ids.issubset(global_ids), \
        "ROI 資料包含不存在的影像"

    negative_ids = global_ids - roi_ids

    print(f"全部測試影像：{len(global_ids)}")
    print(f"含 ROI 影像：{len(roi_ids)}")
    print(f"無 ROI 影像：{len(negative_ids)}")
    print(f"每組瑕疵數量：{len(original)}")

    # 驗證沒有 ROI 的影像確實沒有 GT 標註
    for image_id in negative_ids:

        label_path = (
            PREP / "A_Original"
            / "labels"
            / f"{image_id}.txt"
        )

        assert label_path.exists(), (
            f"缺少標註檔案：{label_path}"
        )

        assert not label_path.read_text(
            encoding="utf-8-sig"
        ).strip(), (
            f"{image_id} 存在標註但未出現在 ROI 資料"
        )

    print("無瑕疵標註影像檢查通過")

    # ----------------------------------------------
    # 3.3 模型權重驗證
    # ----------------------------------------------

    actual_hash = old.digest(WEIGHTS)

    assert actual_hash == EXPECTED_HASH, \
        "模型權重與原實驗不一致"

    print("模型權重 SHA256 檢查通過")

    # ----------------------------------------------
    # 3.4 四組 ROI 配對檢查
    # ----------------------------------------------

    check_cols = [
        "Image_ID",
        "ROI_ID",
        "Class_ID",
        "X1",
        "Y1",
        "X2",
        "Y2",
        "ROI_Width",
        "ROI_Height",
        "ROI_Area",
        "Relative_Area"
    ]

    ref = original[check_cols].sort_values(
        ["Image_ID", "ROI_ID"]
    ).reset_index(drop=True)

    for group in GROUPS:

        check = texture.loc[
            texture["Group"] == group,
            check_cols
        ].sort_values(
            ["Image_ID", "ROI_ID"]
        ).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            ref,
            check
        )

    print("四組 ROI 配對檢查通過")

    # ----------------------------------------------
    # 3.5 建立 ROI 查詢索引
    # ----------------------------------------------

    texture_index = {

        (group, image_id): sub.reset_index(drop=True)

        for (group, image_id), sub in texture.groupby(
            ["Group", "Image_ID"]
        )

    }

    model = YOLO(str(WEIGHTS))

    records = []
    image_records = []


    # ==================================================
    # 4. 四組影像 YOLO 推論
    # ==================================================

    for group in GROUPS:

        print(f"\n========== {group} ==========")

        paths = get_image_paths(group)

        assert len(paths) == EXPECTED_IMAGES

        current_ids = {
            p.stem for p in paths
        }

        assert len(current_ids) == EXPECTED_IMAGES

        # 使用完整影像清單進行驗證
        assert current_ids == global_ids, (
            f"{group} 影像配對失敗："
            f"缺少 {len(global_ids - current_ids)} 張，"
            f"多出 {len(current_ids - global_ids)} 張"
        )

        for start in range(
            0,
            len(paths),
            BATCH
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
                conf=CONF,
                iou=NMS_IOU,
                max_det=MAX_DET,
                augment=False,
                device=DEVICE,
                verbose=False,
                save=False

            )

            assert len(results) == len(chunk)

            for path, res in zip(chunk, results):

                assert Path(res.path).stem == path.stem

                image_id = path.stem

                h, w = res.orig_shape

                label_path = (
                    PREP / group
                    / "labels"
                    / f"{image_id}.txt"
                )

                ref_label = (
                    PREP / "A_Original"
                    / "labels"
                    / f"{image_id}.txt"
                )

                assert label_path.exists()

                assert ref_label.exists()

                # 確認四組標註完全相同
                assert (
                    label_path.read_bytes()
                    == ref_label.read_bytes()
                ), (
                    f"標註不一致：{group}/{image_id}"
                )

                # 讀取 Ground Truth
                gt = old.read_gt(
                    label_path,
                    w,
                    h
                )

                # 預測資料格式：
                # Class_ID, X1, Y1, X2, Y2, Confidence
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

                # 沿用原始 IoU 配對方式
                tp, wrong, missed, extra = old.associate(
                    gt,
                    pred,
                    MATCH_IOU
                )

                # --------------------------------------
                # 4.1 逐影像錯誤統計
                # 包含無瑕疵標註影像
                # --------------------------------------

                image_records.append({

                    "Group": group,

                    "Image_ID": image_id,

                    "GT_Instances": len(gt),

                    "Predictions": len(pred),

                    "TP": len(tp),

                    "FP": len(pred) - len(tp),

                    "FN": len(gt) - len(tp),

                    "Wrong_Class": len(wrong),

                    "Unmatched_FP": len(extra),

                    "Unmatched_FN": len(missed),

                    "Has_Defect": int(len(gt) > 0)

                })

                # --------------------------------------
                # 4.2 處理無瑕疵標註影像
                # --------------------------------------

                if len(gt) == 0:

                    assert (
                        group,
                        image_id
                    ) not in texture_index

                    # 無 GT 不進行 ROI 分析
                    # 但預測 FP 已記錄於 image_records
                    continue

                # --------------------------------------
                # 4.3 建立 GT 與預測配對
                # --------------------------------------

                matched = {

                    gi: ("TP", pi, iou)

                    for gi, pi, iou in tp

                }

                matched.update({

                    gi: ("Wrong_Class", pi, iou)

                    for gi, pi, iou in wrong

                })

                # --------------------------------------
                # 4.4 確認 ROI 與 GT 的對應關係
                # --------------------------------------

                roi = texture_index[
                    (group, image_id)
                ]

                assert len(roi) == len(gt), (
                    f"ROI 與 GT 數量不一致："
                    f"{group}/{image_id}"
                )

                roi_boxes = roi[

                    [
                        "Class_ID",
                        "X1",
                        "Y1",
                        "X2",
                        "Y2"
                    ]

                ].to_numpy(dtype=np.float32)

                coordinate_error = np.max(

                    np.abs(

                        gt[:, None, 1:5]

                        - roi_boxes[None, :, 1:5]

                    ),

                    axis=2

                )

                same_class = (

                    gt[:, None, 0]

                    == roi_boxes[None, :, 0]

                )

                cost = np.where(

                    same_class,

                    coordinate_error,

                    1e9

                )

                gi_list, ri_list = (
                    linear_sum_assignment(cost)
                )

                # 整數裁切允許最多 2 pixel 差異
                if np.any(
                    cost[gi_list, ri_list] > 2
                ):

                    raise RuntimeError(

                        f"ROI 座標配對失敗："
                        f"{group}/{image_id}"

                    )

                # 避免不明確的 ROI 配對
                if np.any(
                    (cost <= 2).sum(axis=1) > 1
                ):

                    raise RuntimeError(

                        f"ROI 配對有歧義："
                        f"{group}/{image_id}"

                    )

                roi_map = dict(
                    zip(gi_list, ri_list)
                )

                if len(pred) > 0:

                    overlaps = old.iou_matrix(
                        gt,
                        pred
                    )

                else:

                    overlaps = np.zeros(
                        (len(gt), 0),
                        dtype=np.float32
                    )

                # --------------------------------------
                # 4.5 逐瑕疵記錄
                # --------------------------------------

                for gi, box in enumerate(gt):

                    roi_id = int(

                        roi.iloc[
                            roi_map[gi]
                        ]["ROI_ID"]

                    )

                    status, pi, overlap = matched.get(

                        gi,

                        ("FN", None, np.nan)

                    )

                    cid = int(box[0])

                    confidence = (

                        float(pred[pi, 5])

                        if pi is not None

                        else np.nan

                    )

                    pred_class = (

                        old.NAMES[int(pred[pi, 0])]

                        if pi is not None

                        else ""

                    )

                    same = pred[:, 0] == cid

                    best_same_iou = (

                        float(
                            overlaps[gi, same].max()
                        )

                        if same.any()

                        else 0.0

                    )

                    records.append({

                        "Group": group,

                        "Image_ID": image_id,

                        "ROI_ID": roi_id,

                        "GT_Index": gi,

                        "Class_ID": cid,

                        "Status": status,

                        "Detected": int(
                            status == "TP"
                        ),

                        "Confidence": confidence,

                        "Matched_IoU": overlap,

                        "Best_Same_Class_IoU":
                            best_same_iou,

                        "Pred_Class": pred_class

                    })

            processed = min(

                start + BATCH,

                len(paths)

            )

            if (
                processed % 80 == 0
                or processed == len(paths)
            ):

                elapsed = (
                    time.perf_counter() - start_time
                )

                print(

                    f"已處理 {processed}/440"

                    f" | 累計時間 {elapsed:.1f} 秒"

                )


    # ==================================================
    # 5. 整理辨識資料
    # ==================================================

    detection = pd.DataFrame(records)

    image_df = pd.DataFrame(image_records)

    assert len(detection) == EXPECTED_ROI * 4

    assert len(image_df) == EXPECTED_IMAGES * 4

    assert not detection.duplicated(KEYS).any()

    assert not image_df.duplicated(
        ["Group", "Image_ID"]
    ).any()

    print("\n逐瑕疵辨識資料檢查通過")

    # ----------------------------------------------
    # 5.1 合併紋理與辨識資料
    # ----------------------------------------------

    df = texture.merge(

        detection,

        on=KEYS + ["Class_ID"],

        how="inner",

        validate="one_to_one"

    )

    assert len(df) == EXPECTED_ROI * 4

    # ----------------------------------------------
    # 5.2 整體辨識結果
    # ----------------------------------------------

    summary = image_df.groupby(
        "Group"
    ).agg(

        Images=("Image_ID", "size"),

        GT_Instances=("GT_Instances", "sum"),

        Predictions=("Predictions", "sum"),

        TP=("TP", "sum"),

        FP=("FP", "sum"),

        FN=("FN", "sum"),

        Wrong_Class=("Wrong_Class", "sum"),

        Unmatched_FP=("Unmatched_FP", "sum"),

        Unmatched_FN=("Unmatched_FN", "sum")

    ).reset_index()

    summary["Micro_Precision"] = (

        summary["TP"]

        / (summary["TP"] + summary["FP"])

    )

    summary["Micro_Recall"] = (

        summary["TP"]

        / summary["GT_Instances"]

    )

    # 確認 ROI 與影像層級的 TP 統計一致
    roi_tp = df.groupby(
        "Group"
    )["Detected"].sum()

    image_tp = summary.set_index(
        "Group"
    )["TP"]

    pd.testing.assert_series_equal(

        roi_tp.sort_index(),

        image_tp.sort_index(),

        check_names=False,

        check_dtype=False

    )


    # ==================================================
    # 6. 核對原始錯誤分析結果
    # ==================================================

    previous = pd.read_csv(

        ROOT / "results"

        / "Error_Analysis_Final"

        / "overall_error_summary.csv"

    )

    compare_cols = [

        "Images",

        "GT_Instances",

        "Predictions",

        "TP",

        "FP",

        "FN",

        "Wrong_Class",

        "Unmatched_FP",

        "Unmatched_FN"

    ]

    validation = summary.merge(

        previous[
            ["Group"] + compare_cols
        ],

        on="Group",

        suffixes=("_New", "_Previous"),

        validate="one_to_one"

    )

    assert len(validation) == len(GROUPS)

    for col in compare_cols:

        validation[f"{col}_Match"] = (

            validation[f"{col}_New"]

            == validation[f"{col}_Previous"]

        )

    match_cols = [

        f"{col}_Match"

        for col in compare_cols

    ]

    print(
        "\n========== 原實驗結果核對 =========="
    )

    print(

        validation[

            [
                "Group",

                "TP_New",
                "TP_Previous",

                "FP_New",
                "FP_Previous",

                "FN_New",
                "FN_Previous",

                "TP_Match",
                "FP_Match",
                "FN_Match"
            ]

        ].to_string(index=False)

    )

    if not validation[
        match_cols
    ].all().all():

        print("\n不一致項目：")

        print(

            validation[
                ["Group"] + match_cols
            ].to_string(index=False)

        )

        raise RuntimeError(

            "本次推論與先前錯誤分析結果不一致，"

            "請先檢查模型與執行環境"

        )

    print("\n原始錯誤分析結果核對通過！")


    # ==================================================
    # 7. 瑕疵尺寸分析
    # ==================================================

    # 使用原始 ROI 相對面積三分位數
    q1, q2 = original[
        "Relative_Area"
    ].quantile(

        [1 / 3, 2 / 3]

    )

    assert q1 < q2

    df["Size_Group"] = pd.cut(

        df["Relative_Area"],

        bins=[
            -np.inf,
            q1,
            q2,
            np.inf
        ],

        labels=[
            "Small",
            "Medium",
            "Large"
        ],

        include_lowest=True

    )

    assert not df[
        "Size_Group"
    ].isna().any()

    size_summary = df.groupby(

        ["Group", "Size_Group"],

        observed=True

    ).agg(

        Instances=("Detected", "size"),

        TP=("Detected", "sum"),

        Recall=("Detected", "mean")

    ).reset_index()

    size_summary["FN"] = (

        size_summary["Instances"]

        - size_summary["TP"]

    )

    # 各類別與尺寸交叉分析
    class_size_summary = df.groupby(

        [
            "Group",
            "Class_ID",
            "Class",
            "Size_Group"
        ],

        observed=True

    ).agg(

        Instances=("Detected", "size"),

        TP=("Detected", "sum"),

        Recall=("Detected", "mean")

    ).reset_index()

    class_size_summary["FN"] = (

        class_size_summary["Instances"]

        - class_size_summary["TP"]

    )


    # ==================================================
    # 8. 前處理前後辨識狀態轉換
    # ==================================================

    base = df[

        df["Group"] == "A_Original"

    ].copy()

    pair_cols = [

        "Image_ID",

        "ROI_ID",

        "Class_ID",

        "Detected",

        "Confidence",

        "Matched_IoU"

    ] + FEATURES

    base = base[pair_cols]

    paired = df[

        df["Group"] != "A_Original"

    ].merge(

        base,

        on=[
            "Image_ID",
            "ROI_ID",
            "Class_ID"
        ],

        suffixes=("", "_Original"),

        validate="many_to_one"

    )

    assert len(paired) == EXPECTED_ROI * 3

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

    # ----------------------------------------------
    # 8.1 紋理特徵變化量
    # ----------------------------------------------

    for feature in FEATURES:

        paired[f"Delta_{feature}"] = (

            paired[feature]

            - paired[f"{feature}_Original"]

        )

    # ----------------------------------------------
    # 8.2 Confidence 與 IoU 變化
    # 僅比較前後皆正確辨識的 ROI
    # ----------------------------------------------

    both_tp = (

        paired["Transition"] == "TP_to_TP"

    )

    paired["Delta_Confidence"] = (

        paired["Confidence"]

        - paired["Confidence_Original"]

    ).where(both_tp)

    paired["Delta_IoU"] = (

        paired["Matched_IoU"]

        - paired["Matched_IoU_Original"]

    ).where(both_tp)

    # ----------------------------------------------
    # 8.3 辨識狀態轉換統計
    # ----------------------------------------------

    transition_summary = pd.crosstab(

        paired["Group"],

        paired["Transition"]

    ).reindex(

        columns=[

            "TP_to_TP",

            "TP_to_FN",

            "FN_to_TP",

            "FN_to_FN"

        ],

        fill_value=0

    )

    assert (

        transition_summary.sum(axis=1)

        == EXPECTED_ROI

    ).all()

    transition_by_class = pd.crosstab(

        [

            paired["Group"],

            paired["Class"]

        ],

        paired["Transition"]

    ).reindex(

        columns=[

            "TP_to_TP",

            "TP_to_FN",

            "FN_to_TP",

            "FN_to_FN"

        ],

        fill_value=0

    ).reset_index()


    # ==================================================
    # 9. 各類別辨識統計
    # ==================================================

    class_summary = df.groupby(

        [

            "Group",

            "Class_ID",

            "Class"

        ]

    ).agg(

        Instances=("Detected", "size"),

        TP=("Detected", "sum"),

        Recall=("Detected", "mean")

    ).reset_index()

    class_summary["FN"] = (

        class_summary["Instances"]

        - class_summary["TP"]

    )

    # ----------------------------------------------
    # 9.1 紋理變化與辨識狀態摘要
    # ----------------------------------------------

    delta_features = [

        f"Delta_{feature}"

        for feature in FEATURES

    ]

    feature_summary = paired.groupby(

        [

            "Group",

            "Transition"

        ]

    )[delta_features].agg(

        ["count", "mean", "median", "std"]

    )

    feature_summary.columns = [

        "_".join(col)

        for col in feature_summary.columns

    ]

    feature_summary = (
        feature_summary.reset_index()
    )

    # ----------------------------------------------
    # 9.2 Confidence 與 IoU 摘要
    # ----------------------------------------------

    confidence_iou_summary = paired[

        both_tp

    ].groupby("Group").agg(

        Instances=("Detected", "size"),

        Mean_Delta_Confidence=(
            "Delta_Confidence", "mean"
        ),

        Median_Delta_Confidence=(
            "Delta_Confidence", "median"
        ),

        Mean_Delta_IoU=(
            "Delta_IoU", "mean"
        ),

        Median_Delta_IoU=(
            "Delta_IoU", "median"
        )

    ).reset_index()

    # ----------------------------------------------
    # 9.3 無瑕疵影像誤檢分析
    # ----------------------------------------------

    negative_summary = image_df[

        image_df["Has_Defect"] == 0

    ].groupby("Group").agg(

        Images=("Image_ID", "size"),

        Predictions=("Predictions", "sum"),

        FP=("FP", "sum"),

        Images_With_FP=(
            "FP",
            lambda x: int((x > 0).sum())
        )

    ).reset_index()

    negative_summary["Image_FP_Rate"] = (

        negative_summary["Images_With_FP"]

        / negative_summary["Images"]

    )


    # ==================================================
    # 10. 輸出 CSV
    # ==================================================

    OUT.mkdir(parents=True)

    save_csv(

        detection,

        "roi_detection.csv"

    )

    save_csv(

        image_df,

        "image_detection.csv"

    )

    save_csv(

        df,

        "texture_detection_merged.csv"

    )

    save_csv(

        summary,

        "overall_detection_summary.csv"

    )

    save_csv(

        validation,

        "previous_result_check.csv"

    )

    save_csv(

        size_summary,

        "size_recall_summary.csv"

    )

    save_csv(

        class_size_summary,

        "class_size_recall_summary.csv"

    )

    save_csv(

        paired,

        "paired_feature_detection.csv"

    )

    save_csv(

        class_summary,

        "class_detection_summary.csv"

    )

    save_csv(

        transition_summary.reset_index(),

        "transition_summary.csv"

    )

    save_csv(

        transition_by_class,

        "class_transition_summary.csv"

    )

    save_csv(

        feature_summary,

        "feature_transition_summary.csv"

    )

    save_csv(

        confidence_iou_summary,

        "confidence_iou_summary.csv"

    )

    save_csv(

        negative_summary,

        "negative_image_summary.csv"

    )


    # ==================================================
    # 11. 儲存實驗參數
    # ==================================================

    metadata = {

        "model": str(WEIGHTS),

        "model_sha256": actual_hash,

        "confidence": CONF,

        "matching_iou": MATCH_IOU,

        "iou_parameter": NMS_IOU,

        "imgsz": IMGSZ,

        "batch": BATCH,

        "device": DEVICE,

        "max_det": MAX_DET,

        "test_images": len(global_ids),

        "images_with_roi": len(roi_ids),

        "images_without_roi": len(negative_ids),

        "roi_per_group": EXPECTED_ROI,

        "groups": GROUPS,

        "size_q1": float(q1),

        "size_q2": float(q2),

        "size_definition":
            "Original ROI relative area tertiles",

        "matching":
            "Original two-stage one-to-one IoU matching",

        "confidence_iou_comparison":
            "TP_to_TP only",

        "wrong_class_definition":
            "Wrong class contributes one FP and one FN",

        "previous_result_check":
            "Passed",

        "note":
            "Exploratory analysis on existing test set. "
            "Residual cross-split similarity "
            "not fully verified."

    }

    (OUT / "run_metadata.json").write_text(

        json.dumps(

            metadata,

            indent=2,

            ensure_ascii=False

        ),

        encoding="utf-8"

    )


    # ==================================================
    # 12. 圖表一：瑕疵尺寸與 Recall
    # ==================================================

    pivot = size_summary.pivot(

        index="Size_Group",

        columns="Group",

        values="Recall"

    ).reindex(

        index=[
            "Small",
            "Medium",
            "Large"
        ],

        columns=GROUPS

    )

    ax = (pivot * 100).plot(

        kind="bar",

        figsize=(10, 6),

        color=COLORS,

        edgecolor="black",

        width=0.75

    )

    ax.set_title(
        "不同瑕疵尺寸之辨識召回率",
        fontsize=17
    )

    ax.set_xlabel("Defect Size")

    ax.set_ylabel("Recall (%)")

    ax.set_ylim(0, 110)

    ax.set_xticklabels(

        ["Small", "Medium", "Large"],

        rotation=0

    )

    ax.legend(SHORT)

    ax.grid(

        axis="y",

        alpha=0.2

    )

    for container in ax.containers:

        ax.bar_label(

            container,

            fmt="%.1f",

            fontsize=9

        )

    save_figure(

        ax.figure,

        "Fig01_Size_Recall.png"

    )


    # ==================================================
    # 13. 圖表二：辨識狀態轉換
    # ==================================================

    trans = transition_summary.reindex(

        GROUPS[1:]

    )[

        [

            "TP_to_FN",

            "FN_to_TP"

        ]

    ]

    ax = trans.plot(

        kind="bar",

        figsize=(9, 5),

        color=["0.3", "0.75"],

        edgecolor="black"

    )

    ax.set_title(

        "影像前處理前後辨識狀態轉換",

        fontsize=17

    )

    ax.set_ylabel("Number of Defects")

    ax.set_xlabel("")

    ax.set_xticklabels(

        SHORT[1:],

        rotation=0

    )

    ax.legend(

        ["TP to FN", "FN to TP"]

    )

    ax.grid(

        axis="y",

        alpha=0.2

    )

    for container in ax.containers:

        ax.bar_label(

            container,

            fontsize=10

        )

    save_figure(

        ax.figure,

        "Fig02_Detection_Transition.png"

    )


    # ==================================================
    # 14. 圖表三：紋理變化與漏檢
    # ==================================================

    for feature in [

        "Contrast",

        "Laplacian"

    ]:

        values = []

        labels = []

        for group in GROUPS[1:]:

            for transition in [

                "TP_to_TP",

                "TP_to_FN"

            ]:

                sub = paired[

                    (paired["Group"] == group)

                    & (

                        paired["Transition"]

                        == transition

                    )

                ]

                values.append(

                    sub[

                        f"Delta_{feature}"

                    ].dropna().to_numpy()

                )

                labels.append(

                    group.split("_", 1)[1]

                    + "\n"

                    + transition

                )

        fig, ax = plt.subplots(

            figsize=(11, 5)

        )

        ax.boxplot(

            values,

            showfliers=False,

            widths=0.55

        )

        ax.set_xticks(

            range(1, len(labels) + 1)

        )

        ax.set_xticklabels(

            labels,

            fontsize=10

        )

        ax.axhline(

            0,

            color="gray",

            linestyle="--",

            linewidth=1

        )

        ax.set_title(

            f"{feature} 變化與瑕疵辨識狀態",

            fontsize=17

        )

        ax.set_ylabel(

            f"Delta {feature}"

        )

        ax.grid(

            axis="y",

            alpha=0.2

        )

        save_figure(

            fig,

            f"Fig03_{feature}_Transition.png"

        )


    # ==================================================
    # 15. 圖表四：各類別 Recall
    # ==================================================

    class_pivot = class_summary.pivot(

        index="Class",

        columns="Group",

        values="Recall"

    ).reindex(

        index=old.NAMES,

        columns=GROUPS

    )

    ax = (class_pivot * 100).plot(

        kind="bar",

        figsize=(13, 6),

        color=COLORS,

        edgecolor="black",

        width=0.8

    )

    ax.set_title(

        "各瑕疵類別之辨識召回率比較",

        fontsize=17

    )

    ax.set_xlabel("Defect Class")

    ax.set_ylabel("Recall (%)")

    ax.set_ylim(0, 110)

    ax.tick_params(

        axis="x",

        rotation=20

    )

    ax.legend(SHORT)

    ax.grid(

        axis="y",

        alpha=0.2

    )

    save_figure(

        ax.figure,

        "Fig04_Class_Recall.png"

    )


    # ==================================================
    # 16. 圖表五：Confidence 與 IoU 變化
    # ==================================================

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(12, 5)

    )

    metrics = [

        ("Delta_Confidence", "Confidence"),

        ("Delta_IoU", "IoU")

    ]

    for ax, (column, title) in zip(

        axes,

        metrics

    ):

        values = [

            paired.loc[

                paired["Group"] == group,

                column

            ].dropna().to_numpy()

            for group in GROUPS[1:]

        ]

        ax.boxplot(

            values,

            showfliers=False,

            widths=0.5

        )

        ax.set_xticks([1, 2, 3])

        ax.set_xticklabels(

            SHORT[1:]

        )

        ax.axhline(

            0,

            color="gray",

            linestyle="--",

            linewidth=1

        )

        ax.set_title(title)

        ax.set_ylabel(f"Delta {title}")

        ax.grid(

            axis="y",

            alpha=0.2

        )

    fig.suptitle(

        "前處理前後皆正確辨識之 Confidence 與 IoU 變化",

        fontsize=17

    )

    save_figure(

        fig,

        "Fig05_Confidence_IoU_Change.png"

    )


    # ==================================================
    # 17. 顯示最終實驗結果
    # ==================================================

    print(

        "\n========== 整體辨識結果 =========="

    )

    print(

        summary.round(4).to_string(

            index=False

        )

    )

    print(

        "\n========== 瑕疵尺寸與 Recall =========="

    )

    print(

        size_summary.round(4).to_string(

            index=False

        )

    )

    print(

        "\n========== 辨識狀態轉換 =========="

    )

    print(transition_summary)

    print(

        "\n========== 各類別辨識結果 =========="

    )

    print(

        class_summary.round(4).to_string(

            index=False

        )

    )

    print(

        "\n========== Confidence 與 IoU 變化 =========="

    )

    print(

        confidence_iou_summary.round(4).to_string(

            index=False

        )

    )

    print(

        "\n========== 無瑕疵影像誤檢分析 =========="

    )

    print(

        negative_summary.round(4).to_string(

            index=False

        )

    )

    print(

        "\n========== 尺寸分組門檻 =========="

    )

    print(

        f"Small / Medium: {q1 * 100:.4f}%"

    )

    print(

        f"Medium / Large: {q2 * 100:.4f}%"

    )

    print(

        "\n========== 實驗完成 =========="

    )

    print(

        f"每組影像數量：{EXPECTED_IMAGES}"

    )

    print(

        f"每組瑕疵數量：{EXPECTED_ROI}"

    )

    print(

        f"無瑕疵影像數量：{len(negative_ids)}"

    )

    print(

        f"逐影像分析筆數：{len(image_df)}"

    )

    print(

        f"逐瑕疵分析筆數：{len(df)}"

    )

    print(

        f"前處理配對筆數：{len(paired)}"

    )

    print(

        f"總運算時間："

        f"{(time.perf_counter() - start_time) / 60:.2f} 分鐘"

    )

    print(

        f"輸出位置：{OUT}"

    )


if __name__ == "__main__":

    main()
