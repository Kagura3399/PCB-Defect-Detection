from pathlib import Path
from collections import defaultdict
import hashlib
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
import yaml

# ==========================================
# 0. 專案設定
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
EXP_DIR = BASE_DIR / "experiments"

MODEL_PATH = (
    BASE_DIR / "results" /
    "PCB_YOLO26s_Baseline" /
    "weights" / "best.pt"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "Error_Analysis"
)

CASE_DIR = OUTPUT_DIR / "Case_Comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CASE_DIR.mkdir(parents=True, exist_ok=True)

GROUPS = [
    "A_Original",
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined"
]

GROUP_NAMES = [
    "A. Original",
    "B. Gaussian Blur",
    "C. CLAHE",
    "D. Gaussian + CLAHE"
]

TARGET_CLASSES = [
    "redundant",
    "slug",
    "spillover"
]

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50

IMAGE_SIZE = 640
DEVICE = 0
BATCH_SIZE = 8

# 每種類別最多輸出3個比較案例
MAX_CASES = 3

IMAGE_EXTENSIONS = [
    ".jpg", ".jpeg", ".png"
]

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

NUM_CLASSES = len(names)

# 類別顏色（BGR格式）
COLORS = [
    (255, 0, 0),
    (255, 180, 0),
    (50, 200, 50),
    (0, 180, 255),
    (100, 20, 20),
    (220, 100, 255),
    (80, 65, 255)
]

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
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(f"無法讀取影像：{path}")

    return image


def get_images(folder):

    return sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ])


# ==========================================
# 2. 資料洩漏初步檢查
# ==========================================

def check_dataset_overlap():

    print("\n開始檢查資料集重複情況")

    hash_records = defaultdict(list)
    source_records = defaultdict(list)

    for split in ["train", "valid", "test"]:

        image_dir = (
            DATA_DIR / split / "images"
        )

        images = get_images(image_dir)

        for image_path in images:

            # 檢查完全相同的檔案內容
            file_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            hash_records[file_hash].append({
                "Split": split,
                "File": image_path.name
            })

            # 檢查Roboflow原始檔名前綴
            source_name = image_path.stem.lower()

            if ".rf." in source_name:
                source_name = source_name.split(
                    ".rf."
                )[0]

            source_records[source_name].append({
                "Split": split,
                "File": image_path.name
            })

        print(
            f"{split}：完成 {len(images)} 張"
        )

    def export_overlap(records, filename):

        rows = []

        for key, items in records.items():

            splits_found = {
                item["Split"] for item in items
            }

            # 只記錄跨資料集重複情況
            if len(splits_found) > 1:

                for item in items:

                    rows.append({
                        "Match_Key": key,
                        "Split": item["Split"],
                        "File": item["File"]
                    })

        df = pd.DataFrame(
            rows,
            columns=[
                "Match_Key",
                "Split",
                "File"
            ]
        )

        df.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig"
        )

        return df

    exact = export_overlap(
        hash_records,
        "exact_duplicate_candidates.csv"
    )

    source = export_overlap(
        source_records,
        "source_overlap_candidates.csv"
    )

    print("\n跨資料集重複檢查結果：")

    print(
        "完全相同檔案組數：",
        exact["Match_Key"].nunique()
    )

    print(
        "相同原始檔名前綴組數：",
        source["Match_Key"].nunique()
    )

    print(
        "注意：相同檔名前綴僅代表疑似重複，"
        "仍須人工確認。"
    )


# ==========================================
# 3. 讀取人工標註
# ==========================================

def load_ground_truth(label_path, image_shape):

    height, width = image_shape[:2]

    records = []

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    lines = label_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    seen = set()

    for line in lines:

        if not line.strip():
            continue

        parts = line.split()

        class_id = int(parts[0])

        coords = np.array(
            [float(x) for x in parts[1:]],
            dtype=float
        )

        if not 0 <= class_id < NUM_CLASSES:
            raise ValueError(
                f"無效類別：{label_path}"
            )

        if not np.all(np.isfinite(coords)):
            raise ValueError(
                f"無效座標：{label_path}"
            )

        key = (class_id, *coords.tolist())

        if key in seen:
            continue

        seen.add(key)

        # YOLO Bounding Box格式
        if len(coords) == 4:

            xc, yc, bw, bh = coords

            x1 = (xc - bw / 2) * width
            y1 = (yc - bh / 2) * height

            x2 = (xc + bw / 2) * width
            y2 = (yc + bh / 2) * height

        # Polygon轉換為外接矩形框
        elif (
            len(coords) >= 6
            and len(coords) % 2 == 0
        ):

            points = coords.reshape(-1, 2)

            x1 = points[:, 0].min() * width
            x2 = points[:, 0].max() * width

            y1 = points[:, 1].min() * height
            y2 = points[:, 1].max() * height

        else:

            raise ValueError(
                f"未知標註格式：{label_path}"
            )

        box = np.array([
            np.clip(x1, 0, width),
            np.clip(y1, 0, height),
            np.clip(x2, 0, width),
            np.clip(y2, 0, height)
        ])

        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(
                f"無效Bounding Box：{label_path}"
            )

        records.append({
            "Class": class_id,
            "Box": box
        })

    return records


# ==========================================
# 4. 計算Bounding Box IoU
# ==========================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area1 = (
        (box1[2] - box1[0]) *
        (box1[3] - box1[1])
    )

    area2 = (
        (box2[2] - box2[0]) *
        (box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ==========================================
# 5. 判斷TP、FP、FN及類別誤判
# ==========================================

def match_predictions(
    ground_truth,
    predictions
):

    candidates = []

    for gt_index, gt in enumerate(
        ground_truth
    ):

        for pred_index, pred in enumerate(
            predictions
        ):

            iou = calculate_iou(
                gt["Box"], pred["Box"]
            )

            if iou >= IOU_THRESHOLD:

                candidates.append((
                    iou,
                    gt_index,
                    pred_index
                ))

    # 相同類別優先，再依IoU由高至低配對
    candidates.sort(
        key=lambda item: (
            ground_truth[item[1]]["Class"]
            == predictions[item[2]]["Class"],
            item[0],
            predictions[item[2]]["Confidence"]
        ),
        reverse=True
    )

    used_gt = set()
    used_pred = set()

    events = []

    for iou, gt_index, pred_index in candidates:

        if (
            gt_index in used_gt
            or pred_index in used_pred
        ):
            continue

        gt = ground_truth[gt_index]
        pred = predictions[pred_index]

        used_gt.add(gt_index)
        used_pred.add(pred_index)

        if gt["Class"] == pred["Class"]:
            event_type = "TP"
        else:
            event_type = "Misclassification"

        events.append({
            "Type": event_type,
            "True_Class": names[gt["Class"]],
            "Pred_Class": names[pred["Class"]],
            "IoU": float(iou),
            "Confidence": pred["Confidence"]
        })

    # 未成功匹配的人工標註
    for gt_index, gt in enumerate(ground_truth):

        if gt_index not in used_gt:

            events.append({
                "Type": "FN",
                "True_Class": names[gt["Class"]],
                "Pred_Class": "background",
                "IoU": 0.0,
                "Confidence": np.nan
            })

    # 未成功匹配的預測框
    for pred_index, pred in enumerate(predictions):

        if pred_index not in used_pred:

            events.append({
                "Type": "FP",
                "True_Class": "background",
                "Pred_Class": names[pred["Class"]],
                "IoU": 0.0,
                "Confidence": pred["Confidence"]
            })

    return events


# ==========================================
# 6. 執行四組模型推論
# ==========================================

def run_experiment():

    model = YOLO(str(MODEL_PATH))

    all_events = []
    image_records = []

    prediction_cache = {}

    original_dir = (
        EXP_DIR / "A_Original" / "images"
    )

    expected_stems = {
        p.stem for p in get_images(original_dir)
    }

    if len(expected_stems) != 440:
        raise ValueError(
            "原始實驗資料集應包含440張影像"
        )

    for group in GROUPS:

        print("\n" + "=" * 60)
        print("開始分析：", group)
        print("=" * 60)

        group_dir = EXP_DIR / group

        image_dir = group_dir / "images"
        label_dir = group_dir / "labels"

        images = get_images(image_dir)

        if (
            len(images) != 440
            or {p.stem for p in images}
            != expected_stems
        ):
            raise ValueError(
                f"{group}影像數量或檔名不一致"
            )

        # 分批讀取，避免一次占用大量記憶體
        for start in range(
            0, len(images), BATCH_SIZE
        ):

            paths = images[
                start:start + BATCH_SIZE
            ]

            batch_images = [
                read_image(p) for p in paths
            ]

            results = model.predict(
                source=batch_images,
                imgsz=IMAGE_SIZE,
                conf=CONF_THRESHOLD,
                iou=0.7,
                max_det=300,
                device=DEVICE,
                verbose=False,
                save=False
            )

            for path, image, result in zip(
                paths,
                batch_images,
                results
            ):

                label_path = (
                    label_dir /
                    f"{path.stem}.txt"
                )

                ground_truth = load_ground_truth(
                    label_path,
                    image.shape
                )

                predictions = []

                if result.boxes is not None:

                    boxes = (
                        result.boxes.xyxy
                        .cpu().numpy()
                    )

                    classes = (
                        result.boxes.cls
                        .cpu().numpy()
                    )

                    confidences = (
                        result.boxes.conf
                        .cpu().numpy()
                    )

                    for box, cls, conf in zip(
                        boxes,
                        classes,
                        confidences
                    ):

                        predictions.append({
                            "Class": int(cls),
                            "Box": box,
                            "Confidence": float(conf)
                        })

                events = match_predictions(
                    ground_truth,
                    predictions
                )

                for event in events:

                    event["Group"] = group
                    event["Image"] = path.stem

                    all_events.append(event)

                tp = sum(
                    e["Type"] == "TP"
                    for e in events
                )

                mis = sum(
                    e["Type"] == "Misclassification"
                    for e in events
                )

                fp = sum(
                    e["Type"] == "FP"
                    for e in events
                )

                fn = sum(
                    e["Type"] == "FN"
                    for e in events
                )

                image_records.append({
                    "Group": group,
                    "Image": path.stem,
                    "GT_Count": len(ground_truth),
                    "Prediction_Count": len(predictions),
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "Misclassification": mis
                })

                # 保留預測座標供案例比較
                prediction_cache[
                    (group, path.stem)
                ] = predictions

            completed = min(
                start + BATCH_SIZE,
                len(images)
            )

            if (
                completed % 40 == 0
                or completed == len(images)
            ):

                print(
                    f"{completed}/{len(images)}"
                )

        print(f"{group} 分析完成")

    return (
        all_events,
        image_records,
        prediction_cache
    )


# ==========================================
# 7. 匯出誤判與漏判統計
# ==========================================

def export_statistics(
    all_events,
    image_records
):

    events_df = pd.DataFrame(all_events)
    images_df = pd.DataFrame(image_records)

    events_df.to_csv(
        OUTPUT_DIR / "detection_events.csv",
        index=False,
        encoding="utf-8-sig"
    )

    images_df.to_csv(
        OUTPUT_DIR / "image_error_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary_records = []

    for group in GROUPS:

        group_df = events_df[
            events_df["Group"] == group
        ]

        for class_name in names:

            tp = len(group_df[
                (group_df["Type"] == "TP") &
                (group_df["True_Class"] == class_name)
            ])

            unmatched_fp = len(group_df[
                (group_df["Type"] == "FP") &
                (group_df["Pred_Class"] == class_name)
            ])

            unmatched_fn = len(group_df[
                (group_df["Type"] == "FN") &
                (group_df["True_Class"] == class_name)
            ])

            wrong_in = len(group_df[
                (
                    group_df["Type"]
                    == "Misclassification"
                ) &
                (
                    group_df["Pred_Class"]
                    == class_name
                )
            ])

            wrong_out = len(group_df[
                (
                    group_df["Type"]
                    == "Misclassification"
                ) &
                (
                    group_df["True_Class"]
                    == class_name
                )
            ])

            # 類別誤判同時計入錯誤預測類別的FP
            # 以及實際類別的FN
            fp = unmatched_fp + wrong_in
            fn = unmatched_fn + wrong_out

            precision = (
                tp / (tp + fp)
                if tp + fp > 0 else np.nan
            )

            recall = (
                tp / (tp + fn)
                if tp + fn > 0 else np.nan
            )

            summary_records.append({
                "Group": group,
                "Class": class_name,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Unmatched_FP": unmatched_fp,
                "Unmatched_FN": unmatched_fn,
                "Wrong_Class_In": wrong_in,
                "Wrong_Class_Out": wrong_out,
                "Precision": precision,
                "Recall": recall
            })

    summary = pd.DataFrame(summary_records)

    summary.to_csv(
        OUTPUT_DIR / "class_error_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 類別間誤判統計
    misclassified = events_df[
        events_df["Type"] == "Misclassification"
    ]

    mis_summary = (
        misclassified.groupby([
            "Group",
            "True_Class",
            "Pred_Class"
        ])
        .size()
        .reset_index(name="Count")
    )

    mis_summary.to_csv(
        OUTPUT_DIR /
        "misclassification_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 各組整體錯誤統計
    overall = (
        summary.groupby("Group")[
            ["TP", "FP", "FN"]
        ]
        .sum()
        .reindex(GROUPS)
    )

    overall["Micro_Precision"] = (
        overall["TP"] /
        (overall["TP"] + overall["FP"])
    )

    overall["Micro_Recall"] = (
        overall["TP"] /
        (overall["TP"] + overall["FN"])
    )

    overall.to_csv(
        OUTPUT_DIR / "overall_error_summary.csv",
        encoding="utf-8-sig"
    )

    print("\n四組固定門檻辨識結果：")
    print(overall.round(4).to_string())

    print("\n三種重點瑕疵分析：")

    print(
        summary[
            summary["Class"].isin(
                TARGET_CLASSES
            )
        ].round(4).to_string(index=False)
    )

    return events_df, summary


# ==========================================
# 8. 繪製Bounding Box
# ==========================================

def draw_boxes(image, records):

    output = image.copy()

    height, width = output.shape[:2]

    thickness = max(
        2,
        round(min(height, width) / 300)
    )

    font_scale = max(
        0.45,
        min(height, width) / 850
    )

    for record in records:

        cls = record["Class"]

        color = COLORS[
            cls % len(COLORS)
        ]

        x1, y1, x2, y2 = map(
            int, record["Box"]
        )

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))

        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        label = names[cls]

        if "Confidence" in record:

            label += (
                f" {record['Confidence']:.2f}"
            )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            thickness
        )

        text_size, baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness
        )

        tw, th = text_size

        tx = max(
            0, min(x1, width - tw - 6)
        )

        top = max(
            0, y1 - th - baseline - 6
        )

        cv2.rectangle(
            output,
            (tx, top),
            (
                min(width - 1, tx + tw + 6),
                min(
                    height - 1,
                    top + th + baseline + 6
                )
            ),
            color,
            -1
        )

        cv2.putText(
            output,
            label,
            (tx + 3, top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA
        )

    return output


# ==========================================
# 9. 自動選擇代表性錯誤案例
# ==========================================

def select_cases(events_df, target_class):

    # 找出包含該類別人工標註的影像
    target_events = events_df[
        events_df["True_Class"] == target_class
    ].copy()

    if target_events.empty:
        return []

    # 將漏判或誤分類標記為錯誤
    target_events["Error"] = (
        target_events["Type"] != "TP"
    ).astype(int)

    error_table = target_events.pivot_table(
        index="Image",
        columns="Group",
        values="Error",
        aggfunc="sum",
        fill_value=0
    ).reindex(
        columns=GROUPS,
        fill_value=0
    )

    # 四組之間錯誤數量差異
    error_table["Difference"] = (
        error_table[GROUPS].max(axis=1) -
        error_table[GROUPS].min(axis=1)
    )

    error_table["Total_Error"] = (
        error_table[GROUPS].sum(axis=1)
    )

    error_table = error_table.sort_values(
        ["Difference", "Total_Error"],
        ascending=False
    )

    # 優先挑選各組表現差異明顯的案例
    selected = error_table[
        error_table["Total_Error"] > 0
    ].head(MAX_CASES)

    return selected.index.tolist()


# ==========================================
# 10. 產生五組影像對照圖
# ==========================================

def create_case_figures(
    events_df,
    prediction_cache
):

    selected_records = []

    for target_class in TARGET_CLASSES:

        selected_images = select_cases(
            events_df,
            target_class
        )

        if not selected_images:

            print(
                f"{target_class} "
                "沒有符合條件的錯誤案例"
            )

            continue

        for index, image_stem in enumerate(
            selected_images, 1
        ):

            original_path = (
                EXP_DIR /
                "A_Original" /
                "images" /
                f"{image_stem}.png"
            )

            original = read_image(
                original_path
            )

            label_path = (
                EXP_DIR /
                "A_Original" /
                "labels" /
                f"{image_stem}.txt"
            )

            ground_truth = load_ground_truth(
                label_path,
                original.shape
            )

            gt_image = draw_boxes(
                original,
                ground_truth
            )

            fig, axes = plt.subplots(
                2, 3,
                figsize=(16, 10)
            )

            axes = axes.flatten()

            for ax in axes:
                ax.axis("off")

            axes[0].imshow(
                cv2.cvtColor(
                    gt_image,
                    cv2.COLOR_BGR2RGB
                )
            )

            axes[0].set_title(
                "Ground Truth"
            )

            for i, group in enumerate(
                GROUPS
            ):

                image_path = (
                    EXP_DIR /
                    group /
                    "images" /
                    f"{image_stem}.png"
                )

                image = read_image(image_path)

                predictions = prediction_cache[
                    (group, image_stem)
                ]

                annotated = draw_boxes(
                    image,
                    predictions
                )

                # 該影像於本組的錯誤統計
                subset = events_df[
                    (events_df["Group"] == group) &
                    (
                        events_df["Image"]
                        == image_stem
                    )
                ]

                tp = sum(
                    subset["Type"] == "TP"
                )

                fp = sum(
                    subset["Type"] == "FP"
                )

                fn = sum(
                    subset["Type"] == "FN"
                )

                mis = sum(
                    subset["Type"]
                    == "Misclassification"
                )

                axes[i + 1].imshow(
                    cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    )
                )

                axes[i + 1].set_title(
                    f"{GROUP_NAMES[i]}\n"
                    f"TP={tp}, FP={fp + mis}, "
                    f"FN={fn + mis}, MC={mis}"
                )

            # 最後一格放置實驗資訊
            axes[5].text(
                0.05,
                0.85,
                "CASE ANALYSIS\n\n"
                f"Target: {target_class}\n"
                f"Confidence: {CONF_THRESHOLD}\n"
                f"Matching IoU: {IOU_THRESHOLD}\n\n"
                "TP: True Positive\n"
                "FP: False Positive\n"
                "FN: False Negative\n"
                "MC: Misclassification\n\n"
                "Same image and model weights",
                transform=axes[5].transAxes,
                va="top",
                fontsize=13
            )

            fig.suptitle(
                f"PCB Defect Comparison - "
                f"{target_class} Case {index:02d}",
                fontsize=16
            )

            fig.tight_layout(
                rect=[0, 0, 1, 0.95]
            )

            filename = (
                f"{target_class}_"
                f"Case_{index:02d}.png"
            )

            fig.savefig(
                CASE_DIR / filename,
                dpi=300,
                bbox_inches="tight",
                facecolor="white"
            )

            plt.close(fig)

            selected_records.append({
                "Class": target_class,
                "Case": index,
                "Image": image_stem,
                "Figure": filename
            })

            print("案例圖完成：", filename)

    pd.DataFrame(
        selected_records,
        columns=[
            "Class", "Case",
            "Image", "Figure"
        ]
    ).to_csv(
        OUTPUT_DIR / "selected_cases.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ==========================================
# 11. 繪製錯誤分析圖表
# ==========================================

def create_error_charts(summary):

    # 圖1：四組各類別FP與FN比較
    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 12)
    )

    x = np.arange(NUM_CLASSES)

    for ax, group in zip(
        axes.flatten(),
        GROUPS
    ):

        subset = (
            summary[
                summary["Group"] == group
            ]
            .set_index("Class")
            .reindex(names)
        )

        ax.bar(
            x - 0.18,
            subset["FP"],
            width=0.36,
            color="#d62728",
            label="False Positive"
        )

        ax.bar(
            x + 0.18,
            subset["FN"],
            width=0.36,
            color="#1f77b4",
            label="False Negative"
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            names,
            rotation=35,
            ha="right"
        )

        ax.set_ylabel("Number of Errors")

        ax.set_title(group)

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.2
        )

        ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR /
        "Fig01_FP_FN_Comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 圖2：四組誤分類數量熱圖
    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 13)
    )

    mis_df = pd.read_csv(
        OUTPUT_DIR /
        "misclassification_summary.csv"
    )

    matrices = []

    for group in GROUPS:

        matrix = np.zeros(
            (NUM_CLASSES, NUM_CLASSES),
            dtype=int
        )

        group_df = mis_df[
            mis_df["Group"] == group
        ]

        for _, row in group_df.iterrows():

            true_id = names.index(
                row["True_Class"]
            )

            pred_id = names.index(
                row["Pred_Class"]
            )

            matrix[pred_id, true_id] = (
                int(row["Count"])
            )

        matrices.append(matrix)

    # 四組使用相同色階方便比較
    vmax = max(
        1,
        max(m.max() for m in matrices)
    )

    for ax, group, matrix in zip(
        axes.flatten(),
        GROUPS,
        matrices
    ):

        heatmap = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=vmax
        )

        ax.set_xticks(x)
        ax.set_yticks(x)

        ax.set_xticklabels(
            names,
            rotation=45,
            ha="right"
        )

        ax.set_yticklabels(names)

        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        ax.set_title(group)

        for i in range(NUM_CLASSES):

            for j in range(NUM_CLASSES):

                value = matrix[i, j]

                if value > 0:

                    ax.text(
                        j,
                        i,
                        str(value),
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if value > vmax * 0.55
                            else "black"
                        )
                    )

        fig.colorbar(
            heatmap,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

    fig.suptitle(
        "Misclassification Comparison",
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(
        OUTPUT_DIR /
        "Fig02_Misclassification_Comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("錯誤分析圖表繪製完成")


# ==========================================
# 12. 主程式
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("PCB Defect Error Analysis")
    print("=" * 60)

    # STEP 1：檢查資料集
    check_dataset_overlap()

    # STEP 2：四組辨識分析
    (
        all_events,
        image_records,
        prediction_cache
    ) = run_experiment()

    # STEP 3：匯出統計
    events_df, summary = export_statistics(
        all_events,
        image_records
    )

    # STEP 4：產生比較案例
    create_case_figures(
        events_df,
        prediction_cache
    )

    # STEP 5：繪製分析圖表
    create_error_charts(summary)

    print("\n" + "=" * 60)
    print("PCB 瑕疵誤判與漏判分析完成！")
    print("結果儲存位置：")
    print(OUTPUT_DIR)
    print("=" * 60)
