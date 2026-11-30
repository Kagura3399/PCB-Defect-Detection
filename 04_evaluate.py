from ultralytics import YOLO
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import yaml

if __name__ == "__main__":

    # 專案與模型路徑
    BASE_DIR = Path(__file__).resolve().parent

    MODEL_PATH = (
        BASE_DIR / "results" /
        "PCB_YOLO26s_Baseline" /
        "weights" / "best.pt"
    )

    EXP_DIR = BASE_DIR / "experiments"
    OUTPUT_DIR = BASE_DIR / "results" / "Evaluation"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 四組實驗名稱
    groups = [
        "A_Original",
        "B_Gaussian",
        "C_CLAHE",
        "D_Combined"
    ]

    # 讀取前處理時間
    timing = pd.read_csv(
        EXP_DIR / "preprocess_time.csv"
    )

    preprocess_mean = timing.groupby(
        "Group"
    )["Preprocess_ms"].mean()

    # 讀取資料集類別名稱
    with open(
        BASE_DIR / "dataset" / "data.yaml",
        "r",
        encoding="utf-8"
    ) as f:
        config = yaml.safe_load(f)

    names = config["names"]

    # 儲存實驗數據
    overall_records = []
    class_records = []

    # 依序進行四組實驗
    for group in groups:

        print("\n" + "=" * 60)
        print("開始評估：", group)
        print("=" * 60)

        model = YOLO(str(MODEL_PATH))

        # 使用相同條件進行測試集評估
        metrics = model.val(
            data=str(EXP_DIR / group / "data.yaml"),
            split="test",
            imgsz=640,
            batch=8,
            device=0,
            workers=2,
            conf=0.001,
            iou=0.7,
            max_det=300,
            half=False,
            augment=False,
            plots=True,
            verbose=True,
            project=str(OUTPUT_DIR),
            name=group,
            exist_ok=True
        )

        # 整體辨識效能
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map5095 = float(metrics.box.map)

        # 運算時間（ms / image）
        extra_preprocess = float(
            preprocess_mean[group]
        )

        yolo_preprocess = float(
            metrics.speed["preprocess"]
        )

        inference = float(
            metrics.speed["inference"]
        )

        postprocess = float(
            metrics.speed["postprocess"]
        )

        total_time = (
            extra_preprocess +
            yolo_preprocess +
            inference +
            postprocess
        )

        overall_records.append({
            "Group": group,
            "Precision": precision,
            "Recall": recall,
            "mAP50": map50,
            "mAP50_95": map5095,
            "OpenCV_Preprocess_ms": extra_preprocess,
            "YOLO_Preprocess_ms": yolo_preprocess,
            "Inference_ms": inference,
            "Postprocess_ms": postprocess,
            "Estimated_Total_ms": total_time
        })

        # 各類別辨識效能
        box = metrics.box

        evaluated_ids = {
            int(class_id): i
            for i, class_id in enumerate(
                box.ap_class_index
            )
        }

        for class_id in range(len(names)):

            i = evaluated_ids.get(class_id)

            if i is not None:

                p, r, ap50, ap5095 = (
                    box.class_result(i)
                )

            else:

                p = r = ap50 = ap5095 = np.nan

            class_records.append({
                "Group": group,
                "Class_ID": class_id,
                "Class": names[class_id],
                "Precision": p,
                "Recall": r,
                "AP50": ap50,
                "AP50_95": ap5095
            })

        # 顯示本組評估結果
        print(f"\n{group} 評估完成")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"mAP@50: {map50:.4f}")
        print(f"mAP@50-95: {map5095:.4f}")
        print(f"Inference: {inference:.3f} ms")
        print(f"Estimated Total: {total_time:.3f} ms")

        # 每組完成後儲存數據
        pd.DataFrame(overall_records).to_csv(
            OUTPUT_DIR / "overall_results.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame(class_records).to_csv(
            OUTPUT_DIR / "class_results.csv",
            index=False,
            encoding="utf-8-sig"
        )

        del model
        torch.cuda.empty_cache()

    # 顯示四組整體實驗結果
    overall_df = pd.DataFrame(overall_records)

    print("\n" + "=" * 60)
    print("四組實驗整體效能比較")
    print("=" * 60)

    print(overall_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    # 各組 AP50 比較表
    class_df = pd.DataFrame(class_records)

    ap_comparison = class_df.pivot(
        index="Class",
        columns="Group",
        values="AP50"
    )

    ap_comparison.to_csv(
        OUTPUT_DIR / "class_AP50_comparison.csv",
        encoding="utf-8-sig"
    )

    print("\n各類別 AP@50 比較：")
    print(ap_comparison.round(4))

    print("\n四組正式實驗評估完成！")
    print("結果儲存位置：", OUTPUT_DIR)