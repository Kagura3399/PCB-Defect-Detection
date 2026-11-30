from ultralytics import YOLO
from pathlib import Path
import random

if __name__ == "__main__":

    # 專案資料夾路徑
    BASE_DIR = Path(__file__).resolve().parent

    # 載入訓練完成的最佳模型
    model = YOLO(str(
        BASE_DIR / "results" /
        "PCB_YOLO26s_Baseline" / "weights" / "best.pt"
    ))

    # 讀取測試集影像
    image_dir = BASE_DIR / "dataset" / "test" / "images"

    images = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    # 固定隨機種子，選取20張影像
    random.seed(42)
    selected_images = random.sample(
        images, min(20, len(images))
    )

    # 執行PCB瑕疵辨識
    results = model.predict(
        source=[str(p) for p in selected_images],
        imgsz=640,
        conf=0.25,
        device=0,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(BASE_DIR / "results"),
        name="PCB_Prediction",
        exist_ok=True
    )

    print("PCB 瑕疵辨識完成！")