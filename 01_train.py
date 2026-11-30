from ultralytics import YOLO
from pathlib import Path

if __name__ == "__main__":

    # 設定專案資料夾路徑
    BASE_DIR = Path(__file__).resolve().parent

    # 載入 YOLO26s 預訓練模型
    model = YOLO(str(BASE_DIR / "yolo26s.pt"))

    # PCB 瑕疵辨識模型訓練
    results = model.train(
        data=str(BASE_DIR / "dataset" / "data.yaml"),
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        patience=20,
        optimizer="auto",
        seed=42,
        amp=True,
        plots=True,
        project=str(BASE_DIR / "results"),
        name="PCB_YOLO26s_Baseline"
    )

    print("PCB 瑕疵辨識模型訓練完成！")