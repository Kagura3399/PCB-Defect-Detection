import cv2
import numpy as np
import shutil
import yaml
import time
import pandas as pd
from pathlib import Path

# 專案資料夾設定
BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "dataset" / "test" / "images"
LABEL_DIR = BASE_DIR / "dataset" / "test" / "labels"

OUTPUT_DIR = BASE_DIR / "experiments"

# Gaussian Blur
def gaussian_blur(image):
    return cv2.GaussianBlur(image, (5, 5), 0)


# CLAHE
def apply_clahe(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))

    return cv2.cvtColor(
        enhanced, cv2.COLOR_LAB2BGR
    )


# 四組實驗方法
methods = {
    "A_Original": lambda img: img.copy(),
    "B_Gaussian": gaussian_blur,
    "C_CLAHE": apply_clahe,
    "D_Combined": lambda img:
        apply_clahe(gaussian_blur(img))
}

# 讀取原始類別設定
with open(
    BASE_DIR / "dataset" / "data.yaml",
    "r",
    encoding="utf-8"
) as f:
    original_yaml = yaml.safe_load(f)

# 讀取測試影像
images = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if len(images) != 440:
    raise ValueError(
        f"測試集應有440張，目前有{len(images)}張"
    )

if len({p.stem for p in images}) != len(images):
    raise ValueError("影像檔名重複，請先檢查資料集")

timing_records = []

# 依序建立四組實驗資料
for group_name, method in methods.items():

    group_dir = OUTPUT_DIR / group_name

    image_output = group_dir / "images"
    label_output = group_dir / "labels"

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    print(f"\n開始建立：{group_name}")

    for index, image_path in enumerate(images, 1):

        # 讀取影像，支援中文路徑
        image = cv2.imdecode(
            np.fromfile(
                str(image_path),
                dtype=np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError(
                f"無法讀取影像：{image_path}"
            )

        # 記錄前處理時間
        start = time.perf_counter()

        processed = method(image)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        timing_records.append({
            "Group": group_name,
            "Image": image_path.name,
            "Preprocess_ms": elapsed
        })

        # 統一使用PNG，避免JPEG二次壓縮
        save_path = (
            image_output /
            f"{image_path.stem}.png"
        )

        success, encoded = cv2.imencode(
            ".png", processed
        )

        if not success:
            raise RuntimeError("影像儲存失敗")

        encoded.tofile(str(save_path))

        # 複製原始人工標註
        label_path = (
            LABEL_DIR /
            f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(
                f"缺少標註：{label_path}"
            )

        shutil.copy2(
            label_path,
            label_output / label_path.name
        )

        if index % 50 == 0 or index == len(images):
            print(f"{index}/{len(images)}")

    # 建立模型評估用YAML
    data_config = {
        "path": group_dir.resolve().as_posix(),
        "train": "images",
        "val": "images",
        "test": "images",
        "nc": original_yaml["nc"],
        "names": original_yaml["names"]
    }

    with open(
        group_dir / "data.yaml",
        "w",
        encoding="utf-8"
    ) as f:
        yaml.safe_dump(
            data_config,
            f,
            allow_unicode=True,
            sort_keys=False
        )

    print(f"{group_name} 建立完成！")

# 儲存影像前處理時間
df = pd.DataFrame(timing_records)

df.to_csv(
    OUTPUT_DIR / "preprocess_time.csv",
    index=False,
    encoding="utf-8-sig"
)

# 計算各組平均前處理時間
summary = df.groupby("Group")[
    "Preprocess_ms"
].mean()

print("\n各組平均前處理時間（ms）：")
print(summary)

print("\n四組正式實驗資料集建立完成！")