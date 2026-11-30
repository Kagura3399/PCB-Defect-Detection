import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import random

# 專案資料夾設定
BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "dataset" / "valid" / "images"
OUTPUT_DIR = BASE_DIR / "results" / "Preprocess_Preview"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Gaussian Blur 高斯模糊
def gaussian_blur(image):
    return cv2.GaussianBlur(image, (5, 5), 0)


# CLAHE 局部對比度增強
def apply_clahe(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))

    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


# 讀取驗證集影像
images = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

# 固定隨機種子，抽取5張影像
random.seed(42)
selected_images = random.sample(
    images, min(5, len(images))
)

for index, image_path in enumerate(selected_images, 1):

    # 支援Windows中文路徑
    image = cv2.imdecode(
        np.fromfile(str(image_path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        print("無法讀取：", image_path.name)
        continue

    # A組：原始影像
    original = image.copy()

    # B組：Gaussian Blur
    gaussian = gaussian_blur(image)

    # C組：CLAHE
    clahe = apply_clahe(image)

    # D組：Gaussian Blur + CLAHE
    combined = apply_clahe(gaussian)

    # 四組影像比較
    processed_images = [
        original,
        gaussian,
        clahe,
        combined
    ]

    titles = [
        "A. Original",
        "B. Gaussian Blur",
        "C. CLAHE",
        "D. Gaussian + CLAHE"
    ]

    fig, axes = plt.subplots(
        1, 4, figsize=(12, 3.5)
    )

    for ax, img, title in zip(
        axes, processed_images, titles
    ):

        ax.imshow(cv2.cvtColor(
            img, cv2.COLOR_BGR2RGB
        ))

        ax.set_title(title, fontsize=12)
        ax.axis("off")

    plt.tight_layout()

    # 儲存比較影像
    output_path = OUTPUT_DIR / f"Comparison_{index:02d}.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("完成：", output_path.name)

print("四組影像前處理比較完成！")