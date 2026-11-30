from pathlib import Path
import pandas as pd
import yaml
import numpy as np

# 設定資料夾路徑
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "results" / "Dataset_Analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 讀取瑕疵類別名稱
with open(
    DATA_DIR / "data.yaml",
    "r",
    encoding="utf-8"
) as f:
    config = yaml.safe_load(f)

names = config["names"]

# 資料集分組
splits = ["train", "valid", "test"]

records = []
format_records = []
issues = []

for split in splits:

    image_dir = DATA_DIR / split / "images"
    label_dir = DATA_DIR / split / "labels"

    images = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in
        [".jpg", ".jpeg", ".png"]
    ])

    counts = [0] * len(names)

    box_count = 0
    polygon_count = 0
    invalid_count = 0
    missing_count = 0
    duplicate_count = 0

    print(f"\n開始統計：{split}")

    for image_path in images:

        label_path = (
            label_dir /
            f"{image_path.stem}.txt"
        )

        if not label_path.exists():

            missing_count += 1

            issues.append({
                "Split": split,
                "File": label_path.name,
                "Issue": "Missing label file"
            })

            continue

        lines = label_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        seen = set()

        for line in lines:

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            try:

                class_id = int(parts[0])

                if not 0 <= class_id < len(names):
                    raise ValueError("Invalid class ID")

                coords = [
                    float(x) for x in parts[1:]
                ]

                if not all(
                    np.isfinite(x) and 0 <= x <= 1
                    for x in coords
                ):
                    raise ValueError("Invalid coordinates")

                # 重複標註檢查
                key = (class_id, *coords)

                if key in seen:

                    duplicate_count += 1

                    issues.append({
                        "Split": split,
                        "File": label_path.name,
                        "Issue": "Duplicate annotation"
                    })

                    continue

                seen.add(key)

                # 判斷標註格式
                if len(coords) == 4:

                    box_count += 1

                elif (
                    len(coords) >= 6
                    and len(coords) % 2 == 0
                ):

                    polygon_count += 1

                    issues.append({
                        "Split": split,
                        "File": label_path.name,
                        "Issue": "Polygon annotation"
                    })

                else:
                    raise ValueError("Invalid label format")

                counts[class_id] += 1

            except (ValueError, IndexError) as e:

                invalid_count += 1

                issues.append({
                    "Split": split,
                    "File": label_path.name,
                    "Issue": str(e)
                })

    # 儲存各類別統計
    for class_id, count in enumerate(counts):

        records.append({
            "Split": split,
            "Class": names[class_id],
            "Instances": count
        })

    # 儲存標註格式統計
    format_records.append({
        "Split": split,
        "Images": len(images),
        "Bounding_Box": box_count,
        "Polygon": polygon_count,
        "Invalid": invalid_count,
        "Duplicate": duplicate_count,
        "Missing_Label": missing_count
    })

    print("影像數量：", len(images))
    print("矩形框標註：", box_count)
    print("多邊形標註：", polygon_count)
    print("無效標註：", invalid_count)

# 整理類別分布
df = pd.DataFrame(records)

distribution = df.pivot(
    index="Class",
    columns="Split",
    values="Instances"
)

distribution = distribution[
    ["train", "valid", "test"]
]

distribution["Total"] = distribution.sum(axis=1)

distribution = distribution.reindex(
    [names[i] for i in range(len(names))]
)

# 輸出類別分布統計
distribution.to_csv(
    OUTPUT_DIR / "class_distribution.csv",
    encoding="utf-8-sig"
)

# 輸出標註格式統計
format_df = pd.DataFrame(format_records)

format_df.to_csv(
    OUTPUT_DIR / "annotation_format.csv",
    index=False,
    encoding="utf-8-sig"
)

# 輸出需要進一步檢查的標註
pd.DataFrame(
    issues,
    columns=["Split", "File", "Issue"]
).to_csv(
    OUTPUT_DIR / "annotation_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n各類別瑕疵標註數量：")
print(distribution)

print("\n標註格式統計：")
print(format_df.to_string(index=False))

print("\n資料集統計完成！")
print("結果儲存位置：", OUTPUT_DIR)