from pathlib import Path
from datetime import datetime
import zipfile
import hashlib
import json
import csv
import re

# =========================================================
# 01. 路徑設定
# =========================================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESEARCH = RESULTS / "research_analysis"

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT = ROOT / "report_packages" / TIMESTAMP
OUTPUT.mkdir(parents=True, exist_ok=True)

# 單一檔案最大容量：100 MB
MAX_FILE_SIZE = 100 * 1024 * 1024

# 每個壓縮分卷的原始檔案容量上限：80 MB
MAX_PACKAGE_SIZE = 80 * 1024 * 1024

# 允許納入的檔案類型
ALLOWED_EXTENSIONS = {
    ".csv", ".json", ".yaml", ".yml",
    ".txt", ".md", ".log",
    ".png", ".jpg", ".jpeg", ".webp",
    ".svg", ".pdf",
    ".xlsx", ".docx", ".pptx",
    ".py", ".html"
}

# 不納入的資料夾
EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    ".streamlit",
    "node_modules",
    "weights",
    "cache",
    "crops",
    "review_sheets",
    "review_pages",
    "contact_sheets"
}

# 敏感檔案名稱
SENSITIVE_NAMES = {
    ".env",
    "secrets.toml",
    "credentials.json",
    "token.json",
    "api_key.txt",
    "config_private.py"
}

# 偵測可能存在的 API Key 或密碼
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{15,}"),
    re.compile(
        r"""(?i)(?:api[_-]?key|password|secret|access_token)"""
        r"""\s*[:=]\s*["'][^"'\r\n]{8,}["']"""
    ),
    re.compile(r"-----BEGIN .*PRIVATE KEY-----")
]

MANIFEST = []
SKIPPED = []
MISSING = []


# =========================================================
# 02. 檔案安全檢查
# =========================================================

def contains_secret(path):

    text_extensions = {
        ".py", ".json", ".yaml", ".yml",
        ".txt", ".md", ".html", ".log", ".csv"
    }

    if path.suffix.lower() not in text_extensions:
        return False

    try:
        content = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        return any(
            pattern.search(content)
            for pattern in SECRET_PATTERNS
        )

    except OSError:
        return True


def should_include(path):

    if not path.is_file():
        return False, "Not a file"

    if path.is_symlink():
        return False, "Symbolic link"

    if path.name.lower() in SENSITIVE_NAMES:
        return False, "Sensitive filename"

    if path.name.lower().startswith(".env"):
        return False, "Environment file"

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False, "Excluded file type"

    relative = path.relative_to(ROOT)

    if any(
        part.lower() in EXCLUDED_DIRS
        for part in relative.parts[:-1]
    ):
        return False, "Excluded directory"

    # 排除大量人工審查工作表
    if re.search(
        r"(review[_-]?sheet|review[_-]?page|sheet[_-]?\d+)",
        path.stem,
        re.IGNORECASE
    ):
        return False, "Bulk review sheet"

    if path.stat().st_size > MAX_FILE_SIZE:
        return False, "File exceeds size limit"

    if contains_secret(path):
        return False, "Possible sensitive content"

    return True, ""


# =========================================================
# 03. 搜尋指定資料夾
# =========================================================

def collect_directory(directory, include_images=True):

    if not directory.exists():
        MISSING.append(str(directory))
        return []

    files = []

    for path in sorted(directory.rglob("*")):

        if not path.is_file():
            continue

        if not include_images and path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp"
        }:
            continue

        allowed, reason = should_include(path)

        if allowed:
            files.append(path)
        else:
            SKIPPED.append({
                "File": str(path.relative_to(ROOT)),
                "Reason": reason
            })

    return files


def collect_file(path):

    if not path.exists():
        MISSING.append(str(path))
        return []

    allowed, reason = should_include(path)

    if allowed:
        return [path]

    SKIPPED.append({
        "File": str(path.relative_to(ROOT)),
        "Reason": reason
    })

    return []


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =========================================================
# 04. 分卷壓縮
# =========================================================

def create_zip(package_name, files):

    files = sorted(set(files))

    if not files:
        print(f"[EMPTY] {package_name}")
        return

    batches = []
    current = []
    current_size = 0

    for path in files:

        size = path.stat().st_size

        if current and current_size + size > MAX_PACKAGE_SIZE:
            batches.append(current)
            current = []
            current_size = 0

        current.append(path)
        current_size += size

    if current:
        batches.append(current)

    for index, batch in enumerate(batches, start=1):

        if len(batches) == 1:
            filename = f"{package_name}.zip"
        else:
            filename = f"{package_name}_Part{index:02d}.zip"

        zip_path = OUTPUT / filename

        with zipfile.ZipFile(
            zip_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6
        ) as archive:

            for path in batch:

                relative = path.relative_to(ROOT).as_posix()

                archive.write(path, arcname=relative)

                MANIFEST.append({
                    "Package": filename,
                    "File": relative,
                    "Bytes": path.stat().st_size,
                    "SHA256": sha256_file(path)
                })

        # 驗證 ZIP 完整性
        with zipfile.ZipFile(zip_path, "r") as archive:
            damaged = archive.testzip()

            if damaged is not None:
                raise RuntimeError(
                    f"ZIP verification failed: {damaged}"
                )

        size_mb = zip_path.stat().st_size / (1024 ** 2)

        print(
            f"[OK] {filename} | "
            f"{len(batch)} files | "
            f"{size_mb:.2f} MB"
        )


# =========================================================
# 05. 第一類：資料集品質與重建
# =========================================================

print("\n========== 01 Dataset ==========")

files = []

if RESULTS.exists():

    for directory in sorted(RESULTS.iterdir()):

        if (
            directory.is_dir()
            and directory.name.startswith("Dataset_")
        ):
            files += collect_directory(directory)

# 保留資料集設定，不壓縮全部原始影像
for name in [
    "dataset",
    "dataset_v2",
    "dataset_v3",
    "dataset_final"
]:
    files += collect_file(ROOT / name / "data.yaml")

create_zip(
    "01_資料集建置與品質檢核",
    files
)


# =========================================================
# 06. 第二類：模型訓練與辨識效能
# =========================================================

print("\n========== 02 Model ==========")

files = []

model_dirs = [
    "PCB_YOLO26s_Baseline",
    "PCB_YOLO26s_Final_Exploratory",
    "Comparison_V1_Final",
    "Evaluation",
    "Evaluation_Final",
    "Error_Analysis",
    "Error_Analysis_Final"
]

for name in model_dirs:
    files += collect_directory(RESULTS / name)

create_zip(
    "02_模型訓練與辨識效能",
    files
)


# =========================================================
# 07. 第三類：基礎研究分析
# =========================================================

print("\n========== 03 Research ==========")

files = []

basic_dirs = [
    "01_Texture",
    "02_Detection",
    "03_Statistics",
    "04_Cases"
]

for name in basic_dirs:
    files += collect_directory(RESEARCH / name)

create_zip(
    "03_影像紋理與統計分析",
    files
)


# =========================================================
# 08. 第四類：進階研究分析
# =========================================================

print("\n========== 04 Advanced Research ==========")

files = []

advanced_dirs = [
    "05_Threshold",
    "06_Background",
    "06c_Background_Sampling_Audit",
    "07_Deep_Features",
    "08_Multivariate"
]

for name in advanced_dirs:
    files += collect_directory(RESEARCH / name)

# 20b 僅保留數值資料及正式圖表
validation_dir = (
    RESEARCH
    / "06b_Background_Validation"
    / "01_Prepare"
)

if validation_dir.exists():

    for path in sorted(validation_dir.iterdir()):

        if path.is_file():
            files += collect_file(path)

else:
    MISSING.append(str(validation_dir))

create_zip(
    "04_進階研究實驗",
    files
)


# =========================================================
# 09. 第五類：研究程式與系統實作
# =========================================================

print("\n========== 05 Source Code ==========")

files = []

for path in sorted(ROOT.glob("*.py")):

    # 排除本次匯出程式與 API 測試程式
    if path.name in {
        Path(__file__).name,
        "test_api_setup.py"
    }:
        continue

    files += collect_file(path)

for name in [
    "requirements.txt",
    "README.md",
    "pyproject.toml"
]:

    path = ROOT / name

    if path.exists():
        files += collect_file(path)

create_zip(
    "05_研究程式與系統實作",
    files
)


# =========================================================
# 10. 第六類：外部測試與應用
# =========================================================

print("\n========== 06 Applications ==========")

files = []

keywords = [
    "external",
    "inspection",
    "quality",
    "ai_report",
    "report",
    "streamlit",
    "system",
    "demo"
]

if RESULTS.exists():

    for directory in sorted(RESULTS.iterdir()):

        if not directory.is_dir():
            continue

        name = directory.name.lower()

        if any(word in name for word in keywords):
            files += collect_directory(directory)

create_zip(
    "06_外部測試與應用成果",
    files
)


# =========================================================
# 11. 輸出檔案清單與檢查紀錄
# =========================================================

def write_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


write_csv(
    OUTPUT / "00_file_manifest.csv",
    MANIFEST,
    ["Package", "File", "Bytes", "SHA256"]
)

write_csv(
    OUTPUT / "00_skipped_files.csv",
    SKIPPED,
    ["File", "Reason"]
)

zip_files = sorted(OUTPUT.glob("*.zip"))

summary = {
    "Project": "PCB Defect Detection",
    "Export_Time": datetime.now().isoformat(),
    "Package_Count": len(zip_files),
    "Included_File_Count": len(MANIFEST),
    "Skipped_File_Count": len(SKIPPED),
    "Missing_Paths": sorted(set(MISSING)),
    "Packages": [
        {
            "Name": path.name,
            "Size_MB": round(
                path.stat().st_size / (1024 ** 2), 2
            )
        }
        for path in zip_files
    ]
}

with (OUTPUT / "00_export_summary.json").open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=4
    )


# =========================================================
# 12. 最終結果
# =========================================================

print("\n========== Export Complete ==========")

print(f"ZIP packages: {len(zip_files)}")
print(f"Included files: {len(MANIFEST)}")
print(f"Skipped files: {len(SKIPPED)}")

total_mb = sum(
    path.stat().st_size
    for path in zip_files
) / (1024 ** 2)

print(f"Total ZIP size: {total_mb:.2f} MB")

print("\nMissing paths:")

if MISSING:
    for path in sorted(set(MISSING)):
        print(f"  - {path}")
else:
    print("  None")

print("\nOutput directory:")
print(OUTPUT)

print("\nPlease review the packages before uploading.")
