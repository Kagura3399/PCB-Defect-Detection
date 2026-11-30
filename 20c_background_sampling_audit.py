"""
20c | Stratified Background Sampling Audit

執行模式：
--stage prepare  建立分層抽樣資料
--stage review   開啟人工審查視窗
--stage analyze  執行穩健性分析
"""

from pathlib import Path
import argparse
import importlib
import hashlib
import json
import time

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# 1. 基本設定
# ==================================================

ROOT = Path(__file__).resolve().parent

RESEARCH = ROOT / "results" / "research_analysis"

SOURCE = (
    RESEARCH
    / "06b_Background_Validation"
    / "01_Prepare"
)

OUT = RESEARCH / "06c_Background_Sampling_Audit"

FINAL = OUT / "Analysis"

REVIEW = OUT / "sample_review.csv"

SEED = 42

TARGET_PATCHES = 300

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

KEY = [
    "Image_ID",
    "ROI_ID",
    "Class_ID"
]

PATCH_KEY = KEY + ["Background_ID"]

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

plt.rcParams["font.family"] = [
    "DFKai-SB",
    "Microsoft JhengHei",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

base = importlib.import_module(
    "20b_background_validation"
)


# ==================================================
# 2. 共用工具
# ==================================================

def save_csv(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_fig(fig, path):

    fig.savefig(
        path,
        dpi=220,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def save_review(df):

    # 先寫入暫存檔，再取代原檔
    # 降低中途關閉造成紀錄損毀的風險

    temp = REVIEW.with_suffix(".tmp")

    save_csv(df, temp)

    temp.replace(REVIEW)


# ==================================================
# 3. 讀取並驗證20b資料
# ==================================================

def load_inputs():

    module20 = base.load_module20()

    (
        detection,
        original,
        plan,
        old_raw,
        maps

    ) = base.load_inputs(module20)

    metadata = json.loads(

        (
            SOURCE / "prepare_metadata.json"
        ).read_text(encoding="utf-8")

    )

    assert metadata["all_texture_checks_passed"]

    v2_path = SOURCE / "v2_patch_features.csv"

    assert metadata["v2_patch_sha256"] == sha256(
        v2_path
    )

    assert metadata["sampling_plan_sha256"] == sha256(

        RESEARCH
        / "06_Background"
        / "background_sampling_plan.csv"

    )

    assert metadata["source15_sha256"] == sha256(

        ROOT / "15_texture_analysis.py"

    )

    assert metadata["source20_sha256"] == sha256(

        ROOT / "20_background_texture.py"

    )

    v2 = read_csv(v2_path)

    scales = read_csv(
        SOURCE / "fixed_feature_scales.csv"
    )

    assert len(plan) == 4538

    assert len(v2) == len(plan)*4

    assert not plan.duplicated(
        PATCH_KEY
    ).any()

    assert not v2.duplicated(
        ["Group"] + PATCH_KEY
    ).any()

    assert len(
        plan[KEY].drop_duplicates()
    ) == 1513

    assert len(original) == 1569

    for group in GROUPS:

        sub = v2[
            v2["Group"] == group
        ]

        check = plan.merge(
            sub,
            on=PATCH_KEY,
            suffixes=("_Plan", "_V2"),
            validate="one_to_one"
        )

        assert len(check) == len(plan)

        for prefix in ["Defect", "BG"]:

            for c in ["X1", "Y1", "X2", "Y2"]:

                name = f"{prefix}_{c}"

                assert np.array_equal(
                    check[f"{name}_Plan"],
                    check[f"{name}_V2"]
                )

    return (
        module20,
        detection,
        original,
        plan,
        v2,
        scales,
        maps
    )


# ==================================================
# 4. 分層隨機抽樣
# ==================================================

def stratified_sample(plan, original):

    rng = np.random.default_rng(SEED)

    roi = plan.groupby(
        KEY,
        as_index=False
    ).size().rename(
        columns={"size": "Patch_Count"}
    )

    roi = roi.merge(

        original[
            KEY + [
                "Class",
                "Size_Group",
                "Relative_Area"
            ]
        ],

        on=KEY,
        validate="one_to_one"

    )

    assert len(roi) == 1513

    roi["Stratum"] = (

        roi["Class"].astype(str)

        + " | "

        + roi["Size_Group"].astype(str)

    )

    mean_patches = roi["Patch_Count"].mean()

    target_roi = int(
        round(TARGET_PATCHES / mean_patches)
    )

    allocation = roi.groupby(
        "Stratum",
        sort=True
    ).size().reset_index(
        name="Population_ROI"
    )

    target_roi = max(
        target_roi,
        len(allocation)
    )

    target_roi = min(
        target_roi,
        len(roi)
    )

    allocation["Ideal_ROI"] = (

        allocation["Population_ROI"]

        / len(roi)

        * target_roi

    )

    # 每個非空分層至少抽取1個ROI
    allocation["Sample_ROI"] = (

        np.floor(
            allocation["Ideal_ROI"]
        ).astype(int).clip(lower=1)

    )

    allocation["Sample_ROI"] = np.minimum(

        allocation["Sample_ROI"],

        allocation["Population_ROI"]

    )

    # 調整至目標ROI數
    while allocation["Sample_ROI"].sum() < target_roi:

        eligible = allocation[

            allocation["Sample_ROI"]

            < allocation["Population_ROI"]

        ]

        priority = (

            eligible["Ideal_ROI"]

            - eligible["Sample_ROI"]

        )

        idx = priority.idxmax()

        allocation.loc[idx, "Sample_ROI"] += 1

    while allocation["Sample_ROI"].sum() > target_roi:

        eligible = allocation[
            allocation["Sample_ROI"] > 1
        ]

        if eligible.empty:
            break

        priority = (

            eligible["Sample_ROI"]

            - eligible["Ideal_ROI"]

        )

        idx = priority.idxmax()

        allocation.loc[idx, "Sample_ROI"] -= 1

    selected = []

    for _, row in allocation.iterrows():

        stratum = row["Stratum"]

        n = int(row["Sample_ROI"])

        candidates = roi[

            roi["Stratum"] == stratum

        ].sort_values(KEY)

        indices = rng.choice(
            len(candidates),
            size=n,
            replace=False
        )

        sub = candidates.iloc[indices].copy()

        sub["Inclusion_Probability"] = (
            n / len(candidates)
        )

        sub["Sampling_Weight"] = (
            len(candidates) / n
        )

        selected.append(sub)

    selected = pd.concat(
        selected,
        ignore_index=True
    )

    assert not selected.duplicated(KEY).any()

    # 保留抽中ROI的所有背景
    sample = plan.merge(

        selected[
            KEY + [
                "Stratum",
                "Inclusion_Probability",
                "Sampling_Weight"
            ]
        ],

        on=KEY,
        validate="many_to_one"

    )

    # 避免重複欄位
    for name in [
        "Class",
        "Size_Group",
        "Relative_Area"
    ]:

        if name not in sample.columns:

            sample = sample.merge(

                selected[KEY + [name]],

                on=KEY,
                validate="many_to_one"

            )

    # 隨機排列審查順序
    sample = sample.sort_values(
        PATCH_KEY
    ).reset_index(drop=True)

    sample = sample.iloc[

        rng.permutation(len(sample))

    ].reset_index(drop=True)

    sample.insert(
        0,
        "Audit_ID",
        np.arange(1, len(sample)+1)
    )

    sample["Review_Status"] = "pending"
    sample["Review_Note"] = ""

    assert len(sample) == selected[
        "Patch_Count"
    ].sum()

    return (
        sample,
        selected,
        allocation
    )


# ==================================================
# 5. Prepare：建立抽樣資料
# ==================================================

def prepare():

    if OUT.exists():

        raise FileExistsError(
            f"輸出資料夾已存在：{OUT}"
        )

    (
        module20,
        detection,
        original,
        plan,
        v2,
        scales,
        maps

    ) = load_inputs()

    sample, selected, allocation = (

        stratified_sample(
            plan,
            original
        )

    )

    OUT.mkdir(parents=True)

    save_csv(
        sample,
        OUT / "sample_manifest.csv"
    )

    save_review(sample)

    save_csv(
        selected,
        OUT / "sampled_roi.csv"
    )

    save_csv(
        allocation,
        OUT / "stratum_allocation.csv"
    )

    metadata = {

        "seed": SEED,

        "target_background_patches":
            TARGET_PATCHES,

        "actual_background_patches":
            len(sample),

        "sampled_roi":
            len(selected),

        "sampled_images":
            selected["Image_ID"].nunique(),

        "population_roi":
            1513,

        "population_background_patches":
            4538,

        "sampling_method":
            "Stratified random ROI sampling "
            "by class and size, without replacement",

        "sampling_unit":
            "Defect ROI with all associated patches",

        "sample_manifest_sha256":
            sha256(
                OUT / "sample_manifest.csv"
            ),

        "v2_patch_sha256":
            sha256(
                SOURCE / "v2_patch_features.csv"
            ),

        "fixed_scales_sha256":
            sha256(
                SOURCE / "fixed_feature_scales.csv"
            ),

        "review_image":
            "A_Original only"

    }

    (
        OUT / "sampling_metadata.json"
    ).write_text(

        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"

    )

    print(
        "\n========== 分層抽樣結果 =========="
    )

    print(
        allocation.to_string(index=False)
    )

    print(
        f"\n抽樣瑕疵ROI：{len(selected)}"
    )

    print(
        f"抽樣背景數：{len(sample)}"
    )

    print(
        f"抽樣影像數："
        f"{selected['Image_ID'].nunique()}"
    )

    print(
        f"背景抽樣比例："
        f"{len(sample)/len(plan)*100:.2f}%"
    )

    print(
        f"\n輸出位置：{OUT}"
    )

    print(
        "\n請執行 --stage review"
    )


# ==================================================
# 6. 審查資料完整性驗證
# ==================================================

def validate_review():

    manifest_path = (
        OUT / "sample_manifest.csv"
    )

    metadata = json.loads(

        (
            OUT / "sampling_metadata.json"
        ).read_text(encoding="utf-8")

    )

    assert metadata[
        "sample_manifest_sha256"
    ] == sha256(manifest_path)

    manifest = read_csv(manifest_path)

    review = read_csv(REVIEW)

    assert len(review) == len(manifest)

    assert not review.duplicated(
        PATCH_KEY
    ).any()

    review = review.sort_values(
        "Audit_ID"
    ).reset_index(drop=True)

    manifest = manifest.sort_values(
        "Audit_ID"
    ).reset_index(drop=True)

    # 除審查欄位外，不允許更改其他資料
    immutable = [

        c for c in manifest.columns

        if c not in [
            "Review_Status",
            "Review_Note"
        ]

    ]

    pd.testing.assert_frame_equal(

        review[immutable],

        manifest[immutable],

        check_dtype=False,

        check_exact=False,

        rtol=1e-10,

        atol=1e-12

    )

    review["Review_Status"] = (

        review["Review_Status"]

        .fillna("pending")

        .astype(str)

        .str.strip()

        .str.lower()

    )

    allowed = {
        "pending",
        "accept",
        "reject",
        "uncertain"
    }

    assert set(
        review["Review_Status"]
    ).issubset(allowed)

    return review


# ==================================================
# 7. OpenCV審查介面
# ==================================================

def fit_image(image, width, height):

    h, w = image.shape[:2]

    scale = min(
        width/w,
        height/h
    )

    nw = max(1, int(w*scale))
    nh = max(1, int(h*scale))

    interpolation = (

        cv2.INTER_AREA

        if scale < 1

        else cv2.INTER_NEAREST

    )

    resized = cv2.resize(

        image,

        (nw, nh),

        interpolation=interpolation

    )

    canvas = np.full(

        (height, width, 3),

        245,

        dtype=np.uint8

    )

    x = (width-nw)//2
    y = (height-nh)//2

    canvas[y:y+nh, x:x+nw] = resized

    return canvas


def put_text(
    image,
    text,
    position,
    scale=0.7,
    color=(35, 35, 35)
):

    cv2.putText(

        image,

        str(text),

        position,

        cv2.FONT_HERSHEY_SIMPLEX,

        scale,

        color,

        2,

        cv2.LINE_AA

    )


BUTTONS = [

    (25, 710, 260, 765, "1: INSIDE", "accept"),

    (280, 710, 515, 765, "2: OUTSIDE", "reject"),

    (535, 710, 770, 765, "3: UNSURE", "uncertain"),

    (790, 710, 980, 765, "BACK", "back"),

    (1000, 710, 1175, 765, "SAVE / EXIT", "exit")

]


def render_screen(
    image,
    row,
    index,
    total,
    completed
):

    canvas = np.full(

        (800, 1200, 3),

        250,

        dtype=np.uint8

    )

    defect = base.get_box(
        row, "Defect"
    )

    background = base.get_box(
        row, "BG"
    )

    base.verify_box(
        defect, image
    )

    base.verify_box(
        background, image
    )

    context = image.copy()

    for box, color in [

        (defect, (60, 60, 230)),

        (background, (255, 180, 0))

    ]:

        x1, y1, x2, y2 = box

        cv2.rectangle(

            context,

            (x1, y1),

            (x2-1, y2-1),

            color,

            3

        )

    bg_crop = base.crop(
        image,
        background
    )

    put_text(

        canvas,

        "PCB Background Sampling Audit",

        (25, 35),

        0.9

    )

    put_text(

        canvas,

        f"Sample {index+1}/{total}   "
        f"Completed: {completed}/{total}",

        (25, 70)

    )

    put_text(

        canvas,

        f"Audit ID: {row['Audit_ID']}   "
        f"Image: {row['Image_ID']}",

        (25, 105),

        0.6

    )

    cv2.rectangle(

        canvas,

        (25, 120),

        (1175, 132),

        (220, 220, 220),

        -1

    )

    progress = int(
        1150*completed/total
    )

    if progress > 0:

        cv2.rectangle(

            canvas,

            (25, 120),

            (25+progress, 132),

            (150, 125, 70),

            -1

        )

    put_text(

        canvas,

        "Original image",

        (25, 165)

    )

    put_text(

        canvas,

        "Background ROI",

        (790, 165)

    )

    canvas[180:650, 25:755] = fit_image(

        context,

        730,

        470

    )

    canvas[180:540, 790:1175] = fit_image(

        bg_crop,

        385,

        360

    )

    put_text(

        canvas,

        "Red: Defect",

        (790, 575),

        0.65,

        (60, 60, 210)

    )

    put_text(

        canvas,

        "Blue: Background",

        (790, 610),

        0.65,

        (210, 120, 0)

    )

    put_text(

        canvas,

        f"Status: {row['Review_Status']}",

        (790, 645),

        0.65

    )

    put_text(

        canvas,

        "Judge PCB boundary only. "
        "Do not infer detection results.",

        (25, 685),

        0.55

    )

    colors = [

        (210, 230, 210),

        (215, 215, 245),

        (220, 230, 240),

        (225, 225, 225),

        (225, 225, 225)

    ]

    for button, color in zip(
        BUTTONS, colors
    ):

        x1, y1, x2, y2, label, action = button

        cv2.rectangle(

            canvas,

            (x1, y1),

            (x2, y2),

            color,

            -1

        )

        cv2.rectangle(

            canvas,

            (x1, y1),

            (x2, y2),

            (150, 150, 150),

            1

        )

        put_text(

            canvas,

            label,

            (x1+12, y1+34),

            0.62

        )

    return canvas


# ==================================================
# 8. Review：執行人工審查
# ==================================================

def review_samples():

    module20 = base.load_module20()

    maps = module20.image_map(
        "A_Original"
    )

    review = validate_review()

    pending = np.flatnonzero(

        review["Review_Status"].to_numpy()

        == "pending"

    )

    if len(pending) == 0:

        print(
            "全部樣本已完成審查。"
        )

        print(
            "請執行 --stage analyze"
        )

        return

    index = int(pending[0])

    window = "PCB Background Audit"

    cv2.namedWindow(
        window,
        cv2.WINDOW_AUTOSIZE
    )

    action_state = {
        "action": None
    }

    def mouse_callback(
        event, x, y, flags, param
    ):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        for button in BUTTONS:

            (
                x1, y1,
                x2, y2,
                label, action
            ) = button

            if x1 <= x <= x2 and y1 <= y <= y2:

                action_state["action"] = action

                break

    cv2.setMouseCallback(
        window,
        mouse_callback
    )

    cache_id = None
    cache_image = None

    print(
        "\n1：板內"
        "\n2：板外"
        "\n3：不確定"
        "\nB：上一個"
        "\nQ / ESC：儲存並離開"
    )

    try:

        while True:

            row = review.iloc[index]

            image_id = row["Image_ID"]

            if image_id != cache_id:

                cache_image = base.read_color(

                    maps[image_id]

                )

                cache_id = image_id

            completed = int(

                (
                    review["Review_Status"]
                    != "pending"
                ).sum()

            )

            canvas = render_screen(

                cache_image,

                row,

                index,

                len(review),

                completed

            )

            cv2.imshow(
                window,
                canvas
            )

            action_state["action"] = None

            action = None

            while action is None:

                key = cv2.waitKey(30)

                try:

                    visible = cv2.getWindowProperty(

                        window,

                        cv2.WND_PROP_VISIBLE

                    )

                except cv2.error:

                    visible = 0

                if visible < 1:

                    action = "exit"
                    break

                if key != -1:

                    key = key & 0xFF

                    key_map = {

                        ord("1"): "accept",

                        ord("2"): "reject",

                        ord("3"): "uncertain",

                        ord("b"): "back",

                        ord("B"): "back",

                        ord("q"): "exit",

                        ord("Q"): "exit",

                        27: "exit"

                    }

                    action = key_map.get(key)

                if action_state["action"]:

                    action = action_state["action"]

            if action == "exit":

                break

            if action == "back":

                index = max(
                    0,
                    index-1
                )

                continue

            review.loc[

                index,
                "Review_Status"

            ] = action

            save_review(review)

            completed = int(

                (
                    review["Review_Status"]
                    != "pending"
                ).sum()

            )

            print(

                f"Audit {row['Audit_ID']}: "
                f"{action} | "
                f"{completed}/{len(review)}"

            )

            if completed == len(review):

                print(
                    "\n全部樣本已完成審查。"
                )

                break

            if index < len(review)-1:

                index += 1

            else:

                index = int(

                    np.flatnonzero(

                        review["Review_Status"]

                        .to_numpy()

                        == "pending"

                    )[0]

                )

    finally:

        save_review(review)

        cv2.destroyAllWindows()

    print(
        "\n========== 目前審查進度 =========="
    )

    print(

        review["Review_Status"]

        .value_counts()

        .to_string()

    )

    print(
        f"\n紀錄已儲存：{REVIEW}"
    )


# ==================================================
# 9. 審查結果摘要
# ==================================================

def review_summary(review):

    rows = []

    categories = [

        ("Overall", "All", review)

    ]

    for variable in [
        "Class",
        "Size_Group",
        "Stratum"
    ]:

        for category, sub in review.groupby(
            variable,
            sort=True
        ):

            categories.append(
                (variable, category, sub)
            )

    for variable, category, sub in categories:

        n = len(sub)

        accepted = int(

            (
                sub["Review_Status"]
                == "accept"
            ).sum()

        )

        rejected = int(

            (
                sub["Review_Status"]
                == "reject"
            ).sum()

        )

        uncertain = int(

            (
                sub["Review_Status"]
                == "uncertain"
            ).sum()

        )

        rows.append({

            "Variable": variable,

            "Category": category,

            "Patches": n,

            "ROI":
                sub[KEY].drop_duplicates().shape[0],

            "Images":
                sub["Image_ID"].nunique(),

            "Accepted": accepted,

            "Rejected": rejected,

            "Uncertain": uncertain,

            "Accepted_Rate": accepted/n,

            "Rejected_Rate": rejected/n,

            "Uncertain_Rate": uncertain/n

        })

    return pd.DataFrame(rows)


# ==================================================
# 10. 抽樣權重描述性估計
# ==================================================

def weighted_review_summary(review):

    weights = review[
        "Sampling_Weight"
    ].to_numpy(dtype=float)

    rows = []

    for status in [
        "accept",
        "reject",
        "uncertain"
    ]:

        indicator = (

            review["Review_Status"]
            == status

        ).to_numpy(dtype=float)

        estimated_total = np.sum(
            weights*indicator
        )

        ratio = (

            estimated_total

            / weights.sum()

        )

        rows.append({

            "Status": status,

            "Observed_Count":
                int(indicator.sum()),

            "Unweighted_Rate":
                float(indicator.mean()),

            "Weighted_Estimated_Count":
                estimated_total,

            "Weighted_Ratio_Estimate":
                ratio

        })

    # 此處只提供設計權重點估計
    # 不提供忽略群聚的普通二項信賴區間

    return pd.DataFrame(rows)


# ==================================================
# 11. 圖表：人工審查結果
# ==================================================

def plot_review(summary):

    overall = summary[

        summary["Variable"] == "Overall"

    ].iloc[0]

    values = [

        overall["Accepted"],

        overall["Rejected"],

        overall["Uncertain"]

    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(

        [
            "Inside PCB",
            "Outside PCB",
            "Uncertain"
        ],

        values,

        color=[
            "0.25",
            "0.55",
            "0.8"
        ]

    )

    for bar, n in zip(
        bars, values
    ):

        ax.text(

            bar.get_x()+bar.get_width()/2,

            n,

            f"{n}\n"
            f"({n/sum(values)*100:.1f}%)",

            ha="center",

            va="bottom"

        )

    ax.set_ylim(
        0,
        max(values)*1.25+1
    )

    ax.set_ylabel(
        "Background Patches"
    )

    ax.set_title(
        "背景抽樣人工審查結果"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    save_fig(

        fig,

        FINAL / "Fig01_Review_Result.png"

    )


def plot_class_review(summary):

    sub = summary[

        summary["Variable"] == "Class"

    ].set_index("Category")

    table = sub[

        [
            "Accepted_Rate",
            "Rejected_Rate",
            "Uncertain_Rate"
        ]

    ]*100

    table.columns = [
        "Inside",
        "Outside",
        "Uncertain"
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    table.plot.barh(

        stacked=True,

        ax=ax,

        color=[
            "0.25",
            "0.55",
            "0.8"
        ]

    )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Percentage (%)")

    ax.set_ylabel("")

    ax.set_title(
        "各瑕疵類別之背景審查結果"
    )

    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    save_fig(

        fig,

        FINAL / "Fig02_Class_Review.png"

    )


# ==================================================
# 12. 圖表：穩健性比較
# ==================================================

def plot_robustness(stats):

    sub = stats[

        stats["Metric"]

        == "Delta_Feature_Distance"

    ]

    versions = [

        "V2_Sampled_All",

        "V2_Common_ROI",

        "V3_Accepted"

    ]

    labels = [

        "Sampled all",

        "Common ROI before",

        "Common ROI after"

    ]

    offsets = [-0.22, 0, 0.22]

    colors = ["0.7", "0.45", "0.1"]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for version, label, offset, color in zip(

        versions,
        labels,
        offsets,
        colors

    ):

        table = sub[

            sub["Version"] == version

        ].set_index("Group").reindex(
            GROUPS[1:]
        )

        y = np.arange(3)+offset

        ax.hlines(

            y,

            table["CI_Lower"],

            table["CI_Upper"],

            color=color,

            linewidth=2

        )

        ax.scatter(

            table["Mean_Difference"],

            y,

            color=color,

            s=40,

            label=label

        )

    ax.axvline(

        0,

        color="black",

        linestyle="--",

        linewidth=1

    )

    ax.set_yticks(
        range(3),
        SHORT[1:]
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Paired Feature Distance Difference"
    )

    ax.set_title(
        "背景人工審查前後之特徵距離比較"
    )

    ax.legend(
        frameon=False
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    save_fig(

        fig,

        FINAL / "Fig03_Distance_Robustness.png"

    )


def plot_gap_changes(stats):

    metrics = [

        "Delta_AbsGap_Contrast",

        "Delta_AbsGap_Entropy",

        "Delta_Feature_Distance"

    ]

    fig, axes = plt.subplots(

        1, 3,

        figsize=(15, 5)

    )

    for ax, metric in zip(
        axes, metrics
    ):

        sub = stats[

            stats["Metric"] == metric

        ]

        if sub.empty:

            ax.text(

                0.5, 0.5,

                "Metric unavailable",

                ha="center",

                transform=ax.transAxes

            )

            ax.set_title(metric)

            continue

        table = sub.pivot(

            index="Group",

            columns="Version",

            values="Mean_Difference"

        ).reindex(

            index=GROUPS[1:],

            columns=[
                "V2_Common_ROI",
                "V3_Accepted"
            ]

        )

        table.columns = [
            "Before",
            "After"
        ]

        table.plot.bar(

            ax=ax,

            color=["0.65", "0.2"]

        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.set_xticklabels(

            SHORT[1:],

            rotation=20

        )

        ax.set_xlabel("")

        ax.set_title(

            metric.replace(
                "Delta_", ""
            )

        )

        ax.grid(
            axis="y",
            alpha=0.2
        )

    fig.suptitle(
        "共同瑕疵樣本之特徵差異穩健性"
    )

    fig.tight_layout()

    save_fig(

        fig,

        FINAL / "Fig04_Feature_Gap_Robustness.png"

    )


# ==================================================
# 13. Analyze：審查後統計分析
# ==================================================

def analyze():

    start = time.perf_counter()

    if FINAL.exists():

        raise FileExistsError(
            f"分析資料夾已存在：{FINAL}"
        )

    review = validate_review()

    if (

        review["Review_Status"]
        == "pending"

    ).any():

        raise RuntimeError(

            "尚有未完成的人工審查，"
            "請先執行 --stage review"

        )

    (
        module20,
        detection,
        original,
        plan,
        v2,
        scales,
        maps

    ) = load_inputs()

    metadata = json.loads(

        (
            OUT / "sampling_metadata.json"
        ).read_text(encoding="utf-8")

    )

    assert metadata[
        "v2_patch_sha256"
    ] == sha256(

        SOURCE / "v2_patch_features.csv"

    )

    assert metadata[
        "fixed_scales_sha256"
    ] == sha256(

        SOURCE / "fixed_feature_scales.csv"

    )

    sample_keys = review[PATCH_KEY]

    accepted_keys = review[

        review["Review_Status"] == "accept"

    ][PATCH_KEY]

    if accepted_keys.empty:

        raise RuntimeError(
            "沒有通過人工審查的背景。"
        )

    sampled = v2.merge(

        sample_keys,

        on=PATCH_KEY,

        validate="many_to_one"

    )

    accepted = v2.merge(

        accepted_keys,

        on=PATCH_KEY,

        validate="many_to_one"

    )

    assert len(sampled) == len(review)*4

    assert len(accepted) == len(accepted_keys)*4

    common_roi = accepted[KEY].drop_duplicates()

    common_before = sampled.merge(

        common_roi,

        on=KEY,

        validate="many_to_one"

    )

    datasets = [

        (
            "V2_Sampled_All",
            sampled
        ),

        (
            "V2_Common_ROI",
            common_before
        ),

        (
            "V3_Accepted",
            accepted
        )

    ]

    FINAL.mkdir(parents=True)

    all_stats = []
    all_summary = []
    all_samples = []

    for version, raw in datasets:

        print(
            f"\n========== {version} =========="
        )

        raw = base.apply_fixed_scale(
            raw,
            scales
        )

        roi = module20.aggregate_roi(

            raw,

            detection

        )

        paired = module20.build_paired(
            roi
        )

        # 沿用20b相同的亂數起點
        module20.rng = np.random.default_rng(
            SEED
        )

        stats = module20.run_statistics(
            paired
        )

        summary = module20.build_summary(
            roi
        )

        stats.insert(
            0, "Version", version
        )

        summary.insert(
            0, "Version", version
        )

        save_csv(

            roi,

            FINAL / f"{version}_roi.csv"

        )

        save_csv(

            paired,

            FINAL / f"{version}_paired.csv"

        )

        all_stats.append(stats)

        all_summary.append(summary)

        all_samples.append({

            "Version": version,

            "ROI":
                raw[KEY].drop_duplicates().shape[0],

            "Patches":
                raw[PATCH_KEY]
                .drop_duplicates().shape[0],

            "Images":
                raw["Image_ID"].nunique()

        })

    stats = pd.concat(

        all_stats,

        ignore_index=True

    )

    summary = pd.concat(

        all_summary,

        ignore_index=True

    )

    samples = pd.DataFrame(
        all_samples
    )

    # 驗證審查前後使用相同瑕疵ROI
    before_keys = set(

        map(

            tuple,

            common_before[KEY]

            .drop_duplicates()

            .to_numpy()

        )

    )

    after_keys = set(

        map(

            tuple,

            accepted[KEY]

            .drop_duplicates()

            .to_numpy()

        )

    )

    assert before_keys == after_keys

    review_stats = review_summary(
        review
    )

    weighted = weighted_review_summary(
        review
    )

    save_csv(

        stats,

        FINAL / "audit_paired_statistics.csv"

    )

    save_csv(

        summary,

        FINAL / "audit_feature_summary.csv"

    )

    save_csv(

        samples,

        FINAL / "audit_sample_summary.csv"

    )

    save_csv(

        review_stats,

        FINAL / "audit_review_summary.csv"

    )

    save_csv(

        weighted,

        FINAL / "audit_weighted_review_summary.csv"

    )

    save_csv(

        review,

        FINAL / "completed_sample_review.csv"

    )

    # 各組審查前後的平均配對差異
    comparison = stats[

        stats["Version"].isin([

            "V2_Common_ROI",

            "V3_Accepted"

        ])

    ].pivot(

        index=["Group", "Metric"],

        columns="Version",

        values="Mean_Difference"

    ).reset_index()

    comparison["Audit_Difference"] = (

        comparison["V3_Accepted"]

        - comparison["V2_Common_ROI"]

    )

    comparison["Same_Direction"] = (

        np.sign(

            comparison["V3_Accepted"]

        )

        == np.sign(

            comparison["V2_Common_ROI"]

        )

    )

    save_csv(

        comparison,

        FINAL / "audit_direction_comparison.csv"

    )

    # 與完整V2結果比較
    full_v2 = read_csv(

        SOURCE / "v2_paired_statistics.csv"

    )

    full_v2.insert(
        0, "Version", "V2_Full"
    )

    combined = pd.concat(

        [full_v2, stats],

        ignore_index=True

    )

    save_csv(

        combined,

        FINAL / "full_vs_sample_statistics.csv"

    )

    plot_review(review_stats)

    plot_class_review(review_stats)

    plot_robustness(stats)

    plot_gap_changes(stats)

    final_metadata = {

        "seed": SEED,

        "review_sha256":
            sha256(REVIEW),

        "reviewed_patches":
            len(review),

        "accepted_patches":
            len(accepted_keys),

        "sampled_roi":
            review[KEY]
            .drop_duplicates().shape[0],

        "common_roi":
            len(common_roi),

        "review_status_counts":

            review["Review_Status"]

            .value_counts()

            .to_dict(),

        "statistical_scope":

            "Unweighted paired analysis "
            "of audited subset",

        "weighted_review_summary":

            "Design-weighted descriptive "
            "ratio estimates only",

        "fixed_scale":

            "V2 Original pooled SD",

        "limitations": [

            "Manual review is performed "
            "by one reviewer.",

            "PCB interior does not guarantee "
            "defect-free background.",

            "Sampling is stratified by class "
            "and size at ROI level.",

            "Subset texture statistics are "
            "not population-wide estimates.",

            "Weighted review ratios have "
            "no design-based confidence intervals.",

            "Common ROI comparison controls "
            "ROI composition, not patch composition.",

            "Rejected and uncertain patches "
            "are removed without replacement.",

            "Significance may change due "
            "to reduced sample size.",

            "Same direction does not prove "
            "statistical equivalence.",

            "Audit remains exploratory.",

            "Residual cross-split similarity "
            "has not been fully excluded."

        ]

    }

    (
        FINAL / "run_metadata.json"
    ).write_text(

        json.dumps(

            final_metadata,

            indent=2,

            ensure_ascii=False

        ),

        encoding="utf-8"

    )

    print(
        "\n========== 人工審查結果 =========="
    )

    print(

        review_stats[

            review_stats["Variable"]
            == "Overall"

        ].round(6).to_string(index=False)

    )

    print(
        "\n========== 加權描述性估計 =========="
    )

    print(

        weighted.round(6)

        .to_string(index=False)

    )

    print(
        "\n========== 樣本數比較 =========="
    )

    print(
        samples.to_string(index=False)
    )

    print(
        "\n========== 綜合距離穩健性 =========="
    )

    print(

        combined[

            combined["Metric"]

            == "Delta_Feature_Distance"

        ].round(6).to_string(index=False)

    )

    print(
        "\n========== 變化方向比較 =========="
    )

    print(

        comparison[

            comparison["Metric"]

            == "Delta_Feature_Distance"

        ].round(6).to_string(index=False)

    )

    print(
        "\n========== 實驗完成 =========="
    )

    print(

        f"運算時間："
        f"{(time.perf_counter()-start)/60:.2f}分鐘"

    )

    print(
        f"輸出位置：{FINAL}"
    )


# ==================================================
# 14. 主程式
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--stage",

        choices=[
            "prepare",
            "review",
            "analyze"
        ],

        default="prepare"

    )

    args = parser.parse_args()

    if args.stage == "prepare":

        prepare()

    elif args.stage == "review":

        review_samples()

    else:

        analyze()


if __name__ == "__main__":

    main()
