from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# 1. 基本設定
# ==================================================

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "results" / "research_analysis"
    / "02_Detection"
)

OUT = (
    ROOT / "results" / "research_analysis"
    / "03_Statistics"
)

GROUPS = [
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined"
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

SEED = 42
N_BOOT = 5000
N_PERM = 10000

rng = np.random.default_rng(SEED)

plt.rcParams["font.family"] = [
    "DFKai-SB",
    "Microsoft JhengHei",
    "DejaVu Sans"
]

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12


# ==================================================
# 2. 共用函式
# ==================================================

def save_csv(df, filename):
    df.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig"
    )


def save_fig(fig, filename):
    fig.tight_layout()
    fig.savefig(
        OUT / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)


def holm_adjust(pvalues):

    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(p), np.nan)

    valid = np.where(np.isfinite(p))[0]

    if len(valid) == 0:
        return adjusted

    order = valid[np.argsort(p[valid])]

    corrected = (
        p[order]
        * (len(order) - np.arange(len(order)))
    )

    corrected = np.minimum(
        np.maximum.accumulate(corrected),
        1.0
    )

    adjusted[order] = corrected

    return adjusted


# ==================================================
# 3. 影像群聚配對分析
# ==================================================

def cluster_paired_test(df, column):

    sub = df[
        ["Image_ID", column]
    ].dropna()

    agg = sub.groupby("Image_ID")[column].agg(
        ["sum", "count"]
    )

    sums = agg["sum"].to_numpy(dtype=float)
    counts = agg["count"].to_numpy(dtype=float)

    n = len(agg)

    if n < 2:
        return {
            "Instances": len(sub),
            "Images": n,
            "Mean_Difference": np.nan,
            "CI_Lower": np.nan,
            "CI_Upper": np.nan,
            "P_Value": np.nan
        }

    observed = sums.sum() / counts.sum()

    # 以整張影像為單位重抽樣
    indices = rng.integers(
        0, n,
        size=(N_BOOT, n)
    )

    boot = (
        sums[indices].sum(axis=1)
        / counts[indices].sum(axis=1)
    )

    lower, upper = np.quantile(
        boot,
        [0.025, 0.975]
    )

    # 影像層級配對符號置換
    # 假設虛無假設下配對方向可交換
    signs = rng.choice(
        [-1, 1],
        size=(N_PERM, n)
    )

    perm = (
        signs @ sums
        / counts.sum()
    )

    pvalue = (
        np.sum(
            np.abs(perm)
            >= abs(observed) - 1e-12
        ) + 1
    ) / (N_PERM + 1)

    return {
        "Instances": len(sub),
        "Images": n,
        "Mean_Difference": observed,
        "CI_Lower": lower,
        "CI_Upper": upper,
        "P_Value": pvalue
    }


# ==================================================
# 4. 紋理變化與漏檢效果量
# ==================================================

def feature_effect(df, feature):

    col = f"Delta_{feature}"

    sub = df.loc[
        df["Transition"].isin([
            "TP_to_TP",
            "TP_to_FN"
        ]),
        ["Image_ID", "Transition", col]
    ].dropna()

    stable = sub.loc[
        sub["Transition"] == "TP_to_TP",
        col
    ].to_numpy(dtype=float)

    lost = sub.loc[
        sub["Transition"] == "TP_to_FN",
        col
    ].to_numpy(dtype=float)

    result = {
        "Feature": feature,
        "Stable_N": len(stable),
        "Lost_N": len(lost),
        "Stable_Mean": np.nan,
        "Lost_Mean": np.nan,
        "Mean_Difference": np.nan,
        "CI_Lower": np.nan,
        "CI_Upper": np.nan,
        "Cohen_d": np.nan
    }

    if len(stable) < 2 or len(lost) < 2:
        return result

    mean_stable = stable.mean()
    mean_lost = lost.mean()

    pooled_sd = np.sqrt(
        (
            (len(stable) - 1)
            * stable.var(ddof=1)
            + (len(lost) - 1)
            * lost.var(ddof=1)
        )
        / (len(stable) + len(lost) - 2)
    )

    d = (
        (mean_lost - mean_stable)
        / pooled_sd
        if pooled_sd > 0
        else np.nan
    )

    # 群聚 Bootstrap：
    # 保留同一張影像內所有 ROI
    image_ids = sorted(
        sub["Image_ID"].unique()
    )

    stable_agg = sub[
        sub["Transition"] == "TP_to_TP"
    ].groupby("Image_ID")[col].agg(
        ["sum", "count"]
    ).reindex(image_ids, fill_value=0)

    lost_agg = sub[
        sub["Transition"] == "TP_to_FN"
    ].groupby("Image_ID")[col].agg(
        ["sum", "count"]
    ).reindex(image_ids, fill_value=0)

    n = len(image_ids)

    idx = rng.integers(
        0, n,
        size=(N_BOOT, n)
    )

    stable_sum = stable_agg[
        "sum"
    ].to_numpy()[idx].sum(axis=1)

    stable_count = stable_agg[
        "count"
    ].to_numpy()[idx].sum(axis=1)

    lost_sum = lost_agg[
        "sum"
    ].to_numpy()[idx].sum(axis=1)

    lost_count = lost_agg[
        "count"
    ].to_numpy()[idx].sum(axis=1)

    valid = (
        (stable_count > 0)
        & (lost_count > 0)
    )

    boot_diff = (
        lost_sum[valid] / lost_count[valid]
        - stable_sum[valid] / stable_count[valid]
    )

    if len(boot_diff) > 0:
        lower, upper = np.quantile(
            boot_diff,
            [0.025, 0.975]
        )
    else:
        lower, upper = np.nan, np.nan

    result.update({
        "Stable_Mean": mean_stable,
        "Lost_Mean": mean_lost,
        "Mean_Difference": (
            mean_lost - mean_stable
        ),
        "CI_Lower": lower,
        "CI_Upper": upper,
        "Cohen_d": d
    })

    return result


# ==================================================
# 5. 主程式
# ==================================================

def main():

    start = time.perf_counter()

    if OUT.exists():
        raise FileExistsError(
            f"請先備份既有輸出資料夾：{OUT}"
        )

    paired = pd.read_csv(
        SOURCE / "paired_feature_detection.csv"
    )

    image_df = pd.read_csv(
        SOURCE / "image_detection.csv"
    )

    assert len(paired) == 4707
    assert len(image_df) == 1760

    assert not paired.duplicated([
        "Group", "Image_ID", "ROI_ID"
    ]).any()

    assert set(paired["Group"]) == set(GROUPS)

    for group in GROUPS:

        sub = paired[
            paired["Group"] == group
        ]

        assert len(sub) == 1569

        assert sub["Image_ID"].nunique() == 438

    assert paired[
        "Detected"
    ].isin([0, 1]).all()

    assert paired[
        "Detected_Original"
    ].isin([0, 1]).all()

    paired["Delta_Detected"] = (
        paired["Detected"]
        - paired["Detected_Original"]
    )

    OUT.mkdir(parents=True)

    print("配對資料檢查通過")
    print(f"配對資料筆數：{len(paired)}")
    print(f"Bootstrap 次數：{N_BOOT}")
    print(f"Permutation 次數：{N_PERM}")


    # ==============================================
    # 6. 整體 Recall / Confidence / IoU
    # ==============================================

    print("\n========== 整體配對統計 ==========")

    overall_records = []

    for group in GROUPS:

        sub = paired[
            paired["Group"] == group
        ]

        metrics = [
            ("Recall", "Delta_Detected"),
            ("Confidence", "Delta_Confidence"),
            ("IoU", "Delta_IoU")
        ]

        for metric, col in metrics:

            result = cluster_paired_test(
                sub,
                col
            )

            overall_records.append({
                "Group": group,
                "Metric": metric,
                **result
            })

    overall = pd.DataFrame(overall_records)

    overall["P_Holm"] = holm_adjust(
        overall["P_Value"]
    )

    overall["Significant"] = (
        overall["P_Holm"] < 0.05
    )

    save_csv(
        overall,
        "overall_paired_statistics.csv"
    )

    print(
        overall.round(5).to_string(index=False)
    )


    # ==============================================
    # 7. 不同尺寸 Recall 配對分析
    # ==============================================

    print("\n========== 瑕疵尺寸統計 ==========")

    size_records = []

    for group in GROUPS:

        for size in [
            "Small", "Medium", "Large"
        ]:

            sub = paired[
                (paired["Group"] == group)
                & (paired["Size_Group"] == size)
            ]

            result = cluster_paired_test(
                sub,
                "Delta_Detected"
            )

            size_records.append({
                "Group": group,
                "Size_Group": size,
                **result
            })

    size_stats = pd.DataFrame(size_records)

    size_stats["P_Holm"] = holm_adjust(
        size_stats["P_Value"]
    )

    size_stats["Significant"] = (
        size_stats["P_Holm"] < 0.05
    )

    save_csv(
        size_stats,
        "size_paired_statistics.csv"
    )

    print(
        size_stats.round(5).to_string(index=False)
    )


    # ==============================================
    # 8. 各類別 Recall 配對分析
    # ==============================================

    print("\n========== 各類別統計 ==========")

    class_records = []

    for (group, cls), sub in paired.groupby(
        ["Group", "Class"]
    ):

        result = cluster_paired_test(
            sub,
            "Delta_Detected"
        )

        class_records.append({
            "Group": group,
            "Class": cls,
            **result,
            "Small_Sample": len(sub) < 30
        })

    class_stats = pd.DataFrame(class_records)

    # 樣本少於 30 個的類別只做探索性描述
    eligible = (
        ~class_stats["Small_Sample"]
    )

    class_stats["P_Holm"] = np.nan

    class_stats.loc[
        eligible, "P_Holm"
    ] = holm_adjust(
        class_stats.loc[
            eligible, "P_Value"
        ]
    )

    save_csv(
        class_stats,
        "class_paired_statistics.csv"
    )


    # ==============================================
    # 9. 紋理變化與漏檢效果量
    # ==============================================

    print("\n========== 紋理特徵效果量 ==========")

    effect_records = []

    for group in GROUPS:

        sub = paired[
            paired["Group"] == group
        ]

        for feature in FEATURES:

            result = feature_effect(
                sub,
                feature
            )

            effect_records.append({
                "Group": group,
                **result
            })

    effects = pd.DataFrame(effect_records)

    effects["Abs_Cohen_d"] = (
        effects["Cohen_d"].abs()
    )

    save_csv(
        effects,
        "feature_effect_sizes.csv"
    )

    print(
        effects[[
            "Group",
            "Feature",
            "Stable_N",
            "Lost_N",
            "Cohen_d",
            "CI_Lower",
            "CI_Upper"
        ]].round(5).to_string(index=False)
    )


    # ==============================================
    # 10. Spearman 相關分析
    # ==============================================

    print("\n========== Spearman 相關分析 ==========")

    corr_records = []

    for group in GROUPS:

        sub = paired[
            (paired["Group"] == group)
            & (
                paired["Transition"]
                == "TP_to_TP"
            )
        ]

        for feature in FEATURES:

            for target in [
                "Delta_Confidence",
                "Delta_IoU"
            ]:

                col = f"Delta_{feature}"

                data = sub[[
                    col,
                    target
                ]].dropna()

                if (
                    len(data) >= 3
                    and data[col].nunique() > 1
                    and data[target].nunique() > 1
                ):

                    rho, _ = spearmanr(
                        data[col],
                        data[target]
                    )

                else:
                    rho = np.nan

                # 只保留描述性相關係數
                # 不使用假設 ROI 獨立的 p 值

                corr_records.append({
                    "Group": group,
                    "Feature": feature,
                    "Target": target,
                    "Instances": len(data),
                    "Spearman_rho": rho
                })

    correlations = pd.DataFrame(
        corr_records
    )

    save_csv(
        correlations,
        "feature_detection_correlations.csv"
    )


    # ==============================================
    # 11. 尺寸與類別交叉比較
    # ==============================================

    class_size = paired.groupby(
        ["Group", "Class", "Size_Group"],
        observed=True
    ).agg(
        Instances=("Detected", "size"),
        Original_Recall=(
            "Detected_Original", "mean"
        ),
        Processed_Recall=(
            "Detected", "mean"
        ),
        Delta_Recall=(
            "Delta_Detected", "mean"
        )
    ).reset_index()

    class_size["Small_Sample"] = (
        class_size["Instances"] < 30
    )

    save_csv(
        class_size,
        "class_size_interaction.csv"
    )


    # ==============================================
    # 12. 圖一：Recall 差異與信賴區間
    # ==============================================

    plot = overall[
        overall["Metric"] == "Recall"
    ].set_index("Group").reindex(GROUPS)

    mean = (
        plot["Mean_Difference"].to_numpy()
        * 100
    )

    lower = (
        plot["CI_Lower"].to_numpy()
        * 100
    )

    upper = (
        plot["CI_Upper"].to_numpy()
        * 100
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    y = np.arange(len(GROUPS))

    ax.errorbar(
        mean,
        y,
        xerr=[
            np.maximum(mean - lower, 0),
            np.maximum(upper - mean, 0)
        ],
        fmt="o",
        color="black",
        capsize=5
    )

    ax.axvline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.set_yticks(y)

    ax.set_yticklabels([
        "Gaussian",
        "CLAHE",
        "Combined"
    ])

    ax.invert_yaxis()

    ax.set_xlabel(
        "Recall Difference (percentage points)"
    )

    ax.set_title(
        "召回率差異與 95% 信賴區間"
    )

    ax.grid(axis="x", alpha=0.2)

    save_fig(
        fig,
        "Fig01_Recall_Confidence_Interval.png"
    )


    # ==============================================
    # 13. 圖二：不同尺寸 Recall 差異
    # ==============================================

    fig, ax = plt.subplots(figsize=(10, 6))

    offsets = [-0.22, 0, 0.22]

    markers = ["o", "s", "^"]

    sizes = [
        "Small",
        "Medium",
        "Large"
    ]

    for i, group in enumerate(GROUPS):

        plot = size_stats[
            size_stats["Group"] == group
        ].set_index(
            "Size_Group"
        ).reindex(sizes)

        mean = (
            plot["Mean_Difference"].to_numpy()
            * 100
        )

        lower = (
            plot["CI_Lower"].to_numpy()
            * 100
        )

        upper = (
            plot["CI_Upper"].to_numpy()
            * 100
        )

        ax.errorbar(
            mean,
            np.arange(3) + offsets[i],
            xerr=[
                np.maximum(mean - lower, 0),
                np.maximum(upper - mean, 0)
            ],
            fmt=markers[i],
            color=str(0.2 + i * 0.25),
            capsize=4,
            label=group.split("_", 1)[1]
        )

    ax.axvline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.set_yticks(np.arange(3))
    ax.set_yticklabels(sizes)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Recall Difference (percentage points)"
    )

    ax.set_title(
        "不同瑕疵尺寸之召回率差異"
    )

    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    save_fig(
        fig,
        "Fig02_Size_Confidence_Interval.png"
    )


    # ==============================================
    # 14. 圖三：紋理特徵效果量熱圖
    # ==============================================

    pivot = effects.pivot(
        index="Feature",
        columns="Group",
        values="Cohen_d"
    ).reindex(
        index=FEATURES,
        columns=GROUPS
    )

    values = pivot.to_numpy()

    limit = max(
        0.5,
        np.nanmax(np.abs(values))
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(
        values,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    ax.set_xticks(np.arange(3))

    ax.set_xticklabels([
        "Gaussian",
        "CLAHE",
        "Combined"
    ])

    ax.set_yticks(
        np.arange(len(FEATURES))
    )

    ax.set_yticklabels(FEATURES)

    for i in range(len(FEATURES)):

        for j in range(3):

            v = values[i, j]

            ax.text(
                j, i,
                f"{v:.3f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(v) > limit * 0.6
                    else "black"
                )
            )

    fig.colorbar(
        im,
        ax=ax,
        label="Cohen's d"
    )

    ax.set_title(
        "紋理特徵變化與漏檢之效果量"
    )

    save_fig(
        fig,
        "Fig03_Texture_Effect_Size.png"
    )


    # ==============================================
    # 15. 圖四、五：特徵相關性熱圖
    # ==============================================

    for target in [
        "Delta_Confidence",
        "Delta_IoU"
    ]:

        pivot = correlations[
            correlations["Target"] == target
        ].pivot(
            index="Feature",
            columns="Group",
            values="Spearman_rho"
        ).reindex(
            index=FEATURES,
            columns=GROUPS
        )

        values = pivot.to_numpy()

        fig, ax = plt.subplots(
            figsize=(8, 7)
        )

        im = ax.imshow(
            values,
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            aspect="auto"
        )

        ax.set_xticks(np.arange(3))

        ax.set_xticklabels([
            "Gaussian",
            "CLAHE",
            "Combined"
        ])

        ax.set_yticks(
            np.arange(len(FEATURES))
        )

        ax.set_yticklabels(FEATURES)

        for i in range(len(FEATURES)):

            for j in range(3):

                v = values[i, j]

                ax.text(
                    j, i,
                    f"{v:.3f}",
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if abs(v) > 0.6
                        else "black"
                    )
                )

        fig.colorbar(
            im,
            ax=ax,
            label="Spearman rho"
        )

        ax.set_title(
            f"紋理特徵與 {target} 相關性"
        )

        save_fig(
            fig,
            f"Fig04_{target}_Correlation.png"
        )


    # ==============================================
    # 16. 實驗參數與限制
    # ==============================================

    metadata = {
        "seed": SEED,
        "bootstrap_iterations": N_BOOT,
        "permutation_iterations": N_PERM,
        "cluster_unit": "Image_ID",
        "confidence_level": 0.95,
        "multiple_comparison": "Holm",
        "correction_families": [
            "Overall 9 tests",
            "Size 9 tests",
            "Eligible class tests"
        ],
        "effect_size": "Descriptive Cohen d",
        "feature_ci": (
            "Image-cluster bootstrap CI "
            "for lost-minus-stable mean difference"
        ),
        "correlation": (
            "Descriptive Spearman rho; "
            "no independent-ROI p values"
        ),
        "confidence_iou_subset": "TP_to_TP",
        "small_sample_threshold": 30,
        "limitations": [
            "Exploratory post-hoc analysis",
            "Residual cross-split similarity",
            "Class and size confounding",
            "Feature CIs are not multiplicity adjusted",
            "Permutation assumes cluster exchangeability",
            "Size subgroup tests are not interaction tests",
            "Correlation does not establish causality"
        ]
    }

    (OUT / "run_metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


    # ==============================================
    # 17. 最終摘要
    # ==============================================

    print("\n========== Holm 校正後顯著結果 ==========")

    significant = overall[
        overall["Significant"]
    ]

    print(
        significant.round(5).to_string(
            index=False
        )
    )

    print("\n========== 尺寸顯著結果 ==========")

    print(
        size_stats[
            size_stats["Significant"]
        ].round(5).to_string(index=False)
    )

    print("\n========== 各組主要紋理效果量 ==========")

    for group in GROUPS:

        top = effects[
            effects["Group"] == group
        ].sort_values(
            "Abs_Cohen_d",
            ascending=False
        ).head(3)

        print(f"\n{group}")

        print(
            top[[
                "Feature",
                "Cohen_d",
                "Mean_Difference",
                "CI_Lower",
                "CI_Upper"
            ]].round(5).to_string(index=False)
        )

    print("\n========== 主要相關特徵 ==========")

    correlations["Abs_rho"] = (
        correlations["Spearman_rho"].abs()
    )

    for group in GROUPS:

        top = correlations[
            correlations["Group"] == group
        ].sort_values(
            "Abs_rho",
            ascending=False
        ).head(4)

        print(f"\n{group}")

        print(
            top[[
                "Feature",
                "Target",
                "Spearman_rho"
            ]].round(5).to_string(index=False)
        )

    print("\n========== 統計分析完成 ==========")

    print(
        f"總運算時間："
        f"{(time.perf_counter() - start) / 60:.2f} 分鐘"
    )

    print(f"輸出位置：{OUT}")


if __name__ == "__main__":
    main()
