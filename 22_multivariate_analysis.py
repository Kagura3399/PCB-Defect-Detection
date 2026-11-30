import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm
import statsmodels.formula.api as smf

from statsmodels.genmod.cov_struct import Independence
from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve
)
from sklearn.model_selection import StratifiedGroupKFold


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parent

RESEARCH = ROOT / "results" / "research_analysis"

SOURCE = RESEARCH / "07_Deep_Features"

DETECTION = RESEARCH / "02_Detection"

OUT = RESEARCH / "08_Multivariate"

MODEL = (
    ROOT / "results"
    / "PCB_YOLO26s_Final_Exploratory"
    / "weights" / "best.pt"
)

EXPECTED_HASH = (
    "dfa1c2dbe8c2ccc81fc441d91b5ec68a20"
    "bd7206959df598a9a8eb57ac816524"
)

GROUPS = [
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined"
]

KEY = [
    "Group",
    "Image_ID",
    "ROI_ID",
    "Class_ID"
]

SEED = 42
N_SPLITS = 5

# Rare classes are pooled for model stability.
# Original class names are retained in descriptive tables.
MIN_CLASS_EVENTS = 10
RARE_CLASSES = {
    "slug",
    "spillover"
}
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False

FORMULAS = {
    "Model_1": (
        "Lost ~ "
        "C(Group, Treatment(reference='B_Gaussian'))"
        " + Log_Area_Z"
    ),

    "Model_2": (
        "Lost ~ "
        "C(Group, Treatment(reference='B_Gaussian'))"
        " + Log_Area_Z"
        " + C(Class_Model, Treatment(reference='Short_circuit'))"
    ),

    "Model_3": (
        "Lost ~ "
        "C(Group, Treatment(reference='B_Gaussian'))"
        " + Log_Area_Z"
        " + C(Class_Model, Treatment(reference='Short_circuit'))"
        " + Baseline_Confidence_Z"
    ),

    "Model_4": (
        "Lost ~ "
        "C(Group, Treatment(reference='B_Gaussian'))"
        " + Log_Area_Z"
        " + C(Class_Model, Treatment(reference='Short_circuit'))"
        " + Baseline_Confidence_Z"
        " + L19_Distance_Z"
    )
}

SCALE_COLUMNS = {
    "Log_Area": "Log_Area_Z",
    "Confidence_Original": "Baseline_Confidence_Z",
    "Normalized_L2": "L19_Distance_Z"
}


# ==================================================
# 2. Data validation
# ==================================================

def digest(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def load_data():

    assert MODEL.exists()
    assert digest(MODEL) == EXPECTED_HASH

    with open(
        SOURCE / "run_metadata.json",
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    assert metadata["model_sha256"] == EXPECTED_HASH
    assert metadata["paired_records"] == 28242
    assert metadata["roi_layer_records"] == 37656

    deep = pd.read_csv(
        SOURCE / "paired_deep_features.csv"
    )

    assert len(deep) == 28242

    assert not deep.duplicated(
        KEY + ["Layer"]
    ).any()

    data = deep[
        deep["Layer"] == 19
    ].copy()

    assert len(data) == 4707

    previous = pd.read_csv(
        DETECTION / "paired_feature_detection.csv"
    )

    assert len(previous) == 4707

    assert not previous.duplicated(KEY).any()

    columns = [
        "Transition",
        "Detected_Original",
        "Detected",
        "Confidence_Original",
        "Relative_Area"
    ]

    check = data.merge(
        previous[KEY + columns],
        on=KEY,
        suffixes=("_Deep", "_Previous"),
        validate="one_to_one"
    )

    assert len(check) == 4707

    for col in [
        "Transition",
        "Detected_Original",
        "Detected"
    ]:

        assert (
            check[f"{col}_Deep"]
            == check[f"{col}_Previous"]
        ).all(), col

    for col in [
        "Confidence_Original",
        "Relative_Area"
    ]:

        assert np.allclose(
            check[f"{col}_Deep"],
            check[f"{col}_Previous"],
            equal_nan=True,
            atol=1e-8,
            rtol=1e-6
        ), col

    # Restrict analysis to baseline true positives.

    data = data[
        data["Detected_Original"] == 1
    ].copy()

    data["Lost"] = (
        data["Detected"] == 0
    ).astype(int)

    assert len(data) == 4347
    assert data["Lost"].sum() == 161

    expected = {
        "B_Gaussian": (1413, 36),
        "C_CLAHE": (1391, 58),
        "D_Combined": (1382, 67)
    }

    for group, (stable, lost) in expected.items():

        part = data[data.Group == group]

        assert len(part) == 1449

        assert int(
            part["Lost"].sum()
        ) == lost

        assert int(
            (part["Lost"] == 0).sum()
        ) == stable

    required = [
        "Relative_Area",
        "Confidence_Original",
        "Normalized_L2",
        "Cosine_Distance"
    ]

    assert not data[required].isna().any().any()

    assert np.isfinite(
        data[required].to_numpy()
    ).all()

    assert (data["Relative_Area"] > 0).all()

    assert (
        data["Normalized_L2"] >= 0
    ).all()

    data["Log_Area"] = np.log10(
        data["Relative_Area"]
    )

    # Verify repeated measurements for each ROI.

    roi_counts = data.groupby(
        ["Image_ID", "ROI_ID", "Class_ID"]
    ).size()

    assert len(roi_counts) == 1449
    assert (roi_counts == 3).all()

    return data.reset_index(drop=True)


# ==================================================
# 3. Descriptive statistics
# ==================================================

def descriptive_tables(data):

    group = data.groupby("Group").agg(
        Observations=("Lost", "size"),
        Lost=("Lost", "sum"),
        Images=("Image_ID", "nunique"),
        Mean_Confidence=(
            "Confidence_Original", "mean"
        ),
        Mean_L19_Distance=(
            "Normalized_L2", "mean"
        )
    ).reset_index()

    group["Stable"] = (
        group["Observations"] - group["Lost"]
    )

    group["Loss_Rate"] = (
        group["Lost"] / group["Observations"]
    )

    classes = data.groupby("Class").agg(
        Observations=("Lost", "size"),
        Lost=("Lost", "sum"),
        Images=("Image_ID", "nunique")
    ).reset_index()

    classes["Stable"] = (
        classes["Observations"] - classes["Lost"]
    )

    classes["Loss_Rate"] = (
        classes["Lost"] / classes["Observations"]
    )

    class_group = data.groupby(
        ["Group", "Class"]
    ).agg(
        Observations=("Lost", "size"),
        Lost=("Lost", "sum")
    ).reset_index()

    class_group["Loss_Rate"] = (
        class_group["Lost"]
        / class_group["Observations"]
    )

    size = data.groupby(
        ["Group", "Size_Group"]
    ).agg(
        Observations=("Lost", "size"),
        Lost=("Lost", "sum")
    ).reset_index()

    size["Loss_Rate"] = (
        size["Lost"] / size["Observations"]
    )

    return group, classes, class_group, size


# ==================================================
# 4. Sparse class handling
# ==================================================

def prepare_classes(train, test=None):

    train = train.copy()

    counts = train.groupby("Class")["Lost"].agg(
        ["size", "sum"]
    )

    counts["Stable"] = (
        counts["size"] - counts["sum"]
    )

    # Fixed pooling rule based on rare classes.
    # Use the same definition in every CV fold.

    mapping = {
        cls: (
            "Other_Pooled"
            if cls in RARE_CLASSES
            else cls
        )
        for cls in counts.index
    }

    train["Class_Model"] = (
        train["Class"].map(mapping)
    )

    assert not train["Class_Model"].isna().any()

    model_counts = train.groupby(
        "Class_Model"
    )["Lost"].agg(["size", "sum"])

    model_counts["Stable"] = (
        model_counts["size"]
        - model_counts["sum"]
    )

    expected_classes = {
        "Short_circuit",
        "damged",
        "lack_of_part",
        "miss_welding",
        "Other_Pooled"
    }

    if set(model_counts.index) != expected_classes:

        raise RuntimeError(
            "Missing model class in training data."
        )

    # Check for complete separation risk.
    # Low event counts are retained as warnings.

    for cls, row in model_counts.iterrows():

        events = int(row["sum"])
        non_events = int(row["Stable"])

        if events == 0 or non_events == 0:

            raise RuntimeError(
                f"Class {cls} has zero events "
                "or zero non-events."
            )

        if (
            events < MIN_CLASS_EVENTS
            or non_events < MIN_CLASS_EVENTS
        ):

            print(
                f"WARNING: Sparse class {cls}: "
                f"events={events}, "
                f"non-events={non_events}"
            )

    mapping_table = pd.DataFrame([
        {
            "Original_Class": cls,
            "Model_Class": mapped,
            "Observations": int(
                counts.loc[cls, "size"]
            ),
            "Lost": int(
                counts.loc[cls, "sum"]
            ),
            "Stable": int(
                counts.loc[cls, "Stable"]
            )
        }
        for cls, mapped in mapping.items()
    ])

    if test is not None:

        test = test.copy()

        test["Class_Model"] = (
            test["Class"].map(mapping)
        )

        if test["Class_Model"].isna().any():

            raise RuntimeError(
                "Unseen class in held-out fold."
            )

    return train, test, mapping_table



# ==================================================
# 5. Standardization
# ==================================================

def standardize(train, test=None):

    train = train.copy()

    if test is not None:
        test = test.copy()

    records = []

    for source, target in SCALE_COLUMNS.items():

        mean = float(train[source].mean())

        sd = float(
            train[source].std(ddof=0)
        )

        assert np.isfinite(sd) and sd > 0

        train[target] = (
            train[source] - mean
        ) / sd

        if test is not None:

            test[target] = (
                test[source] - mean
            ) / sd

        records.append({
            "Variable": source,
            "Standardized_Variable": target,
            "Mean": mean,
            "SD": sd
        })

    return (
        train,
        test,
        pd.DataFrame(records)
    )


# ==================================================
# 6. GEE logistic regression
# ==================================================

def fit_gee(formula, data):

    model = smf.gee(
        formula=formula,
        groups="Image_ID",
        data=data,
        family=sm.families.Binomial(),
        cov_struct=Independence()
    )

    x = np.asarray(model.exog)

    if np.linalg.matrix_rank(x) != x.shape[1]:

        raise RuntimeError(
            "Design matrix is rank deficient."
        )

    with warnings.catch_warnings(
        record=True
    ) as caught:

        warnings.simplefilter("always")

        result = model.fit(
            maxiter=200,
            ctol=1e-8,
            cov_type="robust"
        )

    warning_text = " | ".join(
        str(w.message) for w in caught
    )

    if not result.converged:

        raise RuntimeError(
            "GEE failed to converge."
        )

    if not np.isfinite(
        result.params.to_numpy()
    ).all():

        raise RuntimeError(
            "Non-finite regression coefficients."
        )

    if not np.isfinite(
        result.bse.to_numpy()
    ).all():

        raise RuntimeError(
            "Non-finite standard errors."
        )

    if (result.bse <= 0).any():

        raise RuntimeError(
            "Invalid standard errors."
        )

    if np.max(
        np.abs(result.params.to_numpy())
    ) > 20:

        raise RuntimeError(
            "Extreme coefficients: possible separation."
        )

    return result, warning_text


def coefficient_table(name, result):

    ci = result.conf_int()

    output = []

    for term in result.params.index:

        beta = float(result.params[term])

        lower = float(ci.loc[term, 0])
        upper = float(ci.loc[term, 1])

        output.append({
            "Model": name,
            "Term": term,
            "Coefficient": beta,
            "Robust_SE": float(
                result.bse[term]
            ),
            "Z_Value": float(
                result.tvalues[term]
            ),
            "P_Value": float(
                result.pvalues[term]
            ),
            "OR": np.exp(beta),
            "OR_CI_Lower": np.exp(lower),
            "OR_CI_Upper": np.exp(upper),
            "Significant_Unadjusted": (
                result.pvalues[term] < 0.05
            )
        })

    return pd.DataFrame(output)


def performance(y, probability):

    return {
        "ROC_AUC": roc_auc_score(
            y, probability
        ),
        "Average_Precision": (
            average_precision_score(
                y, probability
            )
        ),
        "Brier_Score": brier_score_loss(
            y, probability
        )
    }


def fit_all_models(data):

    coefficients = []
    diagnostics = []
    predictions = []
    fitted = {}

    for name, formula in FORMULAS.items():

        print("\nFitting:", name)

        result, warning_text = fit_gee(
            formula, data
        )

        fitted[name] = result

        coefficients.append(
            coefficient_table(name, result)
        )

        prob = np.asarray(
            result.predict(data)
        )

        scores = performance(
            data["Lost"], prob
        )

        diagnostics.append({
            "Model": name,
            "Observations": len(data),
            "Images": data[
                "Image_ID"
            ].nunique(),
            "Lost": int(data["Lost"].sum()),
            "Parameters": len(result.params),
            "Events_Per_Slope": (
                data["Lost"].sum()
                / (len(result.params) - 1)
            ),
            "Converged": result.converged,
            "Working_Correlation": "Independence",
            "Covariance": "Cluster_Robust",
            "Condition_Number": (
                np.linalg.cond(
                    result.model.exog
                )
            ),
            "Warnings": warning_text,
            **scores
        })

        temp = data[KEY + ["Lost"]].copy()

        temp["Model"] = name
        temp["Probability"] = prob

        predictions.append(temp)

        with open(
            OUT / f"{name}_Summary.txt",
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                result.summary().as_text()
            )

    return (
        pd.concat(
            coefficients,
            ignore_index=True
        ),
        pd.DataFrame(diagnostics),
        pd.concat(
            predictions,
            ignore_index=True
        ),
        fitted
    )


# ==================================================
# 7. Collinearity diagnostics
# ==================================================

def calculate_vif(result):

    x = result.model.exog

    names = result.model.exog_names

    output = []

    for i, name in enumerate(names):

        if name == "Intercept":
            continue

        value = variance_inflation_factor(
            x, i
        )

        output.append({
            "Variable": name,
            "VIF": value
        })

    return pd.DataFrame(output)


# ==================================================
# 8. Grouped cross-validation
# ==================================================

def grouped_cross_validation(data):

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    fold_records = []
    prediction_records = []
    scale_records = []
    mapping_records = []

    splits = list(
        splitter.split(
            data,
            data["Lost"],
            groups=data["Image_ID"]
        )
    )

    for fold, (train_ids, test_ids) in enumerate(
        splits, start=1
    ):

        print(
            f"\nCross-validation fold "
            f"{fold}/{N_SPLITS}"
        )

        train = data.iloc[
            train_ids
        ].copy()

        test = data.iloc[
            test_ids
        ].copy()

        assert not (
            set(train["Image_ID"])
            & set(test["Image_ID"])
        )

        assert train["Lost"].nunique() == 2
        assert test["Lost"].nunique() == 2

        train, test, mapping = (
            prepare_classes(train, test)
        )

        mapping["Fold"] = fold
        mapping_records.append(mapping)

        train, test, scales = standardize(
            train, test
        )

        scales["Fold"] = fold
        scale_records.append(scales)

        for name, formula in FORMULAS.items():

            result, warning_text = fit_gee(
                formula, train
            )

            prob = np.asarray(
                result.predict(test)
            )

            assert np.isfinite(prob).all()

            scores = performance(
                test["Lost"], prob
            )

            fold_records.append({
                "Fold": fold,
                "Model": name,
                "Train_N": len(train),
                "Test_N": len(test),
                "Train_Images": train[
                    "Image_ID"
                ].nunique(),
                "Test_Images": test[
                    "Image_ID"
                ].nunique(),
                "Train_Lost": int(
                    train["Lost"].sum()
                ),
                "Test_Lost": int(
                    test["Lost"].sum()
                ),
                "Converged": result.converged,
                "Warnings": warning_text,
                **scores
            })

            temp = test[
                KEY + ["Lost"]
            ].copy()

            temp["Fold"] = fold
            temp["Model"] = name
            temp["Probability"] = prob

            prediction_records.append(temp)

    folds = pd.DataFrame(fold_records)

    predictions = pd.concat(
        prediction_records,
        ignore_index=True
    )

    assert len(predictions) == 4347 * 4

    assert not predictions.duplicated(
        KEY + ["Model"]
    ).any()

    summary = []

    for name, part in predictions.groupby(
        "Model"
    ):

        assert len(part) == 4347

        scores = performance(
            part["Lost"],
            part["Probability"]
        )

        fold_part = folds[
            folds.Model == name
        ]

        summary.append({
            "Model": name,
            "Observations": len(part),
            "Lost": int(part["Lost"].sum()),
            "Images": part[
                "Image_ID"
            ].nunique(),
            "OOF_ROC_AUC": scores["ROC_AUC"],
            "OOF_Average_Precision": (
                scores["Average_Precision"]
            ),
            "OOF_Brier_Score": (
                scores["Brier_Score"]
            ),
            "Mean_Fold_AUC": (
                fold_part["ROC_AUC"].mean()
            ),
            "SD_Fold_AUC": (
                fold_part["ROC_AUC"].std()
            ),
            "Mean_Fold_AP": (
                fold_part[
                    "Average_Precision"
                ].mean()
            ),
            "SD_Fold_AP": (
                fold_part[
                    "Average_Precision"
                ].std()
            )
        })

    return (
        folds,
        predictions,
        pd.DataFrame(summary),
        pd.concat(
            scale_records,
            ignore_index=True
        ),
        pd.concat(
            mapping_records,
            ignore_index=True
        )
    )


# ==================================================
# 9. Sensitivity analysis
# ==================================================

def sensitivity_analysis(data):

    output = []

    # Check whether the finding depends on
    # the particular distance metric.

    alternative = data.copy()

    alternative["Cosine_Distance_Z"] = (
        alternative["Cosine_Distance"]
        - alternative["Cosine_Distance"].mean()
    ) / alternative[
        "Cosine_Distance"
    ].std(ddof=0)

    formula = FORMULAS["Model_4"].replace(
        "L19_Distance_Z",
        "Cosine_Distance_Z"
    )

    result, warning_text = fit_gee(
        formula, alternative
    )

    table = coefficient_table(
        "Sensitivity_Cosine", result
    )

    table["Warnings"] = warning_text

    output.append(table)

    # Remove class adjustment to assess
    # sensitivity to sparse-class pooling.

    formula = (
        FORMULAS["Model_1"]
        + " + Baseline_Confidence_Z"
        + " + L19_Distance_Z"
    )

    result, warning_text = fit_gee(
        formula, data
    )

    table = coefficient_table(
        "Sensitivity_No_Class", result
    )

    table["Warnings"] = warning_text

    output.append(table)

    return pd.concat(
        output,
        ignore_index=True
    )


# ==================================================
# 10. Figures
# ==================================================

def clean_term(term):

    if term == "Log_Area_Z":
        return "Log relative area"

    if term == "Baseline_Confidence_Z":
        return "Baseline confidence"

    if term == "L19_Distance_Z":
        return "L19 normalized L2"

    if term == "Cosine_Distance_Z":
        return "L19 cosine distance"

    if "[T." in term:

        return term.split(
            "[T."
        )[-1].rstrip("]")

    return term


def plot_forest(coefficients):

    part = coefficients[
        (coefficients.Model == "Model_4")
        & (
            coefficients.Term
            != "Intercept"
        )
    ].copy()

    part["Label"] = (
        part["Term"].map(clean_term)
    )

    part = part.iloc[::-1]

    y = np.arange(len(part))

    fig, ax = plt.subplots(
        figsize=(9, max(5, len(part) * 0.6))
    )

    ax.errorbar(
        part["OR"],
        y,
        xerr=[
            part["OR"] - part["OR_CI_Lower"],
            part["OR_CI_Upper"] - part["OR"]
        ],
        fmt="o",
        color="#333333",
        ecolor="#666666",
        capsize=4
    )

    ax.axvline(
        1,
        linestyle="--",
        color="#999999"
    )

    ax.set_xscale("log")

    ax.set_yticks(
        y, part["Label"]
    )

    ax.set_xlabel(
        "Odds ratio (95% robust CI)"
    )

    ax.set_title(
        "Model 4: Multivariate GEE"
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "Fig01_Model4_Forest.png",
        dpi=300
    )

    plt.close(fig)


def plot_cv_performance(summary):

    summary = summary.sort_values(
        "Model"
    )

    for metric, filename, ylabel in [

        (
            "OOF_ROC_AUC",
            "Fig02_CV_ROC_AUC.png",
            "Out-of-fold ROC AUC"
        ),

        (
            "OOF_Average_Precision",
            "Fig03_CV_Average_Precision.png",
            "Out-of-fold average precision"
        ),

        (
            "OOF_Brier_Score",
            "Fig04_CV_Brier_Score.png",
            "Out-of-fold Brier score"
        )
    ]:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        bars = ax.bar(
            summary["Model"],
            summary[metric],
            color=[
                "#bbbbbb",
                "#999999",
                "#777777",
                "#333333"
            ]
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=3
        )

        if metric == "OOF_ROC_AUC":

            ax.set_ylim(0, 1.05)

            ax.axhline(
                0.5,
                linestyle="--",
                color="#999999"
            )

        elif metric == "OOF_Average_Precision":

            ax.axhline(
                161 / 4347,
                linestyle="--",
                color="#999999",
                label="Event prevalence"
            )

            ax.legend()

        ax.set_ylabel(ylabel)

        ax.grid(
            axis="y",
            alpha=0.2
        )

        fig.tight_layout()

        fig.savefig(
            OUT / filename,
            dpi=300
        )

        plt.close(fig)


def plot_curves(predictions):

    styles = [
        ("#999999", ":"),
        ("#777777", "--"),
        ("#555555", "-."),
        ("#222222", "-")
    ]

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    for (name, part), (color, style) in zip(
        predictions.groupby("Model"),
        styles
    ):

        fpr, tpr, _ = roc_curve(
            part["Lost"],
            part["Probability"]
        )

        auc = roc_auc_score(
            part["Lost"],
            part["Probability"]
        )

        ax.plot(
            fpr,
            tpr,
            color=color,
            linestyle=style,
            label=f"{name}: {auc:.3f}"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        color="#aaaaaa",
        linestyle="--"
    )

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "Fig05_CV_ROC_Curves.png",
        dpi=300
    )

    plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    for (name, part), (color, style) in zip(
        predictions.groupby("Model"),
        styles
    ):

        precision, recall, _ = (
            precision_recall_curve(
                part["Lost"],
                part["Probability"]
            )
        )

        ap = average_precision_score(
            part["Lost"],
            part["Probability"]
        )

        ax.plot(
            recall,
            precision,
            color=color,
            linestyle=style,
            label=f"{name}: {ap:.3f}"
        )

    ax.axhline(
        161 / 4347,
        linestyle="--",
        color="#aaaaaa"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "Fig06_CV_PR_Curves.png",
        dpi=300
    )

    plt.close(fig)


def plot_adjusted_probability(
    data, result
):

    # Model-standardized descriptive curves.
    # Restrict each treatment to its observed
    # 5th–95th percentile distance range.

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    styles = [
        ("#999999", "--"),
        ("#666666", "-."),
        ("#222222", "-")
    ]

    records = []

    for group, (color, style) in zip(
        GROUPS, styles
    ):

        part = data[
            data.Group == group
        ]

        low, high = np.percentile(
            part["L19_Distance_Z"],
            [5, 95]
        )

        grid = np.linspace(
            low, high, 60
        )

        probabilities = []

        for value in grid:

            reference = data.copy()

            reference["Group"] = group

            reference[
                "L19_Distance_Z"
            ] = value

            probability = float(
                result.predict(
                    reference
                ).mean()
            )

            probabilities.append(
                probability
            )

            records.append({
                "Group": group,
                "L19_Distance_Z": value,
                "Adjusted_Probability": probability
            })

        ax.plot(
            grid,
            probabilities,
            color=color,
            linestyle=style,
            label=group
        )

    ax.set_xlabel(
        "L19 normalized L2 distance (z-score)"
    )

    ax.set_ylabel(
        "Model-estimated loss probability"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "Fig07_Adjusted_Probability.png",
        dpi=300
    )

    plt.close(fig)

    return pd.DataFrame(records)


# ==================================================
# 11. Main
# ==================================================

def main():

    start = time.time()

    if OUT.exists():

        raise FileExistsError(
            f"Output already exists: {OUT}"
        )

    print(
        "\n========== Data Validation =========="
    )

    raw = load_data()

    print("Observations:", len(raw))
    print("Unique ROI:", 1449)
    print("Images:", raw.Image_ID.nunique())
    print("Lost:", raw.Lost.sum())
    print("Stable:", (raw.Lost == 0).sum())

    group, classes, class_group, size = (
        descriptive_tables(raw)
    )

    print(
        "\n========== Group Summary =========="
    )

    print(group.to_string(index=False))

    print(
        "\n========== Class Summary =========="
    )

    print(classes.to_string(index=False))

    data, _, mapping = prepare_classes(raw)

    data, _, scales = standardize(data)

    print(
        "\n========== Class Mapping =========="
    )

    print(mapping.to_string(index=False))

    OUT.mkdir(parents=True)

    # Save input tables before fitting.

    initial_outputs = {
        "analysis_dataset.csv": data,
        "group_summary.csv": group,
        "class_summary.csv": classes,
        "class_group_summary.csv": class_group,
        "size_summary.csv": size,
        "class_mapping.csv": mapping,
        "standardization.csv": scales
    }

    for filename, frame in (
        initial_outputs.items()
    ):

        frame.to_csv(
            OUT / filename,
            index=False,
            encoding="utf-8-sig"
        )

    (
        coefficients,
        diagnostics,
        fitted_predictions,
        fitted
    ) = fit_all_models(data)

    vif = calculate_vif(
        fitted["Model_4"]
    )

    (
        cv_folds,
        cv_predictions,
        cv_summary,
        cv_scales,
        cv_mapping
    ) = grouped_cross_validation(raw)

    sensitivity = sensitivity_analysis(
        data
    )

    probability = plot_adjusted_probability(
        data,
        fitted["Model_4"]
    )

    outputs = {
        "model_coefficients.csv": coefficients,
        "model_diagnostics.csv": diagnostics,
        "fitted_predictions.csv": fitted_predictions,
        "model4_vif.csv": vif,
        "cv_fold_results.csv": cv_folds,
        "cv_predictions.csv": cv_predictions,
        "cv_summary.csv": cv_summary,
        "cv_standardization.csv": cv_scales,
        "cv_class_mapping.csv": cv_mapping,
        "sensitivity_analysis.csv": sensitivity,
        "adjusted_probability.csv": probability
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            OUT / filename,
            index=False,
            encoding="utf-8-sig"
        )

    plot_forest(coefficients)

    plot_cv_performance(cv_summary)

    plot_curves(cv_predictions)

    metadata = {
        "model_sha256": digest(MODEL),
        "source": str(SOURCE),
        "source_paired_sha256": digest(
            SOURCE / "paired_deep_features.csv"
        ),
        "observations": len(data),
        "unique_roi": 1449,
        "images": int(
            data.Image_ID.nunique()
        ),
        "lost": int(data.Lost.sum()),
        "stable": int(
            (data.Lost == 0).sum()
        ),
        "event_prevalence": float(
            data.Lost.mean()
        ),
        "outcome": (
            "Loss of correct detection "
            "among baseline true positives"
        ),
        "feature_layer": 19,
        "regression": "GEE Logistic",
        "cluster": "Image_ID",
        "working_correlation": "Independence",
        "covariance": "Robust sandwich",
        "formulas": FORMULAS,
        "class_min_events": MIN_CLASS_EVENTS,
        "cv_folds": N_SPLITS,
        "cv_group": "Image_ID",
        "seed": SEED,
        "limitations": [
            "Exploratory post-hoc analysis",
            "Layer 19 selected using the same dataset",
            "Cross-validation does not remove "
            "prior feature-selection optimism",
            "No independent external validation",
            "Residual cross-split similarity "
            "not excluded",
            "Rare classes pooled using event counts",
            "Pooling may conceal class heterogeneity",
            "Class-specific and treatment-specific "
            "interactions not modeled",
            "Coefficient p-values are unadjusted",
            "Adjusted probability curves are "
            "model-based descriptive estimates",
            "Association does not establish causation"
        ]
    }

    with open(
        OUT / "run_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        "\n========== Model Diagnostics =========="
    )

    print(
        diagnostics.round(5).to_string(
            index=False
        )
    )

    print(
        "\n========== Model 4 Odds Ratios =========="
    )

    print(
        coefficients[
            coefficients.Model == "Model_4"
        ][[
            "Term",
            "OR",
            "OR_CI_Lower",
            "OR_CI_Upper",
            "P_Value"
        ]].round(6).to_string(index=False)
    )

    print(
        "\n========== Collinearity =========="
    )

    print(
        vif.round(4).to_string(index=False)
    )

    print(
        "\n========== Grouped Cross Validation =========="
    )

    print(
        cv_summary.round(5).to_string(
            index=False
        )
    )

    print(
        "\n========== Sensitivity Analysis =========="
    )

    print(
        sensitivity[
            sensitivity.Term.isin([
                "L19_Distance_Z",
                "Cosine_Distance_Z"
            ])
        ][[
            "Model",
            "Term",
            "OR",
            "OR_CI_Lower",
            "OR_CI_Upper",
            "P_Value"
        ]].round(6).to_string(index=False)
    )

    print(
        "\n========== Complete =========="
    )

    print(
        f"Time: "
        f"{(time.time() - start) / 60:.2f} min"
    )

    print("Output:", OUT)


if __name__ == "__main__":
    main()
