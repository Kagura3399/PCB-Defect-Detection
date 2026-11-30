import hashlib
import importlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parent

MODEL = (
    ROOT / "results"
    / "PCB_YOLO26s_Final_Exploratory"
    / "weights" / "best.pt"
)

RESEARCH = ROOT / "results" / "research_analysis"
SOURCE = RESEARCH / "02_Detection"
PREP = ROOT / "experiments_final"
OUT = RESEARCH / "07_Deep_Features"

GROUPS = [
    "A_Original",
    "B_Gaussian",
    "C_CLAHE",
    "D_Combined"
]

LAYERS = {
    2: ("Backbone_Shallow", 128, 4),
    4: ("Backbone_Middle", 256, 8),
    10: ("Backbone_Deep", 512, 32),
    16: ("Neck_P3", 128, 8),
    19: ("Neck_P4", 256, 16),
    22: ("Neck_P5", 512, 32)
}

KEY = ["Image_ID", "ROI_ID", "Class_ID"]

EXPECTED_HASH = (
    "dfa1c2dbe8c2ccc81fc441d91b5ec68a20"
    "bd7206959df598a9a8eb57ac816524"
)

BATCH = 8
SEED = 42
N_BOOT = 5000

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False

old = importlib.import_module(
    "10b_error_analysis_final"
)

rng = np.random.default_rng(SEED)


def digest(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def image_map(group):
    paths = sorted(
        p for p in (PREP / group / "images").iterdir()
        if p.suffix.lower() in EXTS
    )

    result = {p.stem: p for p in paths}

    assert len(paths) == len(result) == 440

    return result


def load_data():
    data = pd.read_csv(
        SOURCE / "texture_detection_merged.csv"
    )

    assert len(data) == 6276
    assert not data.duplicated(
        ["Group"] + KEY
    ).any()

    original = data[
        data["Group"] == "A_Original"
    ].copy()

    assert len(original) == 1569

    coordinates = ["X1", "Y1", "X2", "Y2"]

    ref = original.sort_values(KEY)

    for group in GROUPS:
        part = data[
            data["Group"] == group
        ].sort_values(KEY)

        assert len(part) == 1569

        assert np.array_equal(
            part[KEY].to_numpy(),
            ref[KEY].to_numpy()
        )

        assert np.allclose(
            part[coordinates],
            ref[coordinates]
        )

    return data


def verify_predictions(result, rows, label_path):
    height, width = result.orig_shape

    gt = old.read_gt(
        label_path, width, height
    )

    boxes = result.boxes

    if len(boxes):
        pred = np.column_stack([
            boxes.cls.cpu().numpy(),
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy()
        ]).astype(np.float32)
    else:
        pred = np.empty((0, 6), dtype=np.float32)

    tp, wrong, missed, extra = old.associate(
        gt, pred, 0.50
    )

    matched = {}

    for gi, pi, iou in tp:
        matched[gi] = ("TP", pi, iou)

    for gi, pi, iou in wrong:
        matched[gi] = ("Wrong_Class", pi, iou)

    assert len(gt) == len(rows)

    for row in rows.itertuples(index=False):
        gi = int(row.GT_Index)

        assert int(gt[gi, 0]) == int(row.Class_ID)

        coords = np.array([
            row.X1, row.Y1, row.X2, row.Y2
        ])

        assert np.max(
            np.abs(gt[gi, 1:5] - coords)
        ) <= 2.01

        status = matched.get(
            gi, ("FN", None, None)
        )

        assert status[0] == row.Status, (
            result.path, gi, status[0], row.Status
        )

        if status[0] == "TP":
            pi = status[1]

            assert np.isclose(
                pred[pi, 5],
                row.Confidence,
                atol=1e-5,
                rtol=0
            )

            assert np.isclose(
                status[2],
                row.Matched_IoU,
                atol=1e-5,
                rtol=0
            )


def verify_letterbox(result, input_tensor):
    """
    Reconstruct and verify the actual input tensor.
    Return exact resize factors and integer padding.
    """

    image = result.orig_img

    h, w = image.shape[:2]
    ih, iw = input_tensor.shape[-2:]

    ratio = min(ih / h, iw / w)

    nw = round(w * ratio)
    nh = round(h * ratio)

    left = round((iw - nw) / 2 - 0.1)
    top = round((ih - nh) / 2 - 0.1)

    expected = LetterBox(
        new_shape=(ih, iw),
        auto=False,
        scale_fill=False,
        scaleup=True,
        center=True,
        stride=32
    )(image=image)

    expected = np.ascontiguousarray(
        expected[:, :, ::-1].transpose(2, 0, 1)
    )

    actual = (
        input_tensor.detach().float().cpu()
        .numpy()
    )

    assert expected.shape == actual.shape

    error = np.max(
        np.abs(
            expected.astype(np.float32) / 255.0
            - actual
        )
    )

    assert error < 1e-5, (
        "Letterbox verification failed",
        result.path, error
    )

    return nw / w, nh / h, left, top, ih, iw


def extract_roi_vector(feature, row, geometry):
    sx, sy, left, top, ih, iw = geometry

    channels, fh, fw = feature.shape

    x1 = (row.X1 * sx + left) * fw / iw
    x2 = (row.X2 * sx + left) * fw / iw
    y1 = (row.Y1 * sy + top) * fh / ih
    y2 = (row.Y2 * sy + top) * fh / ih

    x1 = max(0, min(fw - 1, math.floor(x1)))
    y1 = max(0, min(fh - 1, math.floor(y1)))

    x2 = max(x1 + 1, min(fw, math.ceil(x2)))
    y2 = max(y1 + 1, min(fh, math.ceil(y2)))

    roi = feature[:, y1:y2, x1:x2]

    # Channel-wise spatial mean pooling.
    vector = roi.mean(dim=(1, 2))

    vector = vector.detach().float().cpu().numpy()

    assert len(vector) == channels
    assert np.isfinite(vector).all()

    return vector, (x1, y1, x2, y2)


def collect_features(data, maps):
    model = YOLO(str(MODEL))

    # Initialize predictor and complete warmup
    # before attaching hooks.
    first = next(iter(maps["A_Original"].values()))

    model.predict(
        source=[str(first)],
        batch=BATCH,
        imgsz=640,
        conf=0.25,
        iou=0.7,
        max_det=300,
        augment=False,
        device=0,
        verbose=False,
        save=False
    )

    network = model.predictor.model.model

    assert hasattr(network, "model")
    assert len(network.model) == 24

    cache = {}
    captured_input = {}
    hooks = []

    def input_hook(module, inputs):
        captured_input["tensor"] = (
            inputs[0].detach()
        )

    hooks.append(
        network.register_forward_pre_hook(
            input_hook
        )
    )

    def make_hook(index):
        def hook(module, inputs, output):
            assert isinstance(output, torch.Tensor)
            assert output.ndim == 4

            cache[index] = output.detach()

        return hook

    for index in LAYERS:
        hooks.append(
            network.model[index].register_forward_hook(
                make_hook(index)
            )
        )

    records = []
    vectors = {}
    geometry_records = []

    try:
        for group in GROUPS:
            print("\nProcessing:", group)

            subset = data[data["Group"] == group]

            lookup = {
                image_id: rows
                for image_id, rows in subset.groupby(
                    "Image_ID"
                )
            }

            paths = list(maps[group].values())

            for start in range(0, len(paths), BATCH):
                chunk = paths[start:start + BATCH]

                cache.clear()
                captured_input.clear()

                results = model.predict(
                    source=[str(p) for p in chunk],
                    batch=BATCH,
                    imgsz=640,
                    conf=0.25,
                    iou=0.7,
                    max_det=300,
                    augment=False,
                    device=0,
                    verbose=False,
                    save=False
                )

                assert len(results) == len(chunk)
                assert set(cache) == set(LAYERS)

                tensor = captured_input["tensor"]

                assert tensor.shape[0] == len(chunk)

                ih, iw = tensor.shape[-2:]

                for index, (_, channels, stride) in (
                    LAYERS.items()
                ):
                    expected = (
                        len(chunk), channels,
                        ih // stride, iw // stride
                    )

                    assert tuple(
                        cache[index].shape
                    ) == expected

                for b, result in enumerate(results):
                    image_id = Path(result.path).stem

                    assert image_id == chunk[b].stem

                    rows = lookup.get(
                        image_id, subset.iloc[0:0]
                    )

                    label_path = (
                        PREP / group / "labels"
                        / f"{image_id}.txt"
                    )

                    verify_predictions(
                        result, rows, label_path
                    )

                    geometry = verify_letterbox(
                        result, tensor[b]
                    )

                    geometry_records.append({
                        "Group": group,
                        "Image_ID": image_id,
                        "Scale_X": geometry[0],
                        "Scale_Y": geometry[1],
                        "Pad_Left": geometry[2],
                        "Pad_Top": geometry[3],
                        "Input_H": geometry[4],
                        "Input_W": geometry[5],
                        "Prediction_Verified": True,
                        "Letterbox_Verified": True
                    })

                    for row in rows.itertuples(
                        index=False
                    ):
                        for index, (
                            name, channels, stride
                        ) in LAYERS.items():

                            vector, bounds = (
                                extract_roi_vector(
                                    cache[index][b],
                                    row,
                                    geometry
                                )
                            )

                            key = (
                                group,
                                image_id,
                                int(row.ROI_ID),
                                int(row.Class_ID),
                                index
                            )

                            assert key not in vectors

                            vectors[key] = vector

                            x1, y1, x2, y2 = bounds

                            records.append({
                                "Group": group,
                                "Image_ID": image_id,
                                "ROI_ID": row.ROI_ID,
                                "Class_ID": row.Class_ID,
                                "Class": row.Class,
                                "Size_Group": row.Size_Group,
                                "Relative_Area": row.Relative_Area,
                                "Status": row.Status,
                                "Detected": row.Detected,
                                "Confidence": row.Confidence,
                                "Matched_IoU": row.Matched_IoU,
                                "Layer": index,
                                "Layer_Name": name,
                                "Channels": channels,
                                "Stride": stride,
                                "Feature_X1": x1,
                                "Feature_Y1": y1,
                                "Feature_X2": x2,
                                "Feature_Y2": y2,
                                "Feature_Cells": (
                                    (x2 - x1) * (y2 - y1)
                                ),
                                "Feature_Norm": float(
                                    np.linalg.norm(vector)
                                )
                            })

                if (
                    (start + BATCH) % 80 == 0
                    or start + BATCH >= len(paths)
                ):
                    print(
                        f"{group}: "
                        f"{min(start+BATCH, len(paths))}"
                        f"/{len(paths)}"
                    )

    finally:
        for hook in hooks:
            hook.remove()

    records = pd.DataFrame(records)
    geometry_records = pd.DataFrame(
        geometry_records
    )

    assert len(records) == 37656
    assert len(vectors) == 37656
    assert len(geometry_records) == 1760

    return records, vectors, geometry_records


def build_paired(records, vectors):
    original = records[
        records.Group == "A_Original"
    ].copy()

    lookup = original.set_index(
        KEY + ["Layer"]
    )

    output = []

    for row in records[
        records.Group != "A_Original"
    ].itertuples(index=False):

        k = (
            row.Image_ID,
            int(row.ROI_ID),
            int(row.Class_ID),
            int(row.Layer)
        )

        ref = lookup.loc[k]

        a = vectors[
            ("A_Original",) + k
        ].astype(np.float64)

        b = vectors[
            (row.Group,) + k
        ].astype(np.float64)

        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)

        assert na > 1e-12 and nb > 1e-12

        cosine = np.clip(
            np.dot(a, b) / (na * nb),
            -1, 1
        )

        relative_l2 = (
            np.linalg.norm(b - a) / na
        )

        transition = (
            ("TP" if ref.Detected else "FN")
            + "_to_"
            + ("TP" if row.Detected else "FN")
        )

        output.append({
            "Group": row.Group,
            "Image_ID": row.Image_ID,
            "ROI_ID": row.ROI_ID,
            "Class_ID": row.Class_ID,
            "Class": row.Class,
            "Size_Group": row.Size_Group,
            "Relative_Area": row.Relative_Area,
            "Layer": row.Layer,
            "Layer_Name": row.Layer_Name,
            "Feature_Cells": row.Feature_Cells,
            "Transition": transition,
            "Detected_Original": ref.Detected,
            "Detected": row.Detected,
            "Confidence_Original": ref.Confidence,
            "Confidence": row.Confidence,
            "Delta_Confidence": (
                row.Confidence - ref.Confidence
                if transition == "TP_to_TP"
                else np.nan
            ),
            "Cosine_Similarity": cosine,
            "Cosine_Distance": 1 - cosine,
            "Normalized_L2": relative_l2,
            "Norm_Ratio": nb / na
        })

    paired = pd.DataFrame(output)

    assert len(paired) == 28242

    expected = {
        "B_Gaussian": (1413, 36, 23, 97),
        "C_CLAHE": (1391, 58, 23, 97),
        "D_Combined": (1382, 67, 38, 82)
    }

    for group, counts in expected.items():
        for layer in LAYERS:
            part = paired[
                (paired.Group == group)
                & (paired.Layer == layer)
            ]

            actual = tuple(
                int((part.Transition == t).sum())
                for t in [
                    "TP_to_TP", "TP_to_FN",
                    "FN_to_TP", "FN_to_FN"
                ]
            )

            assert actual == counts

    return paired


def summarize(paired):
    metrics = [
        "Cosine_Similarity",
        "Cosine_Distance",
        "Normalized_L2",
        "Norm_Ratio"
    ]

    overall = paired.groupby(
        ["Group", "Layer", "Layer_Name"]
    )[metrics].agg(
        ["count", "mean", "median", "std"]
    )

    overall.columns = [
        "_".join(c) for c in overall.columns
    ]

    transition = paired.groupby([
        "Group", "Layer", "Layer_Name",
        "Transition"
    ])[metrics].agg(
        ["count", "mean", "median", "std"]
    )

    transition.columns = [
        "_".join(c) for c in transition.columns
    ]

    size = paired.groupby([
        "Group", "Layer", "Layer_Name",
        "Size_Group"
    ])[metrics].mean().reset_index()

    return (
        overall.reset_index(),
        transition.reset_index(),
        size
    )


def transition_effects(paired):
    output = []

    for (group, layer), part in paired.groupby(
        ["Group", "Layer"]
    ):
        part = part[
            part.Transition.isin([
                "TP_to_TP", "TP_to_FN"
            ])
        ].copy()

        for metric in [
            "Cosine_Distance", "Normalized_L2"
        ]:
            stable = part[
                part.Transition == "TP_to_TP"
            ][metric].to_numpy()

            lost = part[
                part.Transition == "TP_to_FN"
            ][metric].to_numpy()

            diff = lost.mean() - stable.mean()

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
                diff / pooled_sd
                if pooled_sd > 0 else np.nan
            )

            # Image-cluster bootstrap.
            temp = part.assign(
                Stable_Sum=np.where(
                    part.Transition == "TP_to_TP",
                    part[metric], 0
                ),
                Stable_N=(
                    part.Transition == "TP_to_TP"
                ).astype(int),
                Lost_Sum=np.where(
                    part.Transition == "TP_to_FN",
                    part[metric], 0
                ),
                Lost_N=(
                    part.Transition == "TP_to_FN"
                ).astype(int)
            )

            clusters = temp.groupby("Image_ID")[
                [
                    "Stable_Sum", "Stable_N",
                    "Lost_Sum", "Lost_N"
                ]
            ].sum().to_numpy()

            samples = []

            for _ in range(N_BOOT):
                ids = rng.integers(
                    0, len(clusters), len(clusters)
                )

                s = clusters[ids].sum(axis=0)

                if s[1] > 0 and s[3] > 0:
                    samples.append(
                        s[2] / s[3] - s[0] / s[1]
                    )

            low, high = np.percentile(
                samples, [2.5, 97.5]
            )

            output.append({
                "Group": group,
                "Layer": layer,
                "Layer_Name": LAYERS[layer][0],
                "Metric": metric,
                "Stable_N": len(stable),
                "Lost_N": len(lost),
                "Stable_Mean": stable.mean(),
                "Lost_Mean": lost.mean(),
                "Mean_Difference": diff,
                "Cohen_d": d,
                "CI_Lower": low,
                "CI_Upper": high
            })

    return pd.DataFrame(output)


def texture_correlations(paired):
    texture = pd.read_csv(
        SOURCE / "paired_feature_detection.csv"
    )

    cols = [
        "Delta_Contrast",
        "Delta_Dissimilarity",
        "Delta_Homogeneity",
        "Delta_Energy",
        "Delta_Correlation",
        "Delta_Entropy",
        "Delta_Sobel",
        "Delta_Laplacian"
    ]

    # Accept the actual column names from
    # experiment 16 if longer names were used.
    resolved = []

    for col in cols:
        if col in texture.columns:
            resolved.append(col)
        else:
            matches = [
                c for c in texture.columns
                if c.startswith(col)
            ]

            assert len(matches) == 1, (
                col, matches
            )

            resolved.append(matches[0])

    merged = paired.merge(
        texture[["Group"] + KEY + resolved],
        on=["Group"] + KEY,
        how="left",
        validate="many_to_one"
    )

    assert len(merged) == len(paired)
    assert not merged[resolved].isna().any().any()

    output = []

    for (group, layer), part in merged.groupby(
        ["Group", "Layer"]
    ):
        for feature in resolved:
            for metric in [
                "Cosine_Distance", "Normalized_L2"
            ]:
                rho = spearmanr(
                    part[feature],
                    part[metric]
                ).statistic

                output.append({
                    "Group": group,
                    "Layer": layer,
                    "Texture_Feature": feature,
                    "Deep_Metric": metric,
                    "N": len(part),
                    "Spearman_Rho": rho
                })

        stable = part[
            part.Transition == "TP_to_TP"
        ]

        for metric in [
            "Cosine_Distance", "Normalized_L2"
        ]:
            rho = spearmanr(
                stable[metric],
                stable["Delta_Confidence"]
            ).statistic

            output.append({
                "Group": group,
                "Layer": layer,
                "Texture_Feature": "Delta_Confidence",
                "Deep_Metric": metric,
                "N": len(stable),
                "Spearman_Rho": rho
            })

    return pd.DataFrame(output)


def make_plots(paired, effects, correlations):
    colors = ["#777777", "#aaaaaa", "#333333"]
    layers = list(LAYERS)

    for metric, filename, ylabel in [
        (
            "Cosine_Similarity",
            "Fig01_Layer_Cosine_Similarity.png",
            "Cosine similarity"
        ),
        (
            "Normalized_L2",
            "Fig02_Layer_Normalized_L2.png",
            "Normalized L2 distance"
        )
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))

        for color, group in zip(colors, GROUPS[1:]):
            means = paired[
                paired.Group == group
            ].groupby("Layer")[metric].mean()

            ax.plot(
                range(len(layers)),
                means.reindex(layers),
                marker="o",
                color=color,
                label=group
            )

        ax.set_xticks(
            range(len(layers)),
            [f"L{i}" for i in layers]
        )

        ax.set_ylabel(ylabel)
        ax.set_xlabel("Feature layer")
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()

        fig.savefig(
            OUT / filename, dpi=300
        )

        plt.close(fig)

    for metric, filename in [
        (
            "Cosine_Distance",
            "Fig03_Cosine_Transition_Effect.png"
        ),
        (
            "Normalized_L2",
            "Fig04_L2_Transition_Effect.png"
        )
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))

        for j, (color, group) in enumerate(
            zip(colors, GROUPS[1:])
        ):
            part = effects[
                (effects.Group == group)
                & (effects.Metric == metric)
            ].set_index("Layer").reindex(layers)

            x = np.arange(len(layers)) + (
                j - 1
            ) * 0.2

            ax.bar(
                x,
                part["Cohen_d"],
                width=0.18,
                color=color,
                label=group
            )

        ax.axhline(0, color="black", linewidth=0.8)

        ax.set_xticks(
            range(len(layers)),
            [f"L{i}" for i in layers]
        )

        ax.set_ylabel("Cohen's d (lost - stable)")
        ax.legend()
        fig.tight_layout()

        fig.savefig(OUT / filename, dpi=300)
        plt.close(fig)

    for group in GROUPS[1:]:
        part = correlations[
            (correlations.Group == group)
            & (
                correlations.Deep_Metric
                == "Normalized_L2"
            )
        ]

        table = part.pivot(
            index="Texture_Feature",
            columns="Layer",
            values="Spearman_Rho"
        ).reindex(columns=layers)

        fig, ax = plt.subplots(figsize=(9, 6))

        im = ax.imshow(
            table.to_numpy(),
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            aspect="auto"
        )

        ax.set_xticks(
            range(len(layers)),
            [f"L{i}" for i in layers]
        )

        ax.set_yticks(
            range(len(table)),
            table.index
        )

        for i in range(len(table)):
            for j in range(len(layers)):
                ax.text(
                    j, i,
                    f"{table.iloc[i, j]:.2f}",
                    ha="center", va="center",
                    fontsize=9
                )

        fig.colorbar(im, ax=ax, label="Spearman rho")
        ax.set_title(group)
        fig.tight_layout()

        fig.savefig(
            OUT / f"Fig05_Correlation_{group}.png",
            dpi=300
        )

        plt.close(fig)


def main():
    start = time.time()

    if OUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUT}"
        )

    assert MODEL.exists()
    assert torch.cuda.is_available()
    assert digest(MODEL) == EXPECTED_HASH

    data = load_data()

    maps = {
        group: image_map(group)
        for group in GROUPS
    }

    for group in GROUPS:
        assert set(maps[group]) == set(
            maps["A_Original"]
        )

    records, vectors, geometry = (
        collect_features(data, maps)
    )

    paired = build_paired(records, vectors)

    overall, transition, size = summarize(
        paired
    )

    effects = transition_effects(paired)
    correlations = texture_correlations(paired)

    OUT.mkdir(parents=True)

    outputs = {
        "roi_deep_features.csv": records,
        "paired_deep_features.csv": paired,
        "geometry_validation.csv": geometry,
        "layer_summary.csv": overall,
        "transition_summary.csv": transition,
        "size_summary.csv": size,
        "transition_effects.csv": effects,
        "texture_deep_correlations.csv": correlations
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            OUT / filename,
            index=False,
            encoding="utf-8-sig"
        )

    make_plots(paired, effects, correlations)

    metadata = {
        "model": str(MODEL),
        "model_sha256": digest(MODEL),
        "images_per_group": 440,
        "roi_per_group": 1569,
        "layers": LAYERS,
        "roi_layer_records": len(records),
        "paired_records": len(paired),
        "batch": BATCH,
        "confidence": 0.25,
        "matching_iou": 0.50,
        "seed": SEED,
        "bootstrap_iterations": N_BOOT,
        "feature_pooling": "ROI spatial mean",
        "normalized_l2": "norm(B-A)/norm(A)",
        "limitations": [
            "Exploratory post-hoc analysis",
            "Spatial pooling loses spatial information",
            "Coarse feature cells may include context",
            "Layer depth and resolution are confounded",
            "Transition confidence intervals unadjusted",
            "Spearman correlations descriptive only",
            "Residual cross-split similarity not excluded",
            "Association does not establish causation"
        ]
    }

    with open(
        OUT / "run_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metadata, f,
            indent=2, ensure_ascii=False
        )

    print("\n========== Validation ==========")
    print("ROI-layer records:", len(records))
    print("Paired records:", len(paired))
    print("Verified images:", len(geometry))

    print("\n========== Layer Summary ==========")

    print(overall[[
        "Group", "Layer",
        "Cosine_Similarity_mean",
        "Normalized_L2_mean"
    ]].to_string(index=False))

    print("\n========== Transition Effects ==========")

    print(effects[[
        "Group", "Layer", "Metric",
        "Stable_N", "Lost_N",
        "Cohen_d", "CI_Lower", "CI_Upper"
    ]].round(5).to_string(index=False))

    print("\n========== Complete ==========")
    print(
        f"Time: {(time.time()-start)/60:.2f} min"
    )
    print("Output:", OUT)


if __name__ == "__main__":
    main()
