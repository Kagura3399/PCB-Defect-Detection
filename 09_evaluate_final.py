# -*- coding: utf-8 -*-
"""09 | Evaluate the frozen Final YOLO26s on four test-image preprocessing groups.

Run in VSCode (Windows): python 09_evaluate_final.py
Only the images change. The same 440 original test labels and the same best.pt
are used throughout. This is a FIXED comparison, not test-set optimization.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset_final'
DEFAULT_WEIGHTS = ROOT / 'results' / 'PCB_YOLO26s_Final_Exploratory' / 'weights' / 'best.pt'
PREP_ROOT = ROOT / 'experiments_final'
OUT_ROOT = ROOT / 'results' / 'Evaluation_Final'
NAMES = ['Short_circuit', 'damged', 'lack_of_part', 'miss_welding',
         'redundant', 'slug', 'spillover']
GROUPS = ('A_Original', 'B_Gaussian', 'C_CLAHE', 'D_Combined')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def load_bgr(path: Path):
    # Windows/OneDrive/Chinese paths: cv2.imread may fail, imdecode is safer.
    b = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(b, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f'Cannot decode image: {path}')
    return im


def save_png(path: Path, image):
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError(f'Cannot encode PNG: {path}')
    buf.tofile(str(path))


def apply_preprocess(img, group):
    if group == 'A_Original':
        return img
    blur = group in ('B_Gaussian', 'D_Combined')
    clahe = group in ('C_CLAHE', 'D_Combined')
    result = cv2.GaussianBlur(img, (5, 5), 0) if blur else img
    if clahe:
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        result = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return result


def read_classes(yaml_path):
    cfg = yaml.safe_load(yaml_path.read_text(encoding='utf-8-sig'))
    names = cfg['names']
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if list(names) != NAMES:
        raise ValueError(f'Unexpected class order: {names}')
    return cfg


def gather_test():
    if not (DATASET / 'data.yaml').is_file():
        raise FileNotFoundError(f'Missing: {DATASET / "data.yaml"}')
    read_classes(DATASET / 'data.yaml')
    src = DATASET / 'test' / 'images'
    label_dir = DATASET / 'test' / 'labels'
    if not src.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError('Missing dataset_final/test/images or labels')
    images = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if len(images) != 440:
        raise RuntimeError(f'Expected 440 FINAL test images, found {len(images)}')
    stems = [p.stem for p in images]
    if len(set(stems)) != len(stems):
        raise RuntimeError('Duplicate image stems; cannot safely match YOLO labels')
    labels = sorted(label_dir.glob('*.txt'))
    if set(p.stem for p in labels) != set(stems):
        raise RuntimeError('Test label/image mismatch')
    label_counts = Counter()
    for lab in labels:
        for line in lab.read_text(encoding='utf-8-sig').splitlines():
            cells = line.strip().split()
            if not cells:
                continue
            if len(cells) != 5:
                raise ValueError(f'Expected YOLO detect boxes, got {len(cells)} columns: {lab}')
            cls = int(cells[0])
            if cls not in range(7):
                raise ValueError(f'Invalid class: {lab}: {cls}')
            if any(not (0 <= float(v) <= 1) for v in cells[1:]):
                raise ValueError(f'Out-of-range normalized label: {lab}')
            label_counts[cls] += 1
    if any(label_counts.get(i, 0) == 0 for i in range(7)):
        raise RuntimeError('At least one target class is missing from the test split')
    print(f'Final test set: {len(images)} images / {sum(label_counts.values())} annotations')
    print('Per-class annotations:', {NAMES[i]: label_counts[i] for i in range(7)})
    return images, label_counts


def load_meta():
    path = OUT_ROOT / 'run_metadata.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def make_yaml(folder: Path):
    # Val and test refer to the exact same prepared test set; training never runs here.
    cfg = dict(path=str(folder.resolve()).replace('\\', '/'),
               train=str((DATASET / 'train' / 'images').resolve()).replace('\\', '/'),
               val='images', test='images', nc=7, names=NAMES)
    path = folder / 'data.yaml'
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
    return path


def prepare_group(group, images):
    folder = PREP_ROOT / group
    folder.mkdir(parents=True, exist_ok=False)
    imdir = folder / 'images'
    labdir = folder / 'labels'
    imdir.mkdir()
    labdir.mkdir()
    total = 0.0
    n = len(images)
    # Every test image maps to exactly one output file, and labels are byte-for-byte copies.
    for idx, src in enumerate(images, 1):
        dst = imdir / (src.name if group == 'A_Original' else f'{src.stem}.png')
        if group == 'A_Original':
            # Avoid JPEG re-encoding and preserve original pixels/format.
            shutil.copy2(src, dst)
            # Comparable no-op processing time excludes file I/O in every group.
            image = load_bgr(src)
            t0 = time.perf_counter()
            _ = apply_preprocess(image, group)
            total += (time.perf_counter() - t0) * 1000
        else:
            image = load_bgr(src)
            t0 = time.perf_counter()
            processed = apply_preprocess(image, group)
            total += (time.perf_counter() - t0) * 1000
            save_png(dst, processed)
        shutil.copy2(DATASET / 'test' / 'labels' / (src.stem + '.txt'),
                     labdir / (src.stem + '.txt'))
        if idx % 100 == 0 or idx == n:
            print(f'  Prepared {group}: {idx}/{n}', flush=True)
    if len(list(imdir.iterdir())) != n or len(list(labdir.glob('*.txt'))) != n:
        raise RuntimeError(f'Image/label count error: {group}')
    return make_yaml(folder), total / n


def csv_write(path, headers, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def class_scores(metric, group, label_counts):
    """Use ap_class_index for correctly mapping YOLO's per-class results."""
    b = metric.box
    ids = [int(i) for i in b.ap_class_index]
    output = []
    for idx, cid in enumerate(ids):
        # class_result returns (p, r, ap50, ap50-95)
        p, r, ap50, ap95 = b.class_result(idx)
        output.append(dict(Group=group, Class_ID=cid, Class=NAMES[cid],
                           Test_Instances=label_counts[cid],
                           Precision=float(p), Recall=float(r),
                           AP50=float(ap50), AP50_95=float(ap95)))
    missing = set(range(7)) - set(ids)
    if missing:
        raise RuntimeError(f'Missing per-class AP results for: {missing}')
    return sorted(output, key=lambda x: x['Class_ID'])


def save_charts(overall, classes):
    # Optional supplementary charts. Keep the Ultralytics native plots untouched.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = {r['Group']: r for r in overall}
    names = list(GROUPS)
    keys = [('Precision', 'Precision'), ('Recall', 'Recall'),
            ('mAP50', 'mAP@50'), ('mAP50_95', 'mAP@50-95')]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (key, title) in zip(axs.flat, keys):
        vals = [data[g][key] * 100 for g in names]
        x = np.arange(len(names))
        ax.bar(x, vals, color=plt.cm.tab10(np.arange(4)))
        ax.set_xticks(x, ['A Original', 'B Gaussian', 'C CLAHE', 'D Combined'])
        ax.set_ylim(0, 110)
        ax.set_title(title)
        ax.set_ylabel('%')
        for i, v in enumerate(vals):
            ax.text(i, v + 1.5, f'{v:.2f}', ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / 'Fig01_Overall_Metrics.png', dpi=200)
    plt.close(fig)

    lookup = {(r['Group'], r['Class_ID']):r for r in classes}
    arr = np.array([[lookup[(g, cid)]['AP50'] * 100 for cid in range(7)] for g in names])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    im = ax.imshow(arr, vmin=0, vmax=100, cmap='Blues')
    ax.set_xticks(range(7), NAMES, rotation=35, ha='right')
    ax.set_yticks(range(4), names)
    for i in range(4):
        for j in range(7):
            ax.text(j, i, f'{arr[i, j]:.1f}', ha='center', va='center',
                    color='white' if arr[i, j] > 60 else 'black', fontsize=9)
    ax.set_title('Per-class AP@50 (%) — Final test set')
    fig.colorbar(im, ax=ax, label='%')
    fig.tight_layout()
    fig.savefig(OUT_ROOT / 'Fig02_Class_AP50_Heatmap.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(names))
    opencv = [data[g]['OpenCV_Preprocess_ms'] for g in names]
    infer = [data[g]['YOLO_Inference_ms'] for g in names]
    overhead = [data[g]['YOLO_Preprocess_ms'] + data[g]['YOLO_Postprocess_ms'] for g in names]
    ax.bar(x, opencv, label='OpenCV preprocessing')
    ax.bar(x, infer, bottom=opencv, label='YOLO inference')
    ax.bar(x, overhead, bottom=np.array(opencv) + np.array(infer), label='YOLO pre/post')
    ax.set_xticks(x, ['Original', 'Gaussian', 'CLAHE', 'Combined'])
    ax.set_ylabel('Approx. ms/image')
    ax.set_title('Estimated pipeline latency (separately timed components)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_ROOT / 'Fig03_Estimated_Processing_Time.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Evaluate four fixed image preprocessing methods on final YOLO26s')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 0:
        parser.error('batch must be >=1 and workers >=0')
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f'best.pt not found: {weights}')
    if PREP_ROOT.exists() or OUT_ROOT.exists():
        raise FileExistsError('experiments_final or results/Evaluation_Final exists. '
                              'Do not overwrite prior experiments; archive or rename folders first.')
    images, label_counts = gather_test()
    import torch
    import ultralytics
    from ultralytics import YOLO
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available; run in the original project .venv, or specify --device cpu')
    print('Ultralytics:', ultralytics.__version__, '| Torch:', torch.__version__)
    print('Weights:', weights)
    print('Test: 440 fixed final images | model frozen | no parameter tuning')

    OUT_ROOT.mkdir(parents=True)
    PREP_ROOT.mkdir(parents=True)
    metadata = dict(created_at=datetime.now().isoformat(), model=str(weights),
                    model_sha256=sha256(weights), dataset_yaml_sha256=sha256(DATASET / 'data.yaml'),
                    dataset=str(DATASET), test_images=len(images), test_instances=sum(label_counts.values()),
                    test_class_instances={NAMES[i]:label_counts[i] for i in range(7)},
                    groups=list(GROUPS), preprocess=dict(gaussian_kernel=[5,5], gaussian_sigma=0,
                        CLAHE_color_space='LAB', CLAHE_clipLimit=2.0, CLAHE_tileGridSize=[8,8],
                        combined_order='Gaussian then CLAHE'),
                    device=args.device, batch=args.batch, workers=args.workers,
                    imgsz=640, conf=0.001, iou=0.7, max_det=300,
                    half=False, augment=False, rect=False, seed=42,
                    ultralytics=ultralytics.__version__, torch=torch.__version__,
                    timings='OpenCV excludes image I/O, PNG encoding & writing; YOLO timings include model image loading/resize and GPU inference; estimated sum is not end-to-end wall-clock latency',
                    note='Exploratory model: residual cross-split visual similarity is not fully reviewed. '
                         'All four groups use the same fixed test labels and best.pt; no test-set hyperparameter tuning.')
    (OUT_ROOT / 'run_metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')

    overall, byclass = [], []
    for group in GROUPS:
        print(f'\n===== {group} =====', flush=True)
        cfg, cv_ms = prepare_group(group, images)
        model = YOLO(str(weights))  # Load the same frozen model afresh for each evaluation.
        metric = model.val(data=str(cfg), split='test', imgsz=640, batch=args.batch,
                           workers=args.workers, device=args.device, conf=0.001, iou=0.7,
                           max_det=300, half=False, augment=False, rect=False,
                           plots=True, save_json=False, save_txt=False,
                           project=str(OUT_ROOT), name=group, exist_ok=False,
                           seed=42, verbose=True)
        speed = metric.speed
        ypre = float(speed.get('preprocess', 0.0))
        infer = float(speed.get('inference', 0.0))
        post = float(speed.get('postprocess', 0.0))
        rec = dict(Group=group, Test_Images=len(images), Test_Instances=sum(label_counts.values()),
                   Precision=float(metric.box.mp), Recall=float(metric.box.mr),
                   mAP50=float(metric.box.map50), mAP50_95=float(metric.box.map),
                   OpenCV_Preprocess_ms=float(cv_ms), YOLO_Preprocess_ms=ypre,
                   YOLO_Inference_ms=infer, YOLO_Postprocess_ms=post,
                   Estimated_Total_ms=float(cv_ms + ypre + infer + post),
                   Ultralytics_Results_Dir=str(OUT_ROOT / group))
        overall.append(rec)
        byclass.extend(class_scores(metric, group, label_counts))
        csv_write(OUT_ROOT / 'overall_results.csv', list(overall[0]), overall)
        csv_write(OUT_ROOT / 'class_results.csv', list(byclass[0]), byclass)
        print(f"{group}: P={rec['Precision']:.4f} R={rec['Recall']:.4f} "
              f"mAP50={rec['mAP50']:.4f} mAP50-95={rec['mAP50_95']:.4f} "
              f"OpenCV={cv_ms:.2f} ms | YOLO infer={infer:.2f} ms")

    ap_cols = ['Class_ID', 'Class', 'Test_Instances'] + list(GROUPS)
    lookup = {(x['Class_ID'], x['Group']):x['AP50'] for x in byclass}
    pivot = [dict(Class_ID=cid, Class=NAMES[cid], Test_Instances=label_counts[cid],
                  **{g: lookup[(cid, g)] for g in GROUPS}) for cid in range(7)]
    csv_write(OUT_ROOT / 'class_AP50_comparison.csv', ap_cols, pivot)
    save_charts(overall, byclass)
    print('\nDONE. All 4 groups evaluated with the same best.pt and same 440 test labels.')
    print('Summary:', OUT_ROOT / 'overall_results.csv')
    print('Per class:', OUT_ROOT / 'class_results.csv')
    print('Original YOLO plots:', OUT_ROOT / 'A_Original', 'etc.')
    print('Reminder: unresolved visual similarity means test independence is not proven.')


if __name__ == '__main__':
    main()
