# -*- coding: utf-8 -*-
"""12 | PCB quality-inspection decision support using the frozen Final YOLO26s.

Run in VSCode: python 12_quality_inspection.py
Place NEW inspection photos under inspection_input/images/ (created on first run).
Alternative: python 12_quality_inspection.py --images "D:/some/images"
A known test set may be used for a DEMONSTRATION only:
  python 12_quality_inspection.py --images dataset_final/test/images --demo

This is inspection decision SUPPORT, not an industrial pass/fail certification.
'No defect detected' NEVER means 'OK'. NG is a suspected rejection pending review.
Confidence thresholds are provisional UI operating points, NOT calibrated risks.
No model training, test tuning, or modifications of source images/labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'results' / 'PCB_YOLO26s_Final_Exploratory' / 'weights' / 'best.pt'
DEFAULT_IMAGES = ROOT / 'inspection_input' / 'images'
DEFAULT_OUTPUT = ROOT / 'results' / 'Quality_Inspection'
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}
CLASS_NAMES = ['Short_circuit', 'damged', 'lack_of_part', 'miss_welding',
               'redundant', 'slug', 'spillover']
# Known weak classes from Final fixed test; require manual review for high-confidence
# detection too, since empirical AP was low and samples were very sparse.
REVIEW_CLASSES = {'redundant', 'slug', 'spillover'}


def read_bgr(path: Path):
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f'Image cannot be decoded: {path}')
    return im


def write_image(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise OSError(f'Cannot write annotated image: {path}')
    encoded.tofile(str(path))


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def decide(detections: list[dict], high_conf: float):
    """Conservative triage, never automatically certifies an OK board."""
    if not detections:
        return ('No_Defect_Detected_Review',
                'No detections above the fixed low threshold; absence of a detection does not prove the board is defect-free.')
    stronger = [d for d in detections if d['confidence'] >= high_conf]
    strong_common = [d for d in stronger if d['class_name'] not in REVIEW_CLASSES]
    weak_class_present = any(d['class_name'] in REVIEW_CLASSES for d in detections)
    if strong_common:
        caveat = ' Rare-class detections also require human confirmation.' if weak_class_present else ''
        return ('Suspected_NG',
                f'{len(strong_common)} detection(s) in common classes at confidence >= {high_conf:.2f}; review before rejection.' + caveat)
    if weak_class_present:
        return ('Manual_Review_Rare_Class',
                'At least one prediction belongs to redundant/slug/spillover; these classes had limited test reliability.')
    return ('Manual_Review_Low_Confidence',
            f'Detection(s) above low threshold but below {high_conf:.2f}; manual verification required.')


def annotate(image: np.ndarray, detections: list[dict], state: str):
    img = image.copy()
    for d in detections:
        color = (0, 0, 230) if d['confidence'] >= .5 else (0, 180, 245)
        x1, y1, x2, y2 = (int(d[key]) for key in ('x1', 'y1', 'x2', 'y2'))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{d['class_name']} {d['confidence']:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = .52
        size, base = cv2.getTextSize(label, font, fs, 1)
        ty = max(size[1] + 7, y1)
        cv2.rectangle(img, (x1, ty-size[1]-7), (min(img.shape[1]-1,x1+size[0]+6), ty+base), color, -1)
        cv2.putText(img, label, (x1+3, ty-3), font, fs, (255,255,255), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1]-1, min(30, img.shape[0]-1)), (30,30,30), -1)
    cv2.putText(img, state, (8, min(22,img.shape[0]-5)), cv2.FONT_HERSHEY_SIMPLEX,
                .52, (255,255,255), 1, cv2.LINE_AA)
    return img


def is_known_dataset(path: Path):
    # Datasets held within THIS project are not external inspection samples.
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False
    return bool(rel.parts and (rel.parts[0].startswith('dataset') or rel.parts[0] == 'experiments_final'))


def main():
    parser = argparse.ArgumentParser(description='PCB quality inspection decision support, using frozen YOLO26s')
    parser.add_argument('--images', type=Path, default=DEFAULT_IMAGES,
                        help='Image directory or a single image file; default inspection_input/images')
    parser.add_argument('--weights', type=Path, default=WEIGHTS, help='Existing best.pt; never trains')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--low-conf', type=float, default=.25, help='Minimum detection confidence (fixed default 0.25)')
    parser.add_argument('--high-conf', type=float, default=.50, help='Provisional suspected-NG threshold (default 0.80)')
    parser.add_argument('--nms-iou', type=float, default=.70)
    parser.add_argument('--device', default='0', help='GPU index or cpu')
    parser.add_argument('--demo', action='store_true', help='Acknowledge dataset images are for DEMONSTRATION, not independent inspection')
    args = parser.parse_args()
    if not (0 < args.low_conf < args.high_conf < 1):
        parser.error('Require 0 < --low-conf < --high-conf < 1')
    if not 0 < args.nms_iou < 1:
        parser.error('--nms-iou must be in (0,1)')

    source = args.images.expanduser()
    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    elif source.is_file() and source.suffix.lower() in IMAGE_EXTS:
        images = [source]
    elif not source.exists() and source.resolve() == DEFAULT_IMAGES.resolve():
        DEFAULT_IMAGES.mkdir(parents=True, exist_ok=True)
        images = []
    else:
        parser.error(f'Image path does not exist or is not a supported image file: {source}')
    if not images:
        print('\nNo PCB images found. This is normal for first launch.')
        print(f'Put inspection images in: {DEFAULT_IMAGES}')
        print('Then run: python 12_quality_inspection.py')
        print('For demonstrations only, use --images dataset_final/test/images --demo')
        return
    if is_known_dataset(source) and not args.demo:
        parser.error('You selected an existing dataset. For a demo use --demo; never describe this as external validation.')
    if args.demo:
        print('DEMO MODE: predictions on dataset photos are not independent external validation.')
    weights = args.weights.expanduser()
    if not weights.is_file():
        raise FileNotFoundError(f'Missing trained model: {weights}')
    out = args.out.expanduser()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output folder is not empty: {out}\nChoose a fresh --out path to avoid overwriting results.')
    out.mkdir(parents=True, exist_ok=True)
    annotated = out / 'annotated'
    annotated.mkdir(exist_ok=True)

    from ultralytics import YOLO
    import torch
    if str(args.device).isdigit() and not torch.cuda.is_available():
        raise RuntimeError('GPU requested but CUDA unavailable. Fix PyTorch or use --device cpu.')
    model = YOLO(str(weights))
    model_classes = model.names
    for i, expected in enumerate(CLASS_NAMES):
        if str(model_classes.get(i) if isinstance(model_classes, dict) else model_classes[i]) != expected:
            raise ValueError(f'Weight class order mismatch at class {i}: expected {expected}, model has {model_classes}')

    image_rows, detection_rows, review_rows, failures = [], [], [], []
    report_items = []
    used_names = set()
    print(f'\nQuality inspection: {len(images)} image(s) | YOLO26s Final | device={args.device}', flush=True)
    for index, path in enumerate(images, 1):
        try:
            image = read_bgr(path)
            h, w = image.shape[:2]
            result = model.predict(source=image, imgsz=640, conf=args.low_conf,
                                   iou=args.nms_iou, device=args.device, verbose=False)[0]
            dets = []
            if result.boxes is not None:
                for box in result.boxes:
                    cid = int(box.cls.item())
                    conf = float(box.conf.item())
                    x1,y1,x2,y2 = [float(v) for v in box.xyxy[0].tolist()]
                    dets.append({'class_id':cid,'class_name':CLASS_NAMES[cid],
                                 'confidence':round(conf,6), 'x1':round(x1,2),
                                 'y1':round(y1,2), 'x2':round(x2,2), 'y2':round(y2,2)})
            dets.sort(key=lambda d: d['confidence'], reverse=True)
            state, reason = decide(dets, args.high_conf)
            base = f'{index:04d}_{path.stem}'
            if base in used_names:
                base += '_copy'
            used_names.add(base)
            save_name = base + '.png'
            write_image(annotated / save_name, annotate(image, dets, state))
            counts = Counter(d['class_name'] for d in dets)
            speed = result.speed or {}
            item = {'image':path.name, 'source':str(path.resolve()),
                    'sha256':file_sha256(path), 'width':w,'height':h,
                    'status':state, 'reason':reason,
                    'detections':len(dets),
                    'max_confidence':round(max((d['confidence'] for d in dets),default=0),6),
                    'class_counts':json.dumps(dict(counts),ensure_ascii=False),
                    'preprocess_ms':round(float(speed.get('preprocess',0)),3),
                    'inference_ms':round(float(speed.get('inference',0)),3),
                    'postprocess_ms':round(float(speed.get('postprocess',0)),3),
                    'annotated_image':str(annotated/save_name)}
            image_rows.append(item)
            review_rows.append({'image':path.name,'suggested_status':state,
                                'human_decision':'Pending','reviewer':'','review_note':''})
            for j, det in enumerate(dets,1):
                detection_rows.append({'image':path.name,'detection_id':j,**det,
                                       'high_confidence':det['confidence']>=args.high_conf})
            report_items.append({'image':path.name,'status':state,'reason':reason,
                                 'detections':dets,'class_counts':dict(counts)})
            print(f'[{index}/{len(images)}] {path.name} | {state} | {len(dets)} detections', flush=True)
        except Exception as exc:
            failures.append({'image':path.name,'error':str(exc)})
            print(f'[{index}/{len(images)}] ERROR {path.name}: {exc}', flush=True)

    save_csv(out/'inspection_results.csv',
             ['image','source','sha256','width','height','status','reason','detections',
              'max_confidence','class_counts','preprocess_ms','inference_ms',
              'postprocess_ms','annotated_image'],image_rows)
    save_csv(out/'detections.csv',
             ['image','detection_id','class_id','class_name','confidence','x1','y1','x2','y2','high_confidence'],detection_rows)
    save_csv(out/'manual_review_template.csv',
             ['image','suggested_status','human_decision','reviewer','review_note'],review_rows)
    save_csv(out/'processing_errors.csv',['image','error'],failures)

    summary = {'created':datetime.now().isoformat(timespec='seconds'),
               'model':str(weights.resolve()), 'model_sha256':file_sha256(weights),
               'source':str(source.resolve()),'demo':args.demo,
               'settings':{'imgsz':640,'low_conf':args.low_conf,'high_conf':args.high_conf,
                           'nms_iou':args.nms_iou,'device':args.device},
               'images_total':len(images),'images_processed':len(image_rows),
               'images_failed':len(failures),
               'status_counts':dict(Counter(r['status'] for r in image_rows)),
               'detected_class_counts':dict(Counter(r['class_name'] for r in detection_rows)),
               'evaluation_note':'Predicted confidences are not accuracy. No labels were assessed. This is not a proof of product quality. Human confirmation is required for an OK decision.',
               'reliability_note':'Rare classes redundant, slug, spillover showed weaker AP in Final evaluation. Residual dataset cross-split similarity remains unverified.'}
    (out/'inspection_report.json').write_text(json.dumps({'summary':summary,'images':report_items},ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'README_Methodology.txt').write_text(
        'PCB inspection decision support, frozen Final YOLO26s.\n'
        f'Low confidence: {args.low_conf}; high confidence: {args.high_conf}; NMS IoU: {args.nms_iou}.\n'
        'Suspected_NG: strong detection of a common class, requires manual confirmation.\n'
        'Manual_Review_Rare_Class: redundant/slug/spillover prediction without stronger common defect.\n'
        'Manual_Review_Low_Confidence: weaker detection.\n'
        'No_Defect_Detected_Review: no detections above threshold; does not imply OK.\n'
        'Never assign final OK from YOLO negative output alone. Human review template is for separate confirmation.\n'
        'These thresholds are provisional and have not been calibrated to production false-reject/escape requirements.\n'
        'External source is not certified independent by this script. No mAP or precision is calculated.\n',
        encoding='utf-8')
    print('\nFinished:',len(image_rows),'processed;',len(failures),'failed')
    print('Status summary:', summary['status_counts'])
    print('Output:',out.resolve())
    if failures:
        print('Review processing_errors.csv before relying on this inspection run.')


if __name__ == '__main__':
    main()
