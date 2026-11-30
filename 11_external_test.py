# -*- coding: utf-8 -*-
"""11 | Independent external PCB-image evaluation using the frozen Final YOLO26s.

Place genuinely unseen image files in external_test/images/.
Optional full YOLO-detection ground truth: external_test/labels/<stem>.txt for EVERY image
(including empty txt files for known defect-free images).

Run: python 11_external_test.py
Optional: python 11_external_test.py --all-preprocess
This script does NOT download data, train, tune thresholds, or certify independence.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'results' / 'PCB_YOLO26s_Final_Exploratory' / 'weights' / 'best.pt'
EXT = ROOT / 'external_test'
OUT = ROOT / 'results' / 'External_Test_Final'
DATASET = ROOT / 'dataset_final'
NAMES = ['Short_circuit', 'damged', 'lack_of_part', 'miss_welding', 'redundant', 'slug', 'spillover']
GROUPS = ['A_Original', 'B_Gaussian', 'C_CLAHE', 'D_Combined']
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def read_image(path: Path):
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f'Cannot decode image: {path}')
    return im


def write_image(path: Path, im):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, im)
    if not ok:
        raise OSError(f'Cannot encode image: {path}')
    encoded.tofile(str(path))


def file_hash(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def preprocess(im, group):
    if group == 'A_Original':
        return im
    if group in ('B_Gaussian', 'D_Combined'):
        im = cv2.GaussianBlur(im, (5, 5), 0)
    if group in ('C_CLAHE', 'D_Combined'):
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        im = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return im


def write_csv(path, fields, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_gt(label_file, width, height):
    output = []
    for idx, line in enumerate(label_file.read_text(encoding='utf-8-sig').splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f'{label_file}:{idx} requires 5 YOLO detection columns')
        cid = int(parts[0]); xc, yc, bw, bh = (float(x) for x in parts[1:])
        if not 0 <= cid < len(NAMES) or not all(0 <= z <= 1 for z in (xc,yc,bw,bh)) or bw <= 0 or bh <= 0:
            raise ValueError(f'Invalid YOLO label: {label_file}:{idx}')
        output.append((cid, max(0., (xc-bw/2)*width), max(0., (yc-bh/2)*height),
                       min(float(width), (xc+bw/2)*width), min(float(height), (yc+bh/2)*height)))
    return output


def box_iou(a, b):
    xx1=max(a[1],b[1]); yy1=max(a[2],b[2]); xx2=min(a[3],b[3]); yy2=min(a[4],b[4])
    inter=max(0.,xx2-xx1)*max(0.,yy2-yy1)
    area_a=max(0.,a[3]-a[1])*max(0.,a[4]-a[2]); area_b=max(0.,b[3]-b[1])*max(0.,b[4]-b[2])
    return inter / max(area_a+area_b-inter,1e-9)


def count_matches(gt, predictions, threshold=0.5):
    """Two-stage one-to-one matching, consistent with 10b (same class first)."""
    used_gt=set(); used_pred=set(); tp=Counter(); fp=Counter(); fn=Counter(); wrong=Counter()
    for same in (True,False):
        candidates=[]
        for gi,g in enumerate(gt):
            if gi in used_gt: continue
            for pi,p in enumerate(predictions):
                if pi in used_pred or (g[0]==p[0]) != same: continue
                ov=box_iou(g,p)
                if ov>=threshold: candidates.append((ov,gi,pi))
        for _,gi,pi in sorted(candidates,reverse=True):
            if gi in used_gt or pi in used_pred: continue
            used_gt.add(gi); used_pred.add(pi)
            cid=int(gt[gi][0]); pcid=int(predictions[pi][0])
            if same: tp[cid]+=1
            else:
                wrong[(cid,pcid)]+=1
                fn[cid]+=1
                fp[pcid]+=1
    for gi,g in enumerate(gt):
        if gi not in used_gt: fn[int(g[0])]+=1
    for pi,p in enumerate(predictions):
        if pi not in used_pred: fp[int(p[0])]+=1
    return tp,fp,fn,wrong


def draw_boxes(image, pred):
    drawn=image.copy()
    for cid,x1,y1,x2,y2,conf in pred:
        color=(18,150,230)
        cv2.rectangle(drawn,(int(x1),int(y1)),(int(x2),int(y2)),color,2)
        txt=f'{NAMES[int(cid)]} {conf:.2f}'
        x=max(0,int(x1)); y=max(16,int(y1))
        cv2.putText(drawn,txt,(x,y-4),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
    return drawn


def source_inventory():
    """Exact-file SHA check against local V1+Final datasets; does not prove independence."""
    known={}
    for base in (ROOT/'dataset', DATASET):
        for split in ('train','valid','test'):
            directory=base/split/'images'
            if not directory.is_dir(): continue
            print(f'  Checking known hashes: {base.name}/{split}',flush=True)
            for p in directory.iterdir():
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    key=file_hash(p)
                    known.setdefault(key,[]).append(f'{base.name}/{split}/{p.name}')
    return known


def main():
    parser=argparse.ArgumentParser(description='Independent external PCB test: no training or tuning')
    parser.add_argument('--all-preprocess',action='store_true',help='Run all 4 predefined preprocessing groups; default Original')
    parser.add_argument('--conf',type=float,default=.25,help='Frozen visualization and TP/FP/FN confidence threshold')
    parser.add_argument('--device',default='0',help='CUDA GPU index, or cpu')
    parser.add_argument('--skip-exact-check',action='store_true',help='Skip exact SHA check (not recommended)')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    if not 0 < args.conf < 1: parser.error('--conf must be in (0,1)')
    imgdir=EXT/'images'; lbdir=EXT/'labels'
    imgdir.mkdir(parents=True,exist_ok=True)
    images=sorted(p for p in imgdir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not images:
        print('\nNo external PCB images found. This is not a model failure.')
        print(f'Put genuinely new PCB images here: {imgdir}')
        print(f'OPTIONAL: put corresponding YOLO labels (<image-stem>.txt) in {lbdir}')
        print('Images must come from outside the V1/V2/V3/Final dataset, ideally another source or acquisition session.')
        print('Do not copy dataset_final/test to this folder and call it an external test.')
        return
    if not WEIGHTS.is_file(): raise FileNotFoundError(f'Missing final weights: {WEIGHTS}')
    stems=[x.stem for x in images]
    if len(set(stems)) != len(stems): raise RuntimeError('Duplicate image stems: label association ambiguous')
    available=[(lbdir/(p.stem+'.txt')).is_file() for p in images]
    labeled=all(available)
    if any(available) and not labeled:
        missing=[p.name for p,ok in zip(images,available) if not ok]
        raise RuntimeError('Partial ground-truth labels: annotate ALL images (empty txt for confirmed defect-free) or move labels elsewhere. Missing: '+str(missing[:12]))
    print(f'External images: {len(images)} | Ground truth: {"complete" if labeled else "absent"}')
    print('IMPORTANT: external provenance must be verified manually. Exact-match screening is limited.')
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}\nChoose a fresh --output folder; prior results are preserved.')
    known={} if args.skip_exact_check else source_inventory()
    check=[]; duplicates=[]
    for p in images:
        digest=file_hash(p)
        matched=known.get(digest,[])
        check.append(dict(File=p.name,SHA256=digest,Exact_Match_Count=len(matched),Known_Matches='; '.join(matched[:12])))
        if matched: duplicates.append(p.name)
    args.output.mkdir(parents=True)
    write_csv(args.output/'external_source_check.csv',['File','SHA256','Exact_Match_Count','Known_Matches'],check)
    if duplicates:
        print(f'WARNING: {len(duplicates)} exact duplicates of local dataset images. Quantitative claims will be INVALID.')
        print('Remove confirmed duplicates from external_test/images, independently document provenance, rerun with new output folder.')
        (args.output/'BLOCKED_EXACT_DUPLICATES.txt').write_text('\n'.join(duplicates),encoding='utf-8')
        return
    # Import GPU-related packages only after input inventory checks.
    from ultralytics import YOLO
    import torch
    print(f'Torch {torch.__version__} | CUDA {torch.cuda.is_available()}')
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: use --device cpu or fix PyTorch installation')
    model=YOLO(str(WEIGHTS))
    trained_names=list(model.names[i] for i in range(len(model.names)))
    if trained_names!=NAMES: raise RuntimeError(f'Model class names/order mismatch: {trained_names}')
    groups=GROUPS if args.all_preprocess else ['A_Original']
    all_summary=[]; all_images=[]; all_class=[]; all_wrong=[]
    for group in groups:
        print(f'\n===== External {group} =====',flush=True)
        folder=args.output/group
        (folder/'predictions').mkdir(parents=True)
        if labeled:
            (folder/'eval_data'/'images').mkdir(parents=True)
            (folder/'eval_data'/'labels').mkdir(parents=True)
        counters={cid:Counter() for cid in range(len(NAMES))}
        mismatch=Counter(); times=[]; n_detections=0; n_with_detection=0
        for idx,path in enumerate(images,1):
            img=read_image(path)
            t0=time.perf_counter()
            changed=preprocess(img,group)
            proc_ms=(time.perf_counter()-t0)*1000
            res=model.predict(source=changed,conf=args.conf,iou=.70,imgsz=640,device=args.device,verbose=False,max_det=300)[0]
            nms_boxes=res.boxes
            xyxy=nms_boxes.xyxy.cpu().numpy() if nms_boxes is not None else np.empty((0,4))
            cls=nms_boxes.cls.cpu().numpy() if nms_boxes is not None else np.empty((0,))
            conf=nms_boxes.conf.cpu().numpy() if nms_boxes is not None else np.empty((0,))
            pred=[(int(c),*map(float,box),float(score)) for box,c,score in zip(xyxy,cls,conf)]
            write_image(folder/'predictions'/f'{path.stem}.png',draw_boxes(changed,pred))
            if labeled:
                if group=='A_Original':
                    shutil.copy2(path,folder/'eval_data'/'images'/path.name)
                else:
                    write_image(folder/'eval_data'/'images'/f'{path.stem}.png',changed)
                shutil.copy2(lbdir/(path.stem+'.txt'),folder/'eval_data'/'labels'/(path.stem+'.txt'))
            n_detections+=len(pred)
            n_with_detection+=bool(pred)
            times.append({'preprocess':proc_ms,'yolo_preprocess':float(res.speed.get('preprocess',0)),
                          'infer':float(res.speed.get('inference',0)),'postprocess':float(res.speed.get('postprocess',0))})
            row=dict(Group=group,Image=path.name,Predictions=len(pred),Has_Detection=int(bool(pred)),
                     Preprocess_ms=proc_ms,Inference_ms=float(res.speed.get('inference',0)))
            if labeled:
                gt=read_gt(lbdir/(path.stem+'.txt'),img.shape[1],img.shape[0])
                tp,fp,fn,wrong=count_matches(gt,pred)
                row.update(GT=len(gt),TP=sum(tp.values()),FP=sum(fp.values()),FN=sum(fn.values()))
                for cid in range(len(NAMES)):
                    counters[cid].update(TP=tp[cid],FP=fp[cid],FN=fn[cid],GT=sum(int(g[0])==cid for g in gt))
                mismatch.update(wrong)
            all_images.append(row)
            if idx % 25 == 0 or idx==len(images):
                print(f'  {idx}/{len(images)}',flush=True)
        avg=lambda name: sum(t[name] for t in times)/max(len(times),1)
        overall=dict(Group=group,Images=len(images),Images_With_Detection=n_with_detection,
                     Total_Predictions=n_detections,Ground_Truth_Available=labeled,
                     OpenCV_ms=round(avg('preprocess'),3),YOLO_Preprocess_ms=round(avg('yolo_preprocess'),3),
                     YOLO_Inference_ms=round(avg('infer'),3),YOLO_Postprocess_ms=round(avg('postprocess'),3))
        if labeled:
            t=sum(c['TP'] for c in counters.values()); f=sum(c['FP'] for c in counters.values()); n=sum(c['FN'] for c in counters.values())
            overall.update(TP=t,FP=f,FN=n,Micro_Precision=round(t/max(t+f,1),6),Micro_Recall=round(t/max(t+n,1),6))
            for cid in range(len(NAMES)):
                c=counters[cid]
                all_class.append(dict(Group=group,Class_ID=cid,Class=NAMES[cid],GT=c['GT'],TP=c['TP'],FP=c['FP'],FN=c['FN'],
                                      Precision=round(c['TP']/max(c['TP']+c['FP'],1),6),Recall=round(c['TP']/max(c['TP']+c['FN'],1),6)))
            for (truth,predicted),count in sorted(mismatch.items()):
                all_wrong.append(dict(Group=group,True_Class=NAMES[truth],Predicted_Class=NAMES[predicted],Count=count))
        if labeled:
            # Official Ultralytics metrics (conf=.001 for PR/AP), not the fixed threshold counts.
            import yaml
            evaluation_dir=folder/'eval_data'
            cfg=dict(path=str(evaluation_dir.resolve()).replace('\\','/'),train='images',val='images',test='images',nc=7,names=NAMES)
            cfg_path=evaluation_dir/'data.yaml'
            cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
            print(f'  Running official Ultralytics mAP on external {group}...',flush=True)
            metrics=model.val(data=str(cfg_path),split='test',imgsz=640,batch=8,workers=2,
                              device=args.device,conf=.001,iou=.70,max_det=300,plots=True,
                              project=str(args.output/'Ultralytics_External'),name=group,
                              exist_ok=False,verbose=False)
            overall.update(Ultralytics_Precision=round(float(metrics.box.mp),6),
                           Ultralytics_Recall=round(float(metrics.box.mr),6),
                           Ultralytics_mAP50=round(float(metrics.box.map50),6),
                           Ultralytics_mAP50_95=round(float(metrics.box.map),6))
            print(f"  Official mAP50={overall['Ultralytics_mAP50']:.4f}, mAP50-95={overall['Ultralytics_mAP50_95']:.4f}")
        all_summary.append(overall)
        print(f'  Images with predictions: {n_with_detection}/{len(images)} | Detections: {n_detections}')
        if labeled: print(f"  Fixed-conf TP/FP/FN: {overall['TP']}/{overall['FP']}/{overall['FN']}")
    write_csv(args.output/'external_predictions_summary.csv',
              ['Group','Images','Images_With_Detection','Total_Predictions','Ground_Truth_Available','OpenCV_ms','YOLO_Preprocess_ms',
               'YOLO_Inference_ms','YOLO_Postprocess_ms','TP','FP','FN','Micro_Precision','Micro_Recall',
               'Ultralytics_Precision','Ultralytics_Recall','Ultralytics_mAP50','Ultralytics_mAP50_95'],all_summary)
    write_csv(args.output/'external_image_results.csv',
              ['Group','Image','Predictions','Has_Detection','Preprocess_ms','Inference_ms','GT','TP','FP','FN'],all_images)
    if labeled:
        write_csv(args.output/'external_class_results.csv',
                  ['Group','Class_ID','Class','GT','TP','FP','FN','Precision','Recall'],all_class)
        write_csv(args.output/'external_misclassification.csv',
                  ['Group','True_Class','Predicted_Class','Count'],all_wrong)
    # Standard Ultralytics AP/mAP on an external set requires complete GT labels.
    # Use a standalone dedicated evaluator to avoid mixing these thresholded counts with AP.
    metadata=dict(created=datetime.now().isoformat(),dataset_type='user-provided external images',
                  images=len(images),weights=str(WEIGHTS),weights_sha256=file_hash(WEIGHTS),
                  external_images=str(imgdir),all_images_labeled=labeled,groups=groups,confidence=args.conf,
                  matching_iou=.5,nms_iou=.7,imgsz=640,exact_dataset_duplicates=len(duplicates),
                  notes='SHA screening does not prove independence. With full GT, official Ultralytics AP/mAP is computed in addition to fixed-conf TP/FP/FN.')
    (args.output/'run_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'README_Methodology.txt').write_text(
        'External PCB image evaluation. Independent origin must be documented by the researcher.\n'
        'With NO labels, detections are visual demonstrations only; counts are NOT accuracy.\n'
        'With complete YOLO labels, fixed confidence 0.25 and IoU 0.50 one-to-one TP/FP/FN are reported.\n'
        'Wrong-class matches contribute one FP and one FN; identical logic to 10b.\n'
        'These thresholded scores are NOT Ultralytics validation P/R/mAP; with complete labels, separate official Ultralytics mAP is calculated using conf=0.001.\n'
        'Exact SHA-256 comparison detects exact duplicate files, not resized, rotated or related-source images.\n'
        'Never tune model, preprocessing or thresholds using external test results.\n',encoding='utf-8')
    print(f'\nDONE: {args.output}')
    print('External predictions are not proof of independence or accuracy without independent ground truth.')

if __name__=='__main__':
    main()
