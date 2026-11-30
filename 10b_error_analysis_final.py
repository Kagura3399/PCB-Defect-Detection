# -*- coding: utf-8 -*-
"""10b | Final YOLO26s: fixed-threshold error analysis on four test variants.

Run from VSCode or terminal: python 10b_error_analysis_final.py
Requires pre-generated experiments_final from 09_evaluate_final.py.
No training, no model tuning and no modification to dataset_final.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset_final'
PREP = ROOT / 'experiments_final'
WEIGHTS = ROOT / 'results' / 'PCB_YOLO26s_Final_Exploratory' / 'weights' / 'best.pt'
OUT = ROOT / 'results' / 'Error_Analysis_Final'
GROUPS = ('A_Original', 'B_Gaussian', 'C_CLAHE', 'D_Combined')
NAMES = ('Short_circuit', 'damged', 'lack_of_part', 'miss_welding', 'redundant', 'slug', 'spillover')
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def digest(p: Path):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def imread(p: Path):
    arr = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f'Cannot read image: {p}')
    return img


def imwrite(p: Path, img):
    ok, buf = cv2.imencode(p.suffix, img)
    if not ok:
        raise RuntimeError(f'Cannot encode: {p}')
    buf.tofile(str(p))


def write_csv(p: Path, fields, rows):
    with p.open('w', encoding='utf-8-sig', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def read_gt(label_path: Path, width: int, height: int):
    """Returns array of [class, x1,y1,x2,y2] in original pixel coordinates."""
    if not label_path.exists():
        raise FileNotFoundError(f'Missing label: {label_path}')
    output = []
    for line_num, line in enumerate(label_path.read_text(encoding='utf-8-sig').splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f'{label_path}:{line_num}: expected 5 YOLO box entries')
        cid = int(parts[0]); x, y, w, h = map(float, parts[1:])
        if cid not in range(7) or min(x,y,w,h) < 0 or max(x,y,w,h) > 1 or w <= 0 or h <= 0:
            raise ValueError(f'Invalid label at {label_path}:{line_num}')
        x1, y1 = (x-w/2)*width, (y-h/2)*height
        x2, y2 = (x+w/2)*width, (y+h/2)*height
        output.append([cid, max(0.,x1), max(0.,y1), min(float(width),x2), min(float(height),y2)])
    return np.asarray(output, dtype=np.float32).reshape(-1,5)


def iou_matrix(gt, preds):
    """Rows GT, columns predictions. Arrays [cls,x1,y1,x2,y2,(confidence)]."""
    if not len(gt) or not len(preds):
        return np.zeros((len(gt), len(preds)), dtype=np.float32)
    a = gt[:, 1:5]
    b = preds[:, 1:5]
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:4])
    wh = np.maximum(hi-lo, 0)
    inter = wh[...,0] * wh[...,1]
    area_a = np.maximum(a[:,2]-a[:,0],0)*np.maximum(a[:,3]-a[:,1],0)
    area_b = np.maximum(b[:,2]-b[:,0],0)*np.maximum(b[:,3]-b[:,1],0)
    return inter / np.maximum(area_a[:,None]+area_b[None,:]-inter, 1e-9)


def associate(gt, pred, threshold):
    """Two-stage one-to-one IoU matching. First same-class TP, then cross-class.

    Remaining predictions are FP, remaining GT are FN. A cross-class match is
    counted once as a wrong-class prediction, and contributes both FP and FN.
    """
    mat = iou_matrix(gt,pred)
    used_g = set(); used_p = set(); tp = []; wrong = []
    for same_only in (True, False):
        eligible = []
        for gi in range(len(gt)):
            if gi in used_g:
                continue
            for pi in range(len(pred)):
                if pi in used_p or mat[gi,pi] < threshold:
                    continue
                is_same = int(gt[gi,0]) == int(pred[pi,0])
                if is_same != same_only:
                    continue
                eligible.append((float(mat[gi,pi]), gi, pi))
        eligible.sort(reverse=True)
        for overlap, gi, pi in eligible:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi); used_p.add(pi)
            (tp if same_only else wrong).append((gi,pi,overlap))
    missed = [i for i in range(len(gt)) if i not in used_g]
    extra = [i for i in range(len(pred)) if i not in used_p]
    return tp, wrong, missed, extra


def draw_box(img, row, label, color):
    _, x1,y1,x2,y2 = row[:5]
    x1,y1,x2,y2 = [int(round(v)) for v in (x1,y1,x2,y2)]
    cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.43,1)
    text_y = max(15,y1-4)
    cv2.rectangle(img,(x1,max(0,text_y-th-3)),(min(img.shape[1]-1,x1+tw+4),text_y+3),color,-1)
    cv2.putText(img,label,(x1+2,text_y),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)


def case_figure(path, group, stem, gt, pred, status, conf):
    img = imread(path)
    gt_img = img.copy(); pd_img = img.copy()
    for v in gt:
        draw_box(gt_img,v,NAMES[int(v[0])],(40,170,40))
    for v in pred:
        draw_box(pd_img,v,f'{NAMES[int(v[0])]} {v[5]:.2f}',(35,65,225))
    h,w = img.shape[:2]; scale = min(700/max(h,w), 2)
    s = (max(1,round(w*scale)),max(1,round(h*scale)))
    left=cv2.resize(gt_img,s,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    right=cv2.resize(pd_img,s,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    panel=np.full((s[1]+62,s[0]*2+16,3),245,np.uint8)
    panel[48:48+s[1],:s[0]]=left
    panel[48:48+s[1],s[0]+16:]=right
    cv2.putText(panel,f'{group} | {status}',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,20,20),1,cv2.LINE_AA)
    cv2.putText(panel,'Ground truth',(8,40),cv2.FONT_HERSHEY_SIMPLEX,.52,(40,130,40),1,cv2.LINE_AA)
    cv2.putText(panel,f'Predictions  conf>={conf}',(s[0]+20,40),cv2.FONT_HERSHEY_SIMPLEX,.52,(35,65,190),1,cv2.LINE_AA)
    return panel


def main():
    parser=argparse.ArgumentParser(description='Final YOLO26s false positives, missed defects, class errors')
    parser.add_argument('--conf',type=float,default=.25,help='Fixed detection confidence, default 0.25')
    parser.add_argument('--match-iou',type=float,default=.50,help='GT/pred match threshold, default 0.50')
    parser.add_argument('--device',default='0')
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--max-cases',type=int,default=3,help='Number of examples per target class; 0 disables')
    parser.add_argument('--weights',type=Path,default=WEIGHTS)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    if not (0<args.conf<1 and 0<args.match_iou<=1 and args.batch>0 and args.max_cases>=0):
        parser.error('conf in (0,1), match-iou in (0,1], batch>0, max-cases>=0 required')
    out=args.out.resolve()
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}. Results are protected. Use --out NEW_PATH.')
    if not args.weights.is_file():
        raise FileNotFoundError(f'Model not found: {args.weights}')
    if not (DATASET/'data.yaml').exists():
        raise FileNotFoundError(f'Missing {DATASET / "data.yaml"}')
    import yaml
    cfg=yaml.safe_load((DATASET/'data.yaml').read_text(encoding='utf-8-sig'))
    names=cfg['names']
    names=[names[str(i)] if str(i) in names else names[i] for i in range(7)] if isinstance(names,dict) else names
    if list(names)!=list(NAMES):
        raise RuntimeError(f'Unexpected class order: {names}')
    from ultralytics import YOLO
    import torch
    if args.device!='cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check .venv or pass --device cpu')
    input_index={}; reference_stems=None
    for group in GROUPS:
        img_dir=PREP/group/'images'; lbl_dir=PREP/group/'labels'
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            raise FileNotFoundError(f'Missing prepared files for {group}. Run 09_evaluate_final.py first.')
        images=sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS])
        stems={p.stem for p in images}
        if len(images)!=440 or len(stems)!=440 or {p.stem for p in lbl_dir.glob('*.txt')}!=stems:
            raise RuntimeError(f'{group}: expected 440 unique images and labels; found {len(images)} images')
        if reference_stems is None: reference_stems=stems
        if stems!=reference_stems:
            raise RuntimeError(f'{group}: image stems differ from other groups')
        input_index[group]=images
    out.mkdir(parents=True)
    case_folder=out/'Case_Comparison'; case_folder.mkdir()
    metadata=dict(created=datetime.now().isoformat(), model=str(args.weights.resolve()),
                  model_sha256=digest(args.weights),dataset=str(DATASET),
                  test_images=440, groups=GROUPS, conf=args.conf, matching_iou=args.match_iou,
                  matching='Two-stage one-to-one IoU matching: same class first; then different class',
                  note='Thresholded FP/FN counts are not Ultralytics mAP/precision/recall. '
                       'Cross-class matches contribute one FP for prediction and one FN for ground truth. '
                       'Exploratory model, remaining cross-split similarity not fully verified.')
    (out/'run_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    model=YOLO(str(args.weights.resolve()))
    all_events=[]; img_rows=[]; class_rows=[]; summary=[]; confusion_rows=[]; image_cache={}
    for group in GROUPS:
        print(f'\n===== {group} =====',flush=True)
        counts=defaultdict(Counter)
        confusion=Counter()
        total_gt=total_pred=0
        paths=input_index[group]
        # Use predict on a list with batches; output alignment is verified.
        for start in range(0,len(paths),args.batch):
            chunk=paths[start:start+args.batch]
            results=model.predict(source=[str(p) for p in chunk], batch=args.batch,
                                  imgsz=640, conf=args.conf, iou=.7, max_det=300,
                                  augment=False, device=args.device, verbose=False, save=False)
            if len(results)!=len(chunk):
                raise RuntimeError('Prediction image count mismatch')
            for path,res in zip(chunk,results):
                if Path(res.path).stem != path.stem:
                    raise RuntimeError(f'Prediction output order mismatch: {path} vs {res.path}')
                h,w=res.orig_shape
                gt=read_gt(PREP/group/'labels'/f'{path.stem}.txt',w,h)
                boxes=res.boxes
                pred=np.empty((0,6),dtype=np.float32)
                if boxes is not None and len(boxes):
                    pred=np.column_stack((boxes.cls.cpu().numpy().astype(np.float32),
                                          boxes.xyxy.cpu().numpy().astype(np.float32),
                                          boxes.conf.cpu().numpy().astype(np.float32)))
                total_gt+=len(gt); total_pred+=len(pred)
                tp,wrong,missed,extra=associate(gt,pred,args.match_iou)
                for gi,pi,iou in tp:
                    cid=int(gt[gi,0]); counts[cid]['TP']+=1
                    confusion[(cid,cid)]+=1
                    all_events.append(dict(Group=group,Image=path.name,Type='TP',True_Class=NAMES[cid],Pred_Class=NAMES[cid],IoU=iou,Confidence=float(pred[pi,5])))
                for gi,pi,iou in wrong:
                    true_cls=int(gt[gi,0]); pred_cls=int(pred[pi,0]); counts[true_cls]['Wrong_Class_Out']+=1
                    counts[pred_cls]['Wrong_Class_In']+=1
                    confusion[(true_cls,pred_cls)]+=1
                    all_events.append(dict(Group=group,Image=path.name,Type='Wrong_Class',True_Class=NAMES[true_cls],Pred_Class=NAMES[pred_cls],IoU=iou,Confidence=float(pred[pi,5])))
                for gi in missed:
                    cid=int(gt[gi,0]); counts[cid]['Unmatched_FN']+=1
                    confusion[(cid,7)]+=1
                    all_events.append(dict(Group=group,Image=path.name,Type='FN',True_Class=NAMES[cid],Pred_Class='Background',IoU='',Confidence=''))
                for pi in extra:
                    cid=int(pred[pi,0]); counts[cid]['Unmatched_FP']+=1
                    confusion[(7,cid)]+=1
                    all_events.append(dict(Group=group,Image=path.name,Type='FP',True_Class='Background',Pred_Class=NAMES[cid],IoU='',Confidence=float(pred[pi,5])))
                row=dict(Group=group,Image=path.name,GT_Count=len(gt),Prediction_Count=len(pred),
                         TP=len(tp),FP=len(extra)+len(wrong),FN=len(missed)+len(wrong),
                         Misclassification=len(wrong),Unmatched_FP=len(extra),Unmatched_FN=len(missed))
                img_rows.append(row)
                if row['FP'] or row['FN']:
                    image_cache[(group,path.name)]=(path,gt,pred,row)
            print(f'  Processed {min(start+len(chunk),len(paths))}/{len(paths)}',flush=True) if (start//args.batch+1)%10==0 or start+len(chunk)==len(paths) else None
        group_TP=sum(counts[c]['TP'] for c in range(7))
        group_wrong=sum(counts[c]['Wrong_Class_Out'] for c in range(7))
        unmatched_fp=sum(counts[c]['Unmatched_FP'] for c in range(7))
        unmatched_fn=sum(counts[c]['Unmatched_FN'] for c in range(7))
        group_FP=unmatched_fp+group_wrong; group_FN=unmatched_fn+group_wrong
        assert total_gt==group_TP+group_wrong+unmatched_fn
        assert total_pred==group_TP+group_wrong+unmatched_fp
        if total_gt!=1569: raise RuntimeError(f'{group}: GT labels changed! expected 1569, found {total_gt}')
        summary.append(dict(Group=group,Images=len(paths),GT_Instances=total_gt,Predictions=total_pred,
                            TP=group_TP,FP=group_FP,FN=group_FN,Wrong_Class=group_wrong,
                            Unmatched_FP=unmatched_fp,Unmatched_FN=unmatched_fn,
                            Micro_Precision=group_TP/(group_TP+group_FP) if total_pred else 0,
                            Micro_Recall=group_TP/(group_TP+group_FN) if total_gt else 0))
        for cid in range(7):
            c=counts[cid]; tp=c['TP']; fp=c['Unmatched_FP']+c['Wrong_Class_In']; fn=c['Unmatched_FN']+c['Wrong_Class_Out']
            class_rows.append(dict(Group=group,Class_ID=cid,Class=NAMES[cid],TP=tp,FP=fp,FN=fn,
                                   Unmatched_FP=c['Unmatched_FP'],Unmatched_FN=c['Unmatched_FN'],
                                   Wrong_Class_In=c['Wrong_Class_In'],Wrong_Class_Out=c['Wrong_Class_Out'],
                                   Precision=tp/(tp+fp) if tp+fp else 0,
                                   Recall=tp/(tp+fn) if tp+fn else 0))
        for (t,p), n in sorted(confusion.items()):
            confusion_rows.append(dict(Group=group,True_Class='Background' if t==7 else NAMES[t],
                                       Pred_Class='Background' if p==7 else NAMES[p],Count=n))
        print(f"{group}: TP={group_TP} FP={group_FP} FN={group_FN} Wrong_Class={group_wrong} "
              f"MicroP={summary[-1]['Micro_Precision']:.4f} MicroR={summary[-1]['Micro_Recall']:.4f}",flush=True)
    write_csv(out/'overall_error_summary.csv',list(summary[0]),summary)
    write_csv(out/'class_error_summary.csv',list(class_rows[0]),class_rows)
    write_csv(out/'detection_events.csv',list(all_events[0]),all_events)
    write_csv(out/'image_error_summary.csv',list(img_rows[0]),img_rows)
    write_csv(out/'misclassification_summary.csv',['Group','True_Class','Pred_Class','Count'],
              [r for r in confusion_rows if r['True_Class'] not in ('Background',r['Pred_Class']) and r['Pred_Class']!='Background'])
    write_csv(out/'confusion_counts.csv',['Group','True_Class','Pred_Class','Count'],confusion_rows)

    # Representative cases: by class, prioritize missed detections, then misclassifications, then FP.
    selected=[]
    for group in GROUPS:
        rows_by_image=defaultdict(list)
        for ev in all_events:
            if ev['Group']==group and ev['Type']!='TP': rows_by_image[ev['Image']].append(ev)
        for cid,name in enumerate(NAMES):
            candidates=[]
            for fname,evs in rows_by_image.items():
                impact=sum(3 for x in evs if x['Type']=='FN' and x['True_Class']==name)
                impact+=sum(3 for x in evs if x['Type']=='Wrong_Class' and x['True_Class']==name)
                impact+=sum(2 for x in evs if x['Type']=='Wrong_Class' and x['Pred_Class']==name)
                impact+=sum(1 for x in evs if x['Type']=='FP' and x['Pred_Class']==name)
                if impact: candidates.append((impact,fname))
            for rank,(_impact,fname) in enumerate(sorted(candidates,key=lambda x:(-x[0],x[1]))[:args.max_cases],1):
                path,gt,pred,record=image_cache[(group,fname)]
                fig=case_figure(path,group,path.stem,gt,pred,
                                f"TP {record['TP']} FP {record['FP']} FN {record['FN']}",args.conf)
                output_name=f'{group}_{cid:02d}_{rank:02d}_{path.stem[:65]}.png'
                imwrite(case_folder/output_name,fig)
                selected.append(dict(Group=group,Class=name,Rank=rank,Image=fname,
                                     TP=record['TP'],FP=record['FP'],FN=record['FN'],Figure=output_name))
    write_csv(out/'selected_cases.csv',['Group','Class','Rank','Image','TP','FP','FN','Figure'],selected)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xx=np.arange(len(GROUPS)); color=['#4c78a8','#f58518','#54a24b','#e45756']
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,field in zip(axes,['FP','FN']):
        vals=[r[field] for r in summary]
        ax.bar(xx,vals,color=color)
        ax.set_xticks(xx,['Original','Gaussian','CLAHE','Combined'])
        ax.set_title(f'{field} counts at confidence {args.conf}, IoU {args.match_iou}')
        ax.set_ylabel('Detection counts')
        for i,v in enumerate(vals):ax.text(i,v+max(vals)*.015,str(v),ha='center')
        ax.set_ylim(0,max(vals)*1.18 if max(vals) else 1)
    fig.tight_layout();fig.savefig(out/'Fig01_FP_FN_Comparison.png',dpi=210);plt.close(fig)
    conf_mat=np.zeros((8,8),dtype=np.int64)
    for row in confusion_rows:
        if row['Group']!='A_Original':continue
        ti=7 if row['True_Class']=='Background' else NAMES.index(row['True_Class'])
        pi=7 if row['Pred_Class']=='Background' else NAMES.index(row['Pred_Class'])
        conf_mat[ti,pi]+=row['Count']
    fig,ax=plt.subplots(figsize=(10,8));heat=ax.imshow(conf_mat,cmap='Blues')
    ax.set_xticks(range(8),[*NAMES,'Background'],rotation=40,ha='right')
    ax.set_yticks(range(8),[*NAMES,'Background'])
    ax.set_xlabel('Predicted class');ax.set_ylabel('Ground truth class')
    ax.set_title(f'Original | one-to-one confusion counts (conf {args.conf}, IoU {args.match_iou})')
    for i in range(8):
        for j in range(8):
            if conf_mat[i,j]:
                ax.text(j,i,str(conf_mat[i,j]),ha='center',va='center',fontsize=8,
                        color='white' if conf_mat[i,j] > np.max(conf_mat)*.45 else 'black')
    fig.colorbar(heat,ax=ax);fig.tight_layout()
    fig.savefig(out/'Fig02_Original_Confusion_Counts.png',dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=False)
    for ax,field in zip(axes,['FP','FN']):
        vals=np.array([[r[field] for r in class_rows if r['Group']==group] for group in GROUPS])
        im=ax.imshow(vals,cmap='Blues',aspect='auto')
        ax.set_yticks(range(4),['Original','Gaussian','CLAHE','Combined'])
        ax.set_xticks(range(7),NAMES,rotation=40,ha='right')
        ax.set_title(f'{field} by class')
        for i in range(4):
            for j in range(7):
                ax.text(j,i,str(vals[i,j]),ha='center',va='center',fontsize=9,
                        color='white' if vals[i,j] > vals.max()*.55 else 'black')
        fig.colorbar(im,ax=ax,fraction=.045,pad=.03)
    fig.tight_layout();fig.savefig(out/'Fig03_Per_Class_FP_FN_Heatmaps.png',dpi=205);plt.close(fig)
    (out/'README_Methodology.txt').write_text(
        'Final YOLO26s thresholded error analysis\n'
        f'Confidence threshold: {args.conf}; matching IoU: {args.match_iou}; NMS IoU: 0.7.\n'
        'Matching: same-class highest-IoU pairs first, then cross-class highest-IoU pairs. '
        'Each GT and prediction is matched at most once.\n'
        'TP: correctly classified matched pair. Wrong_Class: matched same location but wrong class, '
        'counted as one FP for predicted class and one FN for true class.\n'
        'Unmatched prediction: FP. Unmatched GT: FN.\n'
        'Summary uses micro precision and recall for this specific confidence/IoU setting. '
        'These differ from Ultralytics validation Precision, Recall and mAP which use PR operating points.\n'
        'The per-image case visualizations show ALL GT/predicted boxes. Image-level FP/FN counts '
        'refer to errors under the matching rule; visual labels are not error-level classifications.\n'
        'No training, no test tuning, and no modification of source images or labels.\n'
        'Residual cross-split visual similarity has not been fully resolved, so independence is not proven.\n',
        encoding='utf-8')
    print(f'\nDONE: {out}')
    print('Generated tables and charts; selected-case images:',len(selected))
    print('No model training or source-data modification performed.')


if __name__=='__main__':
    main()
