# -*- coding: utf-8 -*-
"""10 | Compare V1 and Final PCB YOLO26s experiments without retraining.

Run in VSCode: python 10_compare_models.py
Dependencies: pandas, numpy, matplotlib (already used in previous stages).

IMPORTANT: V1 and Final use DIFFERENT test allocations. Cross-version differences
are descriptive, not a paired head-to-head or proof of reduced leakage.
Within each version, the four preprocessing groups share the same fixed test set.
The V1/Final inputs are read-only. This script does not touch model weights.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUPS = ['A_Original', 'B_Gaussian', 'C_CLAHE', 'D_Combined']
LABELS = ['Original', 'Gaussian', 'CLAHE', 'Combined']
CLASSES = ['Short_circuit', 'damged', 'lack_of_part', 'miss_welding',
           'redundant', 'slug', 'spillover']
METRICS = ['Precision', 'Recall', 'mAP50', 'mAP50_95']
METRIC_NAMES = ['Precision', 'Recall', 'mAP@50', 'mAP@50-95']
VERSIONS = ('V1', 'Final')
ROOT = Path(__file__).resolve().parent


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'Missing required CSV: {path}')
    return pd.read_csv(path, encoding='utf-8-sig')


def find_eval(root, version):
    dirs = ([root / 'results' / 'Evaluation', root / 'results' / 'Evaluation_V1']
            if version == 'V1' else [root / 'results' / 'Evaluation_Final'])
    valid = [d for d in dirs if (d / 'overall_results.csv').is_file()
             and (d / 'class_results.csv').is_file()]
    if not valid:
        raise FileNotFoundError(f'{version} evaluation CSV not found. Expected one of: '
                                + ', '.join(str(d) for d in dirs))
    if len(valid) > 1:
        print(f'NOTE: multiple {version} candidates: using {valid[0]}')
    return valid[0]


def require_columns(df, cols, path):
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns {sorted(missing)} in {path}; found: {list(df.columns)}')


def validate_numeric(df, cols, path):
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='raise')
        if not np.all(np.isfinite(df[c])):
            raise ValueError(f'Non-finite {c} in {path}')


def read_version(root, version):
    folder = find_eval(root, version)
    overall_path, cls_path = folder / 'overall_results.csv', folder / 'class_results.csv'
    overall, classes = read_csv(overall_path), read_csv(cls_path)
    require_columns(overall, ['Group'] + METRICS, overall_path)
    require_columns(classes, ['Group', 'Class'] + ['Precision', 'Recall', 'AP50', 'AP50_95'], cls_path)
    if sorted(overall.Group.tolist()) != sorted(GROUPS) or overall.Group.duplicated().any():
        raise ValueError(f'{version}: need exactly four distinct groups {GROUPS}')
    if len(classes) != 28 or classes.duplicated(['Group', 'Class']).any():
        raise ValueError(f'{version}: need exactly 28 unique group/class records')
    for group in GROUPS:
        found = classes.loc[classes.Group == group, 'Class'].tolist()
        if sorted(found) != sorted(CLASSES):
            raise ValueError(f'{version} {group}: unexpected or missing classes: {found}')
    validate_numeric(overall, METRICS, overall_path)
    validate_numeric(classes, ['Precision', 'Recall', 'AP50', 'AP50_95'], cls_path)
    for df, metrics, p in [(overall, METRICS, overall_path),
                           (classes, ['Precision','Recall','AP50','AP50_95'], cls_path)]:
        if ((df[metrics] < 0) | (df[metrics] > 1)).any().any():
            raise ValueError(f'Metric out of [0,1] in {p}')
    # Older V1 code used Inference_ms, newer Final code YOLO_Inference_ms.
    aliases = {
        'YOLO_Inference_ms': ['YOLO_Inference_ms', 'Inference_ms'],
        'YOLO_Preprocess_ms': ['YOLO_Preprocess_ms'],
        'YOLO_Postprocess_ms': ['YOLO_Postprocess_ms', 'Postprocess_ms'],
        'OpenCV_Preprocess_ms': ['OpenCV_Preprocess_ms'],
        'Estimated_Total_ms': ['Estimated_Total_ms'],
    }
    for standard, alternatives in aliases.items():
        match = next((col for col in alternatives if col in overall), None)
        if match:
            overall[standard] = pd.to_numeric(overall[match], errors='raise')
            if (overall[standard] < 0).any() or not np.isfinite(overall[standard]).all():
                raise ValueError(f'Invalid timing values for {version}: {match}')
        else:
            overall[standard] = np.nan
            print(f'NOTE: {version} timing column {standard} unavailable; chart may omit it')
    if version == 'Final':
        for field in ('Test_Images', 'Test_Instances'):
            if field in overall.columns:
                values = pd.to_numeric(overall[field], errors='raise')
                if values.nunique() != 1:
                    raise ValueError(f'Final: test set differs between groups in {field}')
        if 'Test_Images' in overall and int(overall.Test_Images.iloc[0]) != 440:
            raise ValueError('Final: unexpected image count; expected 440')
    overall['Version'] = version
    classes['Version'] = version
    print(f'{version} data: {folder} (4 groups, 7 classes each)')
    return overall, classes, folder


def save_df(df, target):
    df.to_csv(target, index=False, encoding='utf-8-sig', float_format='%.8f')


def style_axes(ax, grid='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis=grid, alpha=0.18)
    ax.set_axisbelow(True)


def save_chart(fig, path):
    fig.savefig(path, dpi=210, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Figure: {path.name}')


def plot_metric_comparison(overall, out):
    colors = {'V1':'#4477AA', 'Final':'#EE8866'}
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    x = np.arange(4)
    for ax, key, label in zip(axs.flat, METRICS, METRIC_NAMES):
        for version, offset in [('V1', -0.19), ('Final', 0.19)]:
            subset = overall.loc[overall.Version == version].set_index('Group').loc[GROUPS]
            ax.bar(x + offset, subset[key].to_numpy()*100, width=0.36,
                   label=version, color=colors[version])
        ax.set_xticks(x, LABELS)
        ax.set_ylim(0, 105)
        ax.set_ylabel('%')
        ax.set_title(label)
        style_axes(ax)
    axs[0,0].legend(frameon=False)
    fig.suptitle('V1 vs Final | Different test sets: descriptive comparison only', fontsize=14)
    fig.tight_layout()
    save_chart(fig, out / 'Fig01_V1_Final_Overall_Metrics.png')


def plot_ap_heatmap(classes, out, metric, filename):
    lookup = classes.set_index(['Version','Group','Class'])
    arr = np.asarray([[float(lookup.loc[(v,g,c), metric]) * 100 for c in CLASSES]
                      for v in VERSIONS for g in GROUPS])
    fig, ax = plt.subplots(figsize=(12, 6.6))
    im = ax.imshow(arr, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    rows = [f'{v} / {LABELS[j]}' for v in VERSIONS for j in range(4)]
    ax.set_yticks(range(8), rows)
    ax.set_xticks(range(7), CLASSES, rotation=30, ha='right')
    ax.axhline(3.5, color='black', lw=1.5)
    for i in range(8):
        for j in range(7):
            num = arr[i,j]
            ax.text(j, i, f'{num:.1f}', ha='center', va='center', fontsize=9,
                    color='white' if num > 62 else 'black')
    fig.colorbar(im, ax=ax, label='AP (%)')
    ax.set_title(f'{metric} by defect class | Tests differ between versions')
    fig.tight_layout()
    save_chart(fig, out / filename)


def plot_baseline_differences(overall, classes, out):
    base = overall.set_index(['Version','Group'])
    change = [(base.loc[('Final','A_Original'), k] - base.loc[('V1','A_Original'), k])*100 for k in METRICS]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(METRIC_NAMES, change, color=['#4477AA' if x>=0 else '#BB5566' for x in change])
    for i,x in enumerate(change):
        ax.text(i, x + (0.35 if x>=0 else -0.5), f'{x:+.2f}', ha='center',
                va='bottom' if x>=0 else 'top')
    ax.axhline(0, color='#555555', lw=0.8)
    ax.set_ylabel('Final - V1 (percentage points)')
    ax.set_title('Original mode | Descriptive difference (unpaired test sets)')
    style_axes(ax)
    fig.tight_layout()
    save_chart(fig, out / 'Fig02_Original_Model_Difference.png')

    cl = classes[classes.Group == 'A_Original'].set_index(['Version','Class'])
    delta = np.array([(cl.loc[('Final',c),'AP50'] - cl.loc[('V1',c),'AP50'])*100 for c in CLASSES])
    fig, ax = plt.subplots(figsize=(10,4.8))
    ax.barh(CLASSES[::-1], delta[::-1], color=['#4477AA' if x>=0 else '#BB5566' for x in delta[::-1]])
    ax.axvline(0, color='#555555', lw=0.8)
    ax.set_xlabel('Final - V1 AP50 (percentage points)')
    ax.set_title('Original mode | Per-class descriptive change')
    style_axes(ax, grid='x')
    fig.tight_layout()
    save_chart(fig, out / 'Fig04_Original_Per_Class_Change.png')


def plot_speed(overall, out):
    if overall['Estimated_Total_ms'].isna().any():
        print('NOTE: missing timing columns; skip timing chart')
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(4)
    for v, off, color in [('V1',-0.19,'#4477AA'),('Final',0.19,'#EE8866')]:
        data = overall[overall.Version==v].set_index('Group').loc[GROUPS]
        ax.bar(x+off, data['Estimated_Total_ms'], width=0.36, color=color, label=v)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel('Estimated total (ms/image)')
    ax.set_title('Separate-stage timing sums | NOT end-to-end latency')
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    save_chart(fig, out/'Fig05_Estimated_Time_Comparison.png')


def load_training(path, version):
    if not path.is_file():
        print(f'NOTE: {version} training CSV unavailable: {path}')
        return None
    df = read_csv(path)
    required = ['epoch','metrics/mAP50(B)','metrics/mAP50-95(B)','train/box_loss','val/box_loss']
    require_columns(df, required, path)
    validate_numeric(df, required, path)
    df['Version'] = version
    return df.sort_values('epoch')


def plot_training(root, out):
    paths = {
        'V1': root/'results'/'PCB_YOLO26s_Baseline'/'results.csv',
        'Final': root/'results'/'PCB_YOLO26s_Final_Exploratory'/'results.csv',
    }
    if not paths['Final'].exists():
        alternative = root/'results'/'PCB_YOLO26s_Final'/'results.csv'
        if alternative.exists(): paths['Final'] = alternative
    found = {v: load_training(p, v) for v,p in paths.items()}
    if not any(x is not None for x in found.values()):
        return False
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    keys = [('metrics/mAP50(B)','Validation mAP@50 (%)',100),
            ('metrics/mAP50-95(B)','Validation mAP@50-95 (%)',100),
            ('train/box_loss','Train box loss',1),('val/box_loss','Validation box loss',1)]
    for ax,(key,title,scale) in zip(axs.flat,keys):
        for v,color in [('V1','#4477AA'),('Final','#EE8866')]:
            df = found[v]
            if df is None: continue
            ax.plot(df['epoch'], df[key]*scale, lw=1.8, label=v, color=color)
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        style_axes(ax)
    axs[0,0].legend(frameon=False)
    fig.suptitle('Training curves | Validation sets differ', fontsize=14)
    fig.tight_layout()
    save_chart(fig, out/'Fig06_Training_Curves.png')
    summaries = []
    for v,d in found.items():
        if d is not None:
            summaries.append({'Version':v,'Epochs_Recorded':len(d),
                              'Best_Val_mAP50':d['metrics/mAP50(B)'].max(),
                              'Best_Val_mAP50_95':d['metrics/mAP50-95(B)'].max(),
                              'Last_Epoch':int(d.epoch.max()),
                              'Source':str(paths[v])})
    save_df(pd.DataFrame(summaries),out/'training_summary.csv')
    return True


def find_results_csv(root, filename, preferred=()):
    for rel in preferred:
        p = root / rel / filename
        if p.is_file(): return p
    matches = list((root / 'results').glob('*/' + filename))
    return sorted(matches, key=lambda p: str(p))[0] if matches else None


def plot_optional_overlap(root, out):
    # The final scan reuses the V3 scanner, so its file is also called overlap_summary_v3.csv.
    final = root / 'results' / 'Dataset_Verification_Final' / 'overlap_summary_v3.csv'
    older = find_results_csv(root, 'V1_V2_V3_overlap_comparison.csv',
                             ['Dataset_Verification_V3','Dataset_Refinement_V3',
                              'Dataset_Verification_V2','Dataset_Rebuild'])
    if not final.is_file() or older is None:
        print('NOTE: optional overlap comparison unavailable (requires Final + V1/V2/V3 scans).')
        return
    a, b = read_csv(older), read_csv(final)
    keys = ['train_vs_valid','train_vs_test','valid_vs_test']
    must = ['Comparison','Flagged_Ratio_V1','Flagged_Ratio_V2','Flagged_Ratio']
    require_columns(a, must, older)
    require_columns(b, ['Comparison','Flagged_Ratio'], final)
    if set(keys)-set(a.Comparison) or set(keys)-set(b.Comparison):
        print('NOTE: overlap rows incomplete; skipping plot')
        return
    a,b = a.set_index('Comparison'),b.set_index('Comparison')
    rows=[]
    for k in keys:
        rows.append({'Comparison':k,'V1':float(a.loc[k,'Flagged_Ratio_V1']),
                     'V2':float(a.loc[k,'Flagged_Ratio_V2']),
                     'V3':float(a.loc[k,'Flagged_Ratio']),
                     'Final':float(b.loc[k,'Flagged_Ratio'])})
    df=pd.DataFrame(rows)
    save_df(df,out/'dataset_overlap_screening_comparison.csv')
    fig,ax=plt.subplots(figsize=(11,5))
    x=np.arange(3)
    for j, (name,clr) in enumerate([('V1','#4477AA'),('V2','#66AA99'),
                                    ('V3','#CCBB44'),('Final','#EE8866')]):
        ax.bar(x+(j-1.5)*0.19,df[name]*100,width=0.18,label=name,color=clr)
    ax.set_xticks(x,['Train / Valid','Train / Test','Valid / Test'])
    ax.set_ylabel('Candidate query images (%)')
    ax.set_ylim(0,100)
    ax.set_title('Cross-split similarity screening | Candidates are NOT proven duplicates')
    ax.legend(frameon=False,ncol=4)
    style_axes(ax)
    fig.tight_layout()
    save_chart(fig,out/'Fig07_Dataset_Overlap_Screening.png')
    print('NOTE: versions may have differing screening settings; compare descriptively.')


def plot_optional_class_distribution(root, out):
    old=find_results_csv(root,'class_distribution.csv',['Dataset_Analysis','Dataset_Analysis_V1'])
    final=root/'results'/'Dataset_Final'/'class_distribution_final.csv'
    if old is None or not final.is_file():
        print('NOTE: optional V1/Final class distribution CSVs unavailable.')
        return
    a,b=read_csv(old),read_csv(final)
    if not set(['Class','train','valid','test']).issubset(a):
        print('NOTE: V1 class distribution format differs; skipped chart')
        return
    if not set(['Split','Class','Final_Instances']).issubset(b):
        print('NOTE: Final class distribution format differs; skipped chart')
        return
    values=[]
    for c in CLASSES:
        aa=a[a.Class==c]
        if len(aa)!=1: continue
        bb=b[(b.Class==c)&(b.Split=='train')]
        if len(bb)!=1: continue
        values.append((c,int(aa.iloc[0]['train']),int(bb.iloc[0]['Final_Instances'])))
    if len(values)!=7:
        print('NOTE: incomplete training class distribution; skipped')
        return
    df=pd.DataFrame(values,columns=['Class','V1_Train','Final_Train'])
    save_df(df,out/'train_class_distribution_comparison.csv')
    fig,ax=plt.subplots(figsize=(11,5))
    x=np.arange(7)
    ax.bar(x-.19,df.V1_Train,width=.36,label='V1 train',color='#4477AA')
    ax.bar(x+.19,df.Final_Train,width=.36,label='Final train',color='#EE8866')
    ax.set_xticks(x,CLASSES,rotation=25,ha='right')
    ax.set_ylabel('Bounding-box annotations')
    ax.set_title('Training annotations by defect class (different allocations)')
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    save_chart(fig,out/'Fig08_Train_Class_Distribution.png')


def compare_within_version(overall,classes):
    rows=[]
    for version in VERSIONS:
        subset=overall[overall.Version==version].set_index('Group')
        ref=subset.loc['A_Original']
        for group in GROUPS:
            row={'Version':version,'Group':group}
            for m in METRICS:
                row[m+'_Delta_vs_Original_pp']=(subset.loc[group,m]-ref[m])*100
            rows.append(row)
    return pd.DataFrame(rows)


def create_summary(out, overall,classes,notes):
    lookup=overall.set_index(['Version','Group'])
    lines=['PCB YOLO26s | V1 vs Final model comparison',
           '='*57,'Generated: '+datetime.now().strftime('%Y-%m-%d %H:%M:%S'),'',
           'IMPORTANT STUDY DESIGN NOTES:',
           '* V1 and Final test-set allocations are DIFFERENT; cross-version comparisons are DESCRIPTIVE ONLY.',
           '* The four preprocessing methods within each version use a shared fixed test set.',
           '* Cross-version performance differences do not prove that splitting alone caused improvement or decline.',
           '* Final residual visual-similarity candidates remain unconfirmed; no claim of complete independence.',
           '* Times combine separately measured stages and omit some I/O; not deployment end-to-end latency.',
           '* AP50 is class-wise, not image-level accuracy; rare classes have unstable estimates.','',
           'Original-image evaluation:']
    for v in VERSIONS:
        row=lookup.loc[(v,'A_Original')]
        lines.append(f"  {v}: P={row['Precision']*100:.2f}%  R={row['Recall']*100:.2f}%  "
                     f"mAP50={row['mAP50']*100:.2f}%  mAP50-95={row['mAP50_95']*100:.2f}%")
    lines += ['', 'Within-version result (by mAP@50):']
    for v in VERSIONS:
        z=overall[overall.Version==v].sort_values('mAP50',ascending=False)
        lines.append('  '+v+': '+', '.join(f"{r.Group} {r.mAP50*100:.2f}%" for r in z.itertuples()))
    lines += ['', 'Source paths:'] + ['  '+p for p in notes] + ['',
        'NEXT: Fixed-confidence false-positive / false-negative comparison on Final test images.']
    (out/'README_Research_Interpretation.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description='Compare V1 and Final frozen-model evaluations')
    ap.add_argument('--root',type=Path,default=ROOT,help='Project root containing results/')
    ap.add_argument('--out',type=Path,default=None,help='Output folder (must not already exist)')
    args=ap.parse_args()
    root=args.root.expanduser().resolve()
    out=(args.out.expanduser().resolve() if args.out else root/'results'/'Comparison_V1_Final')
    if out.exists():
        raise FileExistsError(f'Output already exists; preserving prior results: {out}. '
                              'Rename the existing folder or use --out NEW_PATH.')
    data=[]; classdata=[]; sources=[]
    for version in VERSIONS:
        x,c,where=read_version(root,version)
        data.append(x);classdata.append(c)
        sources.extend([str(where/'overall_results.csv'),str(where/'class_results.csv')])
    overall=pd.concat(data,ignore_index=True)
    classes=pd.concat(classdata,ignore_index=True)
    overall['Group']=pd.Categorical(overall.Group,categories=GROUPS,ordered=True)
    overall=overall.sort_values(['Version','Group']).reset_index(drop=True)
    classes['Class']=pd.Categorical(classes.Class,categories=CLASSES,ordered=True)
    classes=classes.sort_values(['Version','Group','Class']).reset_index(drop=True)
    # Results are now validated; only create output after all mandatory input checks.
    out.mkdir(parents=True)
    save_df(overall,out/'all_overall_results.csv')
    save_df(classes,out/'all_class_results.csv')
    originals=overall[overall.Group=='A_Original'].copy()
    save_df(originals,out/'original_model_comparison.csv')
    within=compare_within_version(overall,classes)
    save_df(within,out/'within_version_preprocessing_delta.csv')
    clsrows=[]
    for c in CLASSES:
        record={'Class':c}
        for v in VERSIONS:
            r=classes[(classes.Version==v)&(classes.Group=='A_Original')&(classes.Class==c)].iloc[0]
            record[v+'_AP50']=float(r.AP50)
            record[v+'_AP50_95']=float(r.AP50_95)
        record['AP50_Final_minus_V1_pp']=(record['Final_AP50']-record['V1_AP50'])*100
        clsrows.append(record)
    save_df(pd.DataFrame(clsrows),out/'original_per_class_comparison.csv')
    plot_metric_comparison(overall,out)
    plot_baseline_differences(overall,classes,out)
    plot_ap_heatmap(classes,out,'AP50','Fig03_Class_AP50_Heatmap.png')
    plot_ap_heatmap(classes,out,'AP50_95','Fig03b_Class_AP50_95_Heatmap.png')
    plot_speed(overall,out)
    plot_training(root,out)
    plot_optional_overlap(root,out)
    plot_optional_class_distribution(root,out)
    create_summary(out,overall,classes,sources)
    metadata={'created_at':datetime.now().isoformat(),'root':str(root),
              'source_files':sources,'V1_test_same_as_Final_test':False,
              'within_version_groups_same_test':True,
              'not_retrained':True,'test_aggregation':'unpaired descriptive',
              'version_note':'V1/Final evaluations used different test allocations; not a causal inference'}
    (out/'comparison_metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nSUCCESS: comparison finished')
    print('Output folder:',out)
    print('Notice: cross-version test sets are different; interpret deltas descriptively.')


if __name__=='__main__':
    main()
