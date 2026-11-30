"""Train YOLO26s on the fixed final PCB split; do not evaluate on test here."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset_final'
AUDIT = ROOT / 'results' / 'Dataset_Verification_Final'
BASELINE = ROOT / 'results' / 'PCB_YOLO26s_Baseline' / 'args.yaml'
WEIGHTS = ROOT / 'yolo26s.pt'
PROJECT = ROOT / 'results'
NAMES = ['Short_circuit', 'damged', 'lack_of_part', 'miss_welding', 'redundant', 'slug', 'spillover']
SPLITS = {'train': 3518, 'valid': 442, 'test': 440}
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
# Copy only training-related options from the original run, if available.
KEYS = '''optimizer lr0 lrf momentum weight_decay warmup_epochs warmup_momentum warmup_bias_lr box cls dfl end2end nbs hsv_h hsv_s hsv_v degrees translate scale shear perspective flipud fliplr bgr mosaic mixup cutmix copy_paste copy_paste_mode auto_augment erasing close_mosaic cos_lr rect multi_scale amp deterministic workers cache single_cls fraction freeze dropout agnostic_nms max_det iou'''.split()

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def check_data(yaml):
    cfg = yaml.safe_load((DATA/'data.yaml').read_text(encoding='utf-8-sig'))
    names = cfg['names']
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if names != NAMES:
        raise RuntimeError('Unexpected class mapping')
    if Path(cfg['path']).resolve() != DATA.resolve() or any(cfg.get(k) != v for k,v in {'train':'train/images','val':'valid/images','test':'test/images'}.items()):
        raise RuntimeError('data.yaml paths do not match dataset_final; check them before training.')
    index_path = ROOT/'results/Dataset_Final/image_index_final.csv'
    index = read_csv(index_path)
    if len(index)!=4400 or len({r['File'] for r in index})!=4400:
        raise RuntimeError('Unexpected final manifest size or duplicate names')
    group_splits = {}
    for r in index:
        group_splits.setdefault(r['Group_ID'],set()).add(r['Split'])
    if any(len(x)!=1 for x in group_splits.values()):
        raise RuntimeError('Group crosses splits')
    for split, expected in SPLITS.items():
        imgs = {p.name for p in (DATA/split/'images').iterdir() if p.suffix.lower() in EXT}
        labels = {p.stem for p in (DATA/split/'labels').glob('*.txt')}
        if len(imgs)!=expected or imgs != {r['File'] for r in index if r['Split']==split} or labels != {Path(x).stem for x in imgs}:
            raise RuntimeError(f'Image/label/index mismatch: {split}')
        print(f'{split}: {len(imgs)} images, {len(labels)} label files')
    # 07e6 wraps 07e3, so the inherited filenames still say v3.
    summary_path = AUDIT/'overlap_summary_v3.csv'
    summary = read_csv(summary_path)
    expected_pairs = {'train_vs_valid':442,'train_vs_test':440,'valid_vs_test':440}
    if len(summary)!=3 or {r['Comparison']:int(r['Query_Images']) for r in summary}!=expected_pairs:
        raise RuntimeError('Unexpected verification summary')
    for r in summary:
        for field in ['Same_Source_Images','Same_Group_Images','Identical_File_Images','Identical_Pixel_Images','Critical_Pairs','High_Pairs']:
            if int(r[field])!=0:
                raise RuntimeError(f'Unresolved verification issue: {r["Comparison"]} {field}')
    if read_csv(AUDIT/'annotation_issues.csv'):
        raise RuntimeError('Annotation issues remain')
    medium = sum(int(r['Medium_Pairs']) for r in summary)
    print(f'Residual medium-risk pairs: {medium} (not confirmed duplicates)')
    return index_path, summary_path, medium

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--review-note', default='', help='Optional record of actual residual-candidate review findings')
    parser.add_argument('--exploratory', action='store_true', help='Train a preliminary model without claiming final residual review is complete')
    args = parser.parse_args()
    import yaml
    import torch
    import ultralytics
    from ultralytics import YOLO
    index, summary, medium = check_data(yaml)
    note = args.review_note.strip()
    if not note:
        args.exploratory = True
        note = (f'Conservative allocation; {medium} residual medium-risk candidate pairs. '
                'Manual residual review not documented; independence is not established.')
        print('Residual review not documented; starting exploratory training automatically.')
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f'Original pretrained weight required: {WEIGHTS}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; check your .venv and PyTorch installation.')
    name = 'PCB_YOLO26s_Final_Exploratory' if args.exploratory else 'PCB_YOLO26s_Final'
    run = PROJECT/name
    if run.exists():
        raise FileExistsError(f'Run already exists: {run}. Back it up before starting another run.')
    kwargs = {}
    if BASELINE.exists():
        old = yaml.safe_load(BASELINE.read_text(encoding='utf-8-sig')) or {}
        kwargs.update({k:old[k] for k in KEYS if k in old})
        print('Loaded baseline training options:', BASELINE)
    else:
        print('WARNING: baseline args.yaml unavailable; unspecified options use installed Ultralytics defaults.')
    kwargs.update(data=str(DATA/'data.yaml'), epochs=100, imgsz=640, batch=8, patience=20,
                  seed=42, device=0, project=str(PROJECT), name=name, exist_ok=False,
                  pretrained=True, resume=False, plots=True, save=True, val=True,
                  task='detect', mode='train')
    kwargs.setdefault('workers',2)
    kwargs.setdefault('deterministic',True)
    # Reject configurations that would silently exclude data or merge classes.
    if kwargs.get('single_cls',False) or kwargs.get('fraction',1)!=1:
        raise RuntimeError('Baseline settings conflict with seven-class full-data training.')
    print('GPU:', torch.cuda.get_device_name(0))
    print('Ultralytics:', ultralytics.__version__, 'PyTorch:',torch.__version__)
    print('Training arguments:',kwargs)
    PROJECT.mkdir(parents=True, exist_ok=True)
    meta = dict(timestamp=datetime.now().isoformat(), exploratory=args.exploratory,
                residual_review_note=note, medium_pairs=medium, arguments=kwargs,
                baseline_args_available=BASELINE.exists(), initial_weight_sha256=sha(WEIGHTS),
                manifest_sha256=sha(index), verification_sha256=sha(summary),
                data_yaml_sha256=sha(DATA/'data.yaml'), torch=torch.__version__,
                ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0))
    metadata_path = PROJECT/f'{name}_training_metadata.json'
    metadata_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    model = YOLO(str(WEIGHTS))
    model.train(**kwargs)
    actual = Path(model.trainer.save_dir)
    best = actual/'weights/best.pt'
    if not best.is_file():
        raise RuntimeError(f'best.pt missing: {actual}')
    meta.update(save_dir=str(actual),best_weight_sha256=sha(best))
    (actual/'training_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('\nTraining complete. Best weight:',best)
    print('Validation results:',actual/'results.csv')
    print('Test set evaluation intentionally deferred to the next experiment stage.')

if __name__ == '__main__':
    main()
