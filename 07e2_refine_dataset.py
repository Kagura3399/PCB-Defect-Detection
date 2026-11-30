from pathlib import Path
import shutil
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parent
V2 = ROOT / 'dataset_v2'
V3 = ROOT / 'dataset_v3'
VERIFY = ROOT / 'results' / 'Dataset_Verification_V2'
OUT = ROOT / 'results' / 'Dataset_Refinement_V3'
SPLITS = ['train', 'valid', 'test']
RATIOS = np.array([.8, .1, .1])
SEED = 42
TRIALS = 300


class UnionFind:
    def __init__(self, groups):
        self.parent = {g: g for g in groups}

    def find(self, g):
        while self.parent[g] != g:
            self.parent[g] = self.parent[self.parent[g]]
            g = self.parent[g]
        return g

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def allocate(counts, rng):
    # Column 0: images; columns 1-7: annotations; remaining: group presence.
    n = len(counts)
    totals = counts.sum(axis=0)
    target = RATIOS[:, None] * totals
    scale = np.maximum(target, 1)
    weights = np.r_[4., np.ones(7), np.full(7, 1.5)]
    rarity = (counts[:, 8:] / np.maximum(totals[8:], 1)).sum(axis=1)
    priority = counts[:, 0] / totals[0] + rarity
    best = None
    best_score = np.inf
    for trial in range(TRIALS):
        order = np.argsort(-(priority * rng.uniform(.55, 1.45, n)))
        sums = np.zeros_like(target)
        assignment = np.full(n, -1, dtype=int)
        def objective(s):
            return float((((s - target) / scale) ** 2 * weights).sum())
        for j in order:
            # Choose the split with the smallest incremental imbalance.
            delta = (((sums + counts[j] - target) / scale)**2 -
                     ((sums - target) / scale)**2) * weights
            k = int(np.argmin(delta.sum(axis=1)))
            sums[k] += counts[j]
            assignment[j] = k
        # A few local improvement passes, never sacrificing class coverage.
        for _ in range(2):
            for j in rng.permutation(n):
                a = assignment[j]
                if np.any(sums[a, 8:] - counts[j, 8:] <= 0):
                    continue
                score = objective(sums)
                for b in rng.permutation(3):
                    if a == b:
                        continue
                    sums[a] -= counts[j]
                    sums[b] += counts[j]
                    new = objective(sums)
                    if new + 1e-10 < score:
                        assignment[j] = b
                        break
                    sums[b] -= counts[j]
                    sums[a] += counts[j]
        if np.all(sums[:, 8:] > 0):
            score = objective(sums)
            if score < best_score:
                best_score, best = score, assignment.copy()
        if (trial + 1) % 50 == 0:
            print(f'劃分搜尋：{trial+1}/{TRIALS}', flush=True)
    if best is None:
        raise RuntimeError('找不到七類皆完整的分組劃分，請勿開始訓練。')
    return best


def main():
    if V3.exists() or OUT.exists():
        raise FileExistsError('dataset_v3 或輸出資料夾已存在，請先備份並改名；程式不會覆蓋。')
    index = pd.read_csv(VERIFY / 'image_risk_summary.csv', dtype=str)
    reviews = pd.read_csv(VERIFY / 'manual_review_list.csv', dtype=str)
    cfg = yaml.safe_load((V2 / 'data.yaml').read_text(encoding='utf-8-sig'))
    names = cfg['names']
    if isinstance(names, dict):
        names = [names[i] if i in names else names[str(i)] for i in range(len(names))]
    expected = ['Short_circuit', 'damged', 'lack_of_part', 'miss_welding', 'redundant', 'slug', 'spillover']
    if list(names) != expected:
        raise ValueError(f'類別順序不符：{names}')
    keys = list(zip(index.Split, index.File))
    if len(index) != 4400 or len(set(keys)) != len(keys) or index.File.duplicated().any() or index.Group_ID.isna().any():
        raise ValueError('影像索引不完整或檔名重複。')
    disk = {(s, p.name) for s in SPLITS for p in (V2/s/'images').iterdir()
            if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}}
    if disk != set(keys):
        raise ValueError('V2 實際影像與 CSV 索引不一致。')
    lookup = dict(zip(keys, index.Group_ID))
    uf = UnionFind(sorted(index.Group_ID.unique()))
    # Preserve every V2 group; merge every pending Medium/High/Critical pair.
    # The supplied review list contains only Pending Medium rows.
    accepted = reviews[reviews.Risk.isin(['Medium', 'High', 'Critical'])].copy()
    edges = set()
    for r in accepted.itertuples(index=False):
        a = lookup[(r.Reference_Split, r.Reference_File)]
        b = lookup[(r.Query_Split, r.Query_File)]
        if a != r.Reference_Group or b != r.Query_Group:
            raise ValueError('配對群組與索引不一致。')
        edges.add(tuple(sorted((a,b))))
        uf.union(a,b)
    index['V3_Group'] = index.Group_ID.map(uf.find)
    groups = sorted(index.V3_Group.unique())
    gid = {g:i for i,g in enumerate(groups)}
    counts = np.zeros((len(groups),15), dtype=int)
    per_image = []
    for r in index.itertuples(index=False):
        label = V2/r.Split/'labels'/Path(r.File).with_suffix('.txt').name
        if not label.is_file():
            raise FileNotFoundError(label)
        c = np.zeros(7, dtype=int)
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            vals = list(map(float,line.split()))
            if len(vals) != 5 or not np.isfinite(vals).all():
                raise ValueError(f'非合法 YOLO 方框：{label}')
            cls = int(vals[0])
            if cls != vals[0] or not 0 <= cls < 7 or not all(0 <= v <= 1 for v in vals[1:]) or min(vals[3:]) <= 0:
                raise ValueError(f'標註異常：{label}')
            c[cls] += 1
        j = gid[r.V3_Group]
        counts[j,0] += 1
        counts[j,1:8] += c
        per_image.append(c)
    counts[:,8:] = counts[:,1:8] > 0
    if counts[:,1:8].sum() != 15576:
        raise ValueError('標註總數與 V2 統計不一致。')
    print('V2 群組數：',index.Group_ID.nunique())
    print('合併配對數：',len(accepted),'；群組關係數：',len(edges))
    print('V3 群組數：',len(groups),'；最大群組：',counts[:,0].max())
    print('各類別候選群組數：',dict(zip(names,counts[:,8:].sum(axis=0))))
    if np.any(counts[:,8:].sum(axis=0)<3):
        raise RuntimeError('有類別不足三個候選群組，無法完整分配。')
    assignment = allocate(counts, np.random.default_rng(SEED))
    group_split = {g:SPLITS[k] for g,k in zip(groups,assignment)}
    index['V3_Split'] = index.V3_Group.map(group_split)
    if index.groupby('Group_ID').V3_Split.nunique().max()!=1:
        raise RuntimeError('V2 群組遭拆分。')
    remaining = sum(group_split[uf.find(a)] != group_split[uf.find(b)] for a,b in edges)
    if remaining:
        raise RuntimeError('仍有已選定合併的群組跨集合。')
    stats = []
    class_rows = []
    C = np.array(per_image)
    for s in SPLITS:
        old = index.Split.eq(s).to_numpy()
        new = index.V3_Split.eq(s).to_numpy()
        stats.append({'Split':s,'V2_Images':int(old.sum()),'V3_Images':int(new.sum()),'V3_Ratio':float(new.mean()),'V3_Groups':index.loc[new,'V3_Group'].nunique()})
        for i,name in enumerate(names):
            class_rows.append({'Split':s,'Class':name,'V2_Instances':int(C[old,i].sum()),'V3_Instances':int(C[new,i].sum()),'V3_Class_Groups':int(counts[assignment==SPLITS.index(s),8+i].sum())})
    stats = pd.DataFrame(stats)
    classes = pd.DataFrame(class_rows)
    print(stats.to_string(index=False))
    print(classes.to_string(index=False))
    # Create a separate dataset only after validation of the assignment.
    for s in SPLITS:
        for folder in ['images','labels']:
            (V3/s/folder).mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(index.itertuples(index=False),1):
        shutil.copy2(V2/r.Split/'images'/r.File,V3/r.V3_Split/'images'/r.File)
        label = Path(r.File).with_suffix('.txt').name
        shutil.copy2(V2/r.Split/'labels'/label,V3/r.V3_Split/'labels'/label)
        if i%500==0 or i==len(index):
            print(f'複製影像及標註：{i}/{len(index)}',flush=True)
    new_cfg = {'path':V3.as_posix(),'train':'train/images','val':'valid/images','test':'test/images','nc':7,'names':names}
    (V3/'data.yaml').write_text(yaml.safe_dump(new_cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
    OUT.mkdir(parents=True)
    index.to_csv(OUT/'v3_image_manifest.csv',index=False,encoding='utf-8-sig')
    stats.to_csv(OUT/'split_distribution_v3.csv',index=False,encoding='utf-8-sig')
    classes.to_csv(OUT/'class_distribution_v3.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(sorted(edges),columns=['Group_A','Group_B']).to_csv(OUT/'merged_group_pairs.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([{'V2_Groups':index.Group_ID.nunique(),'V3_Groups':len(groups),'Max_V3_Group':int(counts[:,0].max()),'Selected_Review_Pairs':len(accepted),'Selected_Cross_Split_Group_Pairs':remaining,'Images':len(index),'Instances':int(C.sum())}]).to_csv(OUT/'refinement_summary.csv',index=False,encoding='utf-8-sig')
    # Keep fields compatible with the V2 verifier's image index schema.
    manifest = index[['V3_Split','File','Original_File','V3_Group']].copy()
    manifest.columns = ['Split','File','Original_File','Group_ID']
    manifest.to_csv(OUT/'image_index_v3.csv',index=False,encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(9,5))
    x=np.arange(3)
    for offset,col,label in [(-.18,'V2_Images','V2'),(.18,'V3_Images','V3')]:
        bars=ax.bar(x+offset,stats[col],.36,label=label)
        ax.bar_label(bars,padding=3)
    ax.set(xticks=x,xticklabels=SPLITS,ylabel='Number of images',title='V2 vs V3 Dataset Split')
    ax.legend(); ax.set_ylim(0,max(stats.V2_Images.max(),stats.V3_Images.max())*1.15)
    fig.tight_layout(); fig.savefig(OUT/'Fig01_Split_Comparison.png',dpi=200); plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(16,5),sharey=True)
    for ax,s in zip(axes,SPLITS):
        d=classes[classes.Split==s]; x=np.arange(7)
        ax.bar(x-.18,d.V2_Instances,.36,label='V2'); ax.bar(x+.18,d.V3_Instances,.36,label='V3')
        ax.set_xticks(x,names,rotation=45,ha='right'); ax.set_title(s.upper()); ax.set_yscale('log'); ax.legend()
    axes[0].set_ylabel('Annotations (log scale)'); fig.tight_layout(); fig.savefig(OUT/'Fig02_Class_Comparison.png',dpi=200); plt.close(fig)
    print('V3 建置完成：',V3)
    print('結果位置：',OUT)
    print('已選定合併關係跨集合數：',remaining)
    print('注意：尚未重新掃描 V3 的影像相似度，請先獨立驗證再訓練。')


if __name__ == '__main__':
    main()
