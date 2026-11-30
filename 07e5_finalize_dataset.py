"""Finalize group-aware PCB splits. Run after 07e4; no model is used."""
from pathlib import Path
import argparse
import hashlib
import runpy
import shutil
from collections import defaultdict
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset_v3'
FINAL = ROOT / 'dataset_final'
OUT = ROOT / 'results/Dataset_Final'
REVIEW = ROOT / 'results/Dataset_Manual_Review_V3'
VERIFY = ROOT / 'results/Dataset_Verification_V3'
INDEX = ROOT / 'results/Dataset_Refinement_V3/image_index_v3.csv'
SPLITS = ['train', 'valid', 'test']
NAMES = ['Short_circuit', 'damged', 'lack_of_part', 'miss_welding',
         'redundant', 'slug', 'spillover']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-pending', action='store_true',
                        help='Co-locate unreviewed groups conservatively; not confirmed same source')
    args = parser.parse_args()
    if FINAL.exists() or OUT.exists():
        raise FileExistsError('dataset_final or Dataset_Final already exists; archive both first.')
    idx = pd.read_csv(INDEX, dtype=str, keep_default_na=False)
    src = VERIFY / 'manual_review_list.csv'
    fingerprint = hashlib.sha256(src.read_bytes()).hexdigest()
    if (REVIEW/'source_sha256.txt').read_text().strip() != fingerprint:
        raise RuntimeError('Review source changed; rerun 07e4 with the correct review records.')
    pairs = pd.read_csv(src, dtype=str, keep_default_na=False)
    rev = pd.read_csv(REVIEW/'group_review_results.csv', dtype=str, keep_default_na=False)
    if len(idx)!=4400 or idx.File.duplicated().any() or idx.File.map(lambda f: Path(f).stem).duplicated().any() or not set(idx.Split)<=set(SPLITS) or (idx.Group_ID=='').any():
        raise ValueError('Invalid V3 index')
    if idx.groupby('Group_ID').Split.nunique().max()!=1:
        raise ValueError('V3 group crosses split')
    lookup = {(r.Split,r.File):r.Group_ID for r in idx.itertuples()}
    keys = defaultdict(set)
    for r in pairs.itertuples():
        a = lookup[(r.Reference_Split,r.Reference_File)]
        b = lookup[(r.Query_Split,r.Query_File)]
        if a!=r.Reference_Group or b!=r.Query_Group:
            raise ValueError('Review pair/index mismatch')
        keys['|'.join(sorted((a,b)))].add(r.Review_ID)
    if rev.Group_Key.duplicated().any() or set(rev.Group_Key)!=set(keys):
        raise ValueError('Review groups do not match verification source')
    decisions = {'Same_Source','Different_Source','Uncertain','Pending'}
    if not set(rev.Decision)<=decisions:
        raise ValueError('Unknown decision')
    for r in rev.itertuples():
        if r.Group_Key!='|'.join(sorted((r.Group_A,r.Group_B))):
            raise ValueError('Group key mismatch')
        if r.Decision!='Pending' and r.Evidence_ID not in keys[r.Group_Key]:
            raise ValueError('Reviewed group has invalid evidence ID')
    print('Manual decisions:\n',rev.Decision.value_counts().to_string())
    if (rev.Decision=='Pending').any() and not args.allow_pending:
        raise RuntimeError('Pending groups remain. Finish 07e4 or explicitly use --allow-pending.')
    cfg=yaml.safe_load((DATA/'data.yaml').read_text(encoding='utf-8-sig'))
    names=cfg['names']
    if isinstance(names,dict): names=[names[k] for k in sorted(names,key=int)]
    if names!=NAMES: raise ValueError('Class order mismatch')
    # Reuse the fixed-seed, class-aware allocation from 07e2.
    helper=runpy.run_path(str(ROOT/'07e2_refine_dataset.py'))
    UF=helper['UnionFind']; allocate=helper['allocate']
    groups=sorted(idx.Group_ID.unique())
    confirmed=UF(groups); block=UF(groups)
    for r in rev.itertuples():
        if r.Decision=='Same_Source':
            confirmed.union(r.Group_A,r.Group_B)
        if r.Decision!='Different_Source':
            block.union(r.Group_A,r.Group_B)
    # Contradictory confirmed identity decisions must be resolved manually.
    conflicts=[r.Group_Key for r in rev.itertuples() if r.Decision=='Different_Source' and confirmed.find(r.Group_A)==confirmed.find(r.Group_B)]
    if conflicts: raise RuntimeError('Contradictory Same/Different decisions: '+', '.join(conflicts))
    idx['Final_Group']=idx.Group_ID.map(block.find)
    idx['Confirmed_Group']=idx.Group_ID.map(confirmed.find)
    ids=sorted(idx.Final_Group.unique()); pos={g:i for i,g in enumerate(ids)}
    counts=np.zeros((len(ids),15),dtype=int); per=[]
    exts={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
    for s in SPLITS:
        expected=set(idx.loc[idx.Split==s,'File'])
        actual={p.name for p in (DATA/s/'images').iterdir() if p.suffix.lower() in exts}
        labels={p.name for p in (DATA/s/'labels').glob('*.txt')}
        if actual!=expected or labels!={Path(f).stem+'.txt' for f in expected}:
            raise ValueError('Disk/index mismatch: '+s)
    # Treat exact byte duplicates and source prefixes as hard constraints.
    seen_hash={}; seen_source={}
    for r in idx.itertuples():
        p=DATA/r.Split/'images'/r.File
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        source=r.Original_File.lower().split('.rf.')[0]
        for table,key in [(seen_hash,h),(seen_source,source)]:
            if key in table and table[key]!=r.Final_Group:
                raise RuntimeError('Exact file/source prefix spans allocation blocks: '+r.File)
            table[key]=r.Final_Group
        label=DATA/r.Split/'labels'/(p.stem+'.txt')
        c=np.zeros(7,dtype=int); seen=set()
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip(): continue
            v=np.array(line.split(),dtype=float)
            if len(v)!=5 or not np.isfinite(v).all() or v[0]!=int(v[0]) or not 0<=v[0]<7 or np.any(v[1:]<0) or np.any(v[1:]>1) or min(v[3:])<=0 or np.any(v[1:3]-v[3:]/2 < -1e-5) or np.any(v[1:3]+v[3:]/2 > 1+1e-5) or tuple(v) in seen:
                raise ValueError('Invalid/duplicate label: '+str(label))
            seen.add(tuple(v)); c[int(v[0])]+=1
        per.append(c); j=pos[r.Final_Group]; counts[j,0]+=1; counts[j,1:8]+=c
    counts[:,8:]=counts[:,1:8]>0
    if counts[:,1:8].sum()!=15576: raise ValueError('Unexpected annotation total')
    if np.any(counts[:,8:].sum(axis=0)<3):
        raise RuntimeError('Fewer than three allocation blocks for a class; cannot safely split.')
    print('V3 groups:',len(groups),'Final allocation blocks:',len(ids),'Largest:',counts[:,0].max())
    assignment=allocate(counts,np.random.default_rng(42))
    mapping={g:SPLITS[k] for g,k in zip(ids,assignment)}
    idx['Final_Split']=idx.Final_Group.map(mapping)
    if idx.groupby('Group_ID').Final_Split.nunique().max()!=1: raise RuntimeError('Split group violation')
    audit=rev.copy()
    audit['Final_Split_A']=audit.Group_A.map(lambda g:mapping[block.find(g)])
    audit['Final_Split_B']=audit.Group_B.map(lambda g:mapping[block.find(g)])
    audit['Cross_Split']=audit.Final_Split_A!=audit.Final_Split_B
    if audit.loc[audit.Decision!='Different_Source','Cross_Split'].any(): raise RuntimeError('Constraint violation')
    C=np.array(per); stats=[]; classes=[]
    for s in SPLITS:
        mask=idx.Final_Split.eq(s).to_numpy(); old=idx.Split.eq(s).to_numpy()
        stats.append(dict(Split=s,V3_Images=int(old.sum()),Final_Images=int(mask.sum()),Ratio=float(mask.mean()),Allocation_Blocks=idx.loc[mask,'Final_Group'].nunique()))
        for i,n in enumerate(NAMES):
            classes.append(dict(Split=s,Class=n,V3_Instances=int(C[old,i].sum()),Final_Instances=int(C[mask,i].sum()),Class_Blocks=int(counts[assignment==SPLITS.index(s),8+i].sum())))
    stats=pd.DataFrame(stats); classes=pd.DataFrame(classes)
    if (classes.Final_Instances==0).any(): raise RuntimeError('Missing classes')
    print(stats.to_string(index=False)); print(classes.to_string(index=False))
    # No overwrite; copy original V3 pixels and labels unchanged.
    for s in SPLITS:
        for f in ['images','labels']: (FINAL/s/f).mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(idx.itertuples(),1):
        for folder,file in [('images',r.File),('labels',Path(r.File).stem+'.txt')]:
            shutil.copy2(DATA/r.Split/folder/file,FINAL/r.Final_Split/folder/file)
        if i%500==0 or i==len(idx): print(f'Copy: {i}/{len(idx)}',flush=True)
    newcfg=dict(path=FINAL.as_posix(),train='train/images',val='valid/images',test='test/images',nc=7,names=NAMES)
    (FINAL/'data.yaml').write_text(yaml.safe_dump(newcfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
    OUT.mkdir(parents=True)
    manifest=idx[['Final_Split','File','Original_File','Final_Group']].copy()
    manifest.columns=['Split','File','Original_File','Group_ID']
    for df,name in [(manifest,'image_index_final.csv'),(idx,'final_image_manifest.csv'),(audit,'review_constraint_audit.csv'),(stats,'split_distribution_final.csv'),(classes,'class_distribution_final.csv')]:
        df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
    pd.DataFrame([dict(Images=len(idx),Instances=int(C.sum()),V3_Groups=len(groups),Final_Blocks=len(ids),Pending=int(rev.Decision.eq('Pending').sum()),Uncertain=int(rev.Decision.eq('Uncertain').sum()),NonDifferent_Cross_Split=int(audit.loc[audit.Decision!='Different_Source','Cross_Split'].sum()),Verification='Not_Run')]).to_csv(OUT/'finalization_summary.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(3)
    for offset,col,name in [(-.18,'V3_Images','V3'),(.18,'Final_Images','Final')]:
        bars=ax.bar(x+offset,stats[col],.36,label=name); ax.bar_label(bars,padding=3)
    ax.set(xticks=x,xticklabels=SPLITS,ylabel='Images',title='V3 vs Final Dataset Split'); ax.legend(); ax.set_ylim(0,max(stats.V3_Images.max(),stats.Final_Images.max())*1.15); fig.tight_layout(); fig.savefig(OUT/'Fig01_Split_Comparison.png',dpi=200); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5),sharey=True)
    for ax,s in zip(axes,SPLITS):
        d=classes[classes.Split==s]; x=np.arange(7); ax.bar(x-.18,d.V3_Instances,.36,label='V3'); ax.bar(x+.18,d.Final_Instances,.36,label='Final'); ax.set_xticks(x,NAMES,rotation=45,ha='right'); ax.set_title(s.upper()); ax.set_yscale('log'); ax.legend()
    axes[0].set_ylabel('Annotations (log scale)'); fig.tight_layout(); fig.savefig(OUT/'Fig02_Class_Comparison.png',dpi=200); plt.close(fig)
    print('Final dataset:',FINAL,'\nAudit:',OUT)
    print('Do not train until the independent final similarity scan has been reviewed.')

if __name__=='__main__': main()
