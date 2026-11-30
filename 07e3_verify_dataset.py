from pathlib import Path
from collections import Counter
import hashlib
import itertools
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity
import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset_v3'
INDEX = ROOT / 'results/Dataset_Refinement_V3/image_index_v3.csv'
OUT = ROOT / 'results/Dataset_Verification_V3'
SPLITS = ['train', 'valid', 'test']
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
DIRECTIONS = ['Original','Rotate90','Rotate180','Rotate270','Flip','Rotate90_Flip','Rotate180_Flip','Rotate270_Flip']
RANK = {'No_Candidate':0,'Low':1,'Medium':2,'High':3,'Critical':4}
# Screening thresholds (heuristic, not proof of common origin).
HASH_LIMIT = 12
FLAG_LIMIT = 8
POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def read_image(p):
    a = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError(f'Unreadable image: {p}')
    return a


def transform(a, d):
    if d >= 4:
        a = cv2.flip(a, 1)
    return np.ascontiguousarray(np.rot90(a, d % 4))


def phash(a):
    g = cv2.resize(a, (32,32), interpolation=cv2.INTER_AREA).astype(np.float32)
    v = cv2.dct(g)[:8,:8].ravel()
    bits = v > np.median(v[1:])
    return np.packbits(bits)


def source(name):
    return Path(str(name)).name.lower().split('.rf.')[0]


def features(a):
    return cv2.ORB_create(nfeatures=1200).detectAndCompute(a, None)


def orb_compare(a,b):
    ka, da = features(a); kb, db = features(b)
    if da is None or db is None or len(db)<2:
        return 0,0,0.0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m[0] for m in matches if len(m)==2 and m[0].distance < .75*m[1].distance]
    if len(good)<4:
        return len(good),0,0.0
    p = np.float32([ka[m.queryIdx].pt for m in good]); q = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(p,q,cv2.RANSAC,3.0)
    n = int(mask.sum()) if mask is not None else 0
    return len(good),n,n/len(good)


def risk(same, group, exact, pixels, d, s, n, ratio):
    if same or group or exact or pixels:
        return 'Critical'
    if s >= .90 and d <= 8 or s >= .85 and n >= 100 and ratio >= .8:
        return 'High'
    if d <= 4 or s >= .75 or (n >= 40 and ratio >= .7):
        return 'Medium'
    return 'Low'


def write_csv(rows, name, columns=None):
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
    return df


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'Manual_Review').mkdir(exist_ok=True)
    idx = pd.read_csv(INDEX,dtype=str)
    required = {'Split','File','Original_File','Group_ID'}
    if not required.issubset(idx.columns) or idx[list(required)].isna().any().any():
        raise ValueError('Invalid V3 image index')
    if len(idx)!=4400 or idx.File.duplicated().any() or not set(idx.Split).issubset(SPLITS):
        raise ValueError('V3 index must contain 4400 unique files and valid splits')
    cfg = yaml.safe_load((DATA/'data.yaml').read_text(encoding='utf-8-sig'))
    names = cfg['names']; names = [names[k] for k in sorted(names,key=int)] if isinstance(names,dict) else names
    issues=[]; rows=[]; hashes=[]; counts=Counter()
    for split in SPLITS:
        sub=idx[idx.Split==split]
        actual={p.name for p in (DATA/split/'images').iterdir() if p.suffix.lower() in EXT}
        expected=set(sub.File)
        for p in sorted(actual^expected): issues.append([split,p,'Image/index mismatch'])
        label_dir=DATA/split/'labels'
        expected_labels={Path(f).stem+'.txt' for f in expected}
        for p in sorted({x.name for x in label_dir.glob('*.txt')}^expected_labels): issues.append([split,p,'Label/index mismatch'])
        print(f'Indexing {split}: {len(sub)} images',flush=True)
        for j,r in enumerate(sub.itertuples(index=False),1):
            p=DATA/split/'images'/r.File
            a=read_image(p); g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
            h=np.array([phash(transform(g,d)) for d in range(8)])
            hashes.append(h)
            pixel=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
            label=label_dir/(p.stem+'.txt')
            if label.exists():
                seen=set()
                for line in label.read_text(encoding='utf-8-sig').splitlines():
                    if not line.strip(): continue
                    try:
                        v=np.array(line.split(),dtype=float)
                        if len(v)!=5 or not np.isfinite(v).all() or v[0]!=int(v[0]) or not 0<=v[0]<len(names) or not ((v[1:]>=0)&(v[1:]<=1)).all() or min(v[3:])<=0: raise ValueError()
                        key=tuple(v)
                        if key in seen: issues.append([split,r.File,'Duplicate label'])
                        seen.add(key); counts[split,int(v[0])]+=1
                        if v[1]-v[3]/2 < -1e-5 or v[1]+v[3]/2 > 1+1e-5 or v[2]-v[4]/2 < -1e-5 or v[2]+v[4]/2 > 1+1e-5: issues.append([split,r.File,'Box extends outside image'])
                    except (ValueError,OverflowError): issues.append([split,r.File,'Invalid YOLO label: '+line])
            rows.append(dict(Split=split,File=r.File,Original_File=r.Original_File,Group_ID=r.Group_ID,Path=p,Source=source(r.Original_File),SHA=hashlib.sha256(p.read_bytes()).hexdigest(),Pixel=pixel,Risk='No_Candidate'))
            if j%250==0 or j==len(sub): print(f'{j}/{len(sub)}',flush=True)
    H=np.array(hashes); nrows=len(rows)
    write_csv(issues,'annotation_issues.csv',['Split','File','Issue'])
    write_csv([dict(Split=s,Class=c,Instances=counts[s,i]) for s in SPLITS for i,c in enumerate(names)],'class_distribution_v3.csv')
    summaries=[]; pairs=[]
    for s1,s2 in itertools.combinations(SPLITS,2):
        refs=np.array([i for i,r in enumerate(rows) if r['Split']==s1]); qs=[i for i,r in enumerate(rows) if r['Split']==s2]
        rh=H[refs,0]; stats=Counter(); rr=rows
        print(f'Comparing {s1} vs {s2}',flush=True)
        for k,qi in enumerate(qs,1):
            q=rr[qi]
            dist=POPCOUNT[np.bitwise_xor(rh[:,None,:],H[qi][None,:,:])].sum(axis=2)
            best=dist.min(axis=1); dirs=dist.argmin(axis=1)
            same=np.array([rr[i]['Source']==q['Source'] for i in refs]); group=np.array([rr[i]['Group_ID']==q['Group_ID'] for i in refs]); exact=np.array([rr[i]['SHA']==q['SHA'] for i in refs]); pix=np.array([rr[i]['Pixel']==q['Pixel'] for i in refs]); certain=same|group|exact|pix
            stats['Same_Source_Images']+=int(same.any()); stats['Identical_File_Images']+=int(exact.any()); stats['Identical_Pixel_Images']+=int(pix.any()); stats['Same_Group_Images']+=int(group.any())
            for t in (4,8,12): stats[f'pHash_LE{t}_Images']+=int((best<=t).any())
            flagged=bool((certain|(best<=FLAG_LIMIT)).any()); stats['Flagged_Images']+=int(flagged)
            candidates=np.flatnonzero(certain|(best<=HASH_LIMIT)); qrisks=set()
            if len(candidates):
                qg=cv2.cvtColor(read_image(q['Path']),cv2.COLOR_BGR2GRAY)
                for j in candidates:
                    ri=int(refs[j]); r=rr[ri]; d=int(dirs[j]); hd=int(best[j]);
                    a=cv2.resize(cv2.cvtColor(read_image(r['Path']),cv2.COLOR_BGR2GRAY),(512,512)); b=cv2.resize(transform(qg,d),(512,512))
                    ss=float(structural_similarity(a,b,data_range=255)); good,ins,ratio=orb_compare(a,b)
                    level=risk(same[j],group[j],exact[j],pix[j],hd,ss,ins,ratio); qrisks.add(level); stats[level+'_Pairs']+=1
                    for item in (r,q):
                        if RANK[level]>RANK[item['Risk']]: item['Risk']=level
                    pairs.append(dict(Reference_Split=s1,Reference_File=r['File'],Reference_Original=r['Original_File'],Reference_Group=r['Group_ID'],Reference_Path=str(r['Path']),Query_Split=s2,Query_File=q['File'],Query_Original=q['Original_File'],Query_Group=q['Group_ID'],Query_Path=str(q['Path']),Same_Source=bool(same[j]),Same_Group=bool(group[j]),Identical_File=bool(exact[j]),Identical_Pixels=bool(pix[j]),pHash_Distance=hd,SSIM=ss,Best_Direction=d,ORB_Good_Matches=good,ORB_Inliers=ins,ORB_Inlier_Ratio=ratio,Risk=level))
            for level in qrisks: stats[level+'_Images']+=1
            if k%50==0 or k==len(qs): print(f'{k}/{len(qs)}',flush=True)
        item=dict(Comparison=f'{s1}_vs_{s2}',Query_Images=len(qs)); item.update({x:stats[x] for x in ['Same_Source_Images','Same_Group_Images','Identical_File_Images','Identical_Pixel_Images','pHash_LE4_Images','pHash_LE8_Images','pHash_LE12_Images','Flagged_Images']}); item['Flagged_Ratio']=stats['Flagged_Images']/len(qs)
        for level in ('Critical','High','Medium','Low'):
            for suffix in ('_Pairs','_Images'): item[level+suffix]=stats[level+suffix]
        summaries.append(item)
    columns='Reference_Split Reference_File Reference_Original Reference_Group Reference_Path Query_Split Query_File Query_Original Query_Group Query_Path Same_Source Same_Group Identical_File Identical_Pixels pHash_Distance SSIM Best_Direction ORB_Good_Matches ORB_Inliers ORB_Inlier_Ratio Risk'.split()
    df=write_csv(pairs,'similarity_pairs_v3.csv',columns); summary=write_csv(summaries,'overlap_summary_v3.csv')
    review=df[df.Risk.isin(['Critical','High','Medium'])].copy(); review['Risk_Score']=review.Risk.map(RANK); review=review.sort_values(['Risk_Score','SSIM','ORB_Inliers'],ascending=False); review.insert(0,'Review_ID',[f'R{i:05d}' for i in range(1,len(review)+1)]); review['Manual_Decision']='Pending'; review['Notes']=''; review.to_csv(OUT/'manual_review_list.csv',index=False,encoding='utf-8-sig')
    write_csv([{k:r[k] for k in ('Split','File','Original_File','Group_ID','Risk')} for r in rows],'image_risk_summary.csv')
    # Save representative cases, not every pair. CSV retains every candidate.
    for _,part in review.groupby(['Reference_Split','Query_Split','Risk']):
        for r in part.head(10).itertuples():
            a=read_image(Path(r.Reference_Path)); b=read_image(Path(r.Query_Path)); fig,axs=plt.subplots(1,3,figsize=(12,5))
            for ax,img,title in zip(axs,[a,b,transform(b,int(r.Best_Direction))],[r.Reference_Split.upper(),r.Query_Split.upper(),DIRECTIONS[int(r.Best_Direction)]]): ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis('off')
            fig.suptitle(f'{r.Review_ID} | {r.Risk} | pHash={r.pHash_Distance} | SSIM={r.SSIM:.3f} | ORB={r.ORB_Inliers} ({r.ORB_Inlier_Ratio:.1%})'); fig.tight_layout(); fig.savefig(OUT/'Manual_Review'/f'{r.Review_ID}_{r.Risk}.png',dpi=150); plt.close(fig)
    prior=ROOT/'results/Dataset_Verification_V2/V1_V2_overlap_comparison.csv'
    if prior.exists():
        old=pd.read_csv(prior); comp=old.merge(summary,on='Comparison',how='inner',suffixes=('','_V3')); comp.to_csv(OUT/'V1_V2_V3_overlap_comparison.csv',index=False,encoding='utf-8-sig')
        fig,axs=plt.subplots(1,2,figsize=(13,5)); x=np.arange(len(comp))
        for ax,key in zip(axs,['Same_Source','Flagged']):
            for j,ver in enumerate(['V1','V2','V3']):
                if key=='Same_Source': vals=100*comp[f'Same_Source_Images_{ver}' if ver!='V3' else 'Same_Source_Images']/comp[f'Query_Images_{ver}' if ver!='V3' else 'Query_Images']
                else: vals=100*comp[f'Flagged_Ratio_{ver}' if ver!='V3' else 'Flagged_Ratio']
                bars=ax.bar(x+(j-1)*.25,vals,.25,label=ver); ax.bar_label(bars,fmt='%.1f',fontsize=8)
            ax.set_xticks(x,comp.Comparison,rotation=15); ax.set_ylabel('Query images (%)'); ax.set_title(key); ax.set_ylim(0,110); ax.legend()
        fig.tight_layout(); fig.savefig(OUT/'Fig01_V1_V2_V3_Overlap_Comparison.png',dpi=200); plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,5))
    for ax,s in zip(axs,SPLITS):
        c=Counter(r['Risk'] for r in rows if r['Split']==s); levels=list(reversed(RANK)); vals=[c[t] for t in levels]; wedges,_=ax.pie(vals,colors=['#8b0000','#d62728','#ff7f0e','#9ca3af','#2ca02c'],wedgeprops={'width':.28,'edgecolor':'white'}); ax.text(0,0,str(sum(vals)),ha='center',va='center',fontsize=20); ax.set_title(s.upper()); ax.legend(wedges,[f'{t}: {v}' for t,v in zip(levels,vals)],loc='lower center',bbox_to_anchor=(.5,-.25),fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/'Fig02_V3_Risk_Distribution.png',dpi=200,bbox_inches='tight'); plt.close(fig)
    print(summary.to_string(index=False)); print('Annotation issues:',len(issues)); print('Missing classes:',[(s,c) for s in SPLITS for i,c in enumerate(names) if not counts[s,i]]); print('Manual review pairs:',len(review)); print('Output:',OUT); print('Screening only: absence of candidates does not prove independence.')

if __name__=='__main__':
    main()
