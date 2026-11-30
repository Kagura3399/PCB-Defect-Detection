from pathlib import Path
from datetime import datetime
import hashlib
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset_v3'
SOURCE = ROOT / 'results/Dataset_Verification_V3/manual_review_list.csv'
OUT = ROOT / 'results/Dataset_Manual_Review_V3'
DIRECTIONS = ['Original','Rotate90','Rotate180','Rotate270','Flip','Rotate90_Flip','Rotate180_Flip','Rotate270_Flip']
DECISIONS = ['Pending','Same_Source','Different_Source','Uncertain']


def read_image(split, name):
    if split not in ('train','valid','test'):
        raise ValueError(f'Invalid split: {split}')
    p = DATA / split / 'images' / Path(name).name
    a = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError(f'Cannot read {p}')
    return a


def transform(a, d):
    if d >= 4:
        a = cv2.flip(a, 1)
    return np.ascontiguousarray(np.rot90(a, d % 4))


def save_csv(df, name):
    p = OUT / name
    tmp = p.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(p)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = OUT / 'source_sha256.txt'
    if stamp.exists() and stamp.read_text().strip() != fingerprint:
        raise RuntimeError('Review source changed. Archive the output folder before starting a new review.')
    d = pd.read_csv(SOURCE, keep_default_na=False)
    required = ['Review_ID','Reference_Group','Query_Group','Reference_Split','Query_Split','Reference_File','Query_File','Reference_Original','Query_Original','SSIM','pHash_Distance','ORB_Inliers','ORB_Inlier_Ratio','Best_Direction','Risk_Score']
    if not set(required).issubset(d.columns):
        raise ValueError('Missing columns: '+str(set(required)-set(d.columns)))
    if d.Review_ID.duplicated().any():
        raise ValueError('Duplicate Review_ID')
    d['Group_A'] = d.apply(lambda r: min(r.Reference_Group,r.Query_Group),axis=1)
    d['Group_B'] = d.apply(lambda r: max(r.Reference_Group,r.Query_Group),axis=1)
    d['Group_Key'] = d.Group_A + '|' + d.Group_B
    d = d.sort_values(['Risk_Score','SSIM','ORB_Inliers','Review_ID'], ascending=[False,False,False,True])
    groups = []
    for key, g in d.groupby('Group_Key',sort=False):
        r = g.iloc[0]
        groups.append(dict(Group_Key=key,Group_A=r.Group_A,Group_B=r.Group_B,Pair_Count=len(g),Representative_ID=r.Review_ID,Max_SSIM=g.SSIM.max(),Max_ORB_Inliers=g.ORB_Inliers.max(),Decision='Pending',Evidence_ID='',Notes='',Reviewed_At=''))
    s = pd.DataFrame(groups)
    p = OUT / 'group_review_results.csv'
    if p.exists():
        old = pd.read_csv(p,keep_default_na=False)
        if set(old.Group_Key)!=set(s.Group_Key) or old.Group_Key.duplicated().any():
            raise RuntimeError('Saved group list does not match source.')
        for col in ['Decision','Evidence_ID','Notes','Reviewed_At']:
            s[col] = s.Group_Key.map(old.set_index('Group_Key')[col])
        if not s.Decision.isin(DECISIONS).all():
            raise ValueError('Invalid saved decision')
    stamp.write_text(fingerprint)
    return d,s


class Reviewer:
    def __init__(self,d,s):
        self.d,self.s=d,s
        self.keys=s.Group_Key.tolist()
        self.groups={k:g.reset_index(drop=True) for k,g in d.groupby('Group_Key',sort=False)}
        pending=np.flatnonzero(s.Decision.eq('Pending').to_numpy())
        self.i=int(pending[0]) if len(pending) else 0
        self.j=0
        self.fig,self.axes=plt.subplots(1,3,figsize=(16,8))
        self.fig.subplots_adjust(left=.025,right=.975,top=.78,bottom=.28,wspace=.08)
        self.info=self.fig.text(.5,.84,'',ha='center',fontsize=10)
        self.status=self.fig.text(.5,.18,'',ha='center',fontsize=11)
        self.note=TextBox(self.fig.add_axes([.16,.115,.76,.045]),'Notes: ')
        self.buttons=[]
        for k,(label,action) in enumerate([
            ('1 Same',lambda e:self.decide('Same_Source')),('2 Different',lambda e:self.decide('Different_Source')),('3 Uncertain',lambda e:self.decide('Uncertain')),('0 Pending',lambda e:self.decide('Pending')),('Prev group',lambda e:self.move(-1)),('Next group',lambda e:self.move(1)),('Prev pair',lambda e:self.pair(-1)),('Next pair',lambda e:self.pair(1)),('Save / Quit',lambda e:plt.close(self.fig))]):
            b=Button(self.fig.add_axes([.02+k*.107,.035,.103,.05]),label); b.on_clicked(action); self.buttons.append(b)
        self.fig.canvas.mpl_connect('key_press_event',self.key)
        self.fig.canvas.mpl_connect('close_event',lambda e:self.save())
        self.show(); self.save()

    def save(self):
        save_csv(self.s,'group_review_results.csv')
        cols=['Group_A','Group_B','Evidence_ID','Notes']
        save_csv(self.s[self.s.Decision.eq('Same_Source')][cols],'confirmed_merge_groups.csv')
        rows=[]
        for decision in DECISIONS:
            g=self.s[self.s.Decision.eq(decision)]
            rows.append(dict(Decision=decision,Group_Relations=len(g),Associated_Candidate_Pairs=int(g.Pair_Count.sum())))
        save_csv(pd.DataFrame(rows),'review_summary.csv')
        save_csv(self.d.merge(self.s[['Group_Key','Decision','Evidence_ID']],on='Group_Key',validate='many_to_one'),'candidate_pairs_with_group_decision.csv')

    def show(self):
        g=self.groups[self.keys[self.i]]; r=g.iloc[self.j]
        self.loaded=False
        for ax in self.axes: ax.clear(); ax.axis('off')
        try:
            a=read_image(r.Reference_Split,r.Reference_File)
            b=read_image(r.Query_Split,r.Query_File)
            direction=int(r.Best_Direction)
            for ax,img,title in zip(self.axes,[a,b,transform(b,direction)],[f'Reference: {r.Reference_Split} / {r.Reference_Group}',f'Query: {r.Query_Split} / {r.Query_Group}',DIRECTIONS[direction]]):
                ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); ax.set_title(title)
            self.loaded=True
        except Exception as exc:
            self.axes[1].text(.5,.5,str(exc),ha='center',va='center',wrap=True)
        self.fig.suptitle(f'Group relation {self.i+1}/{len(self.keys)} | {self.keys[self.i]} | Pair {self.j+1}/{len(g)} | {r.Review_ID}',fontsize=15)
        self.info.set_text(f'SSIM={r.SSIM:.4f} | pHash={r.pHash_Distance} | ORB Inliers={r.ORB_Inliers} | Ratio={r.ORB_Inlier_Ratio:.2%}\nRef: {r.Reference_Original}\nQuery: {r.Query_Original}')
        self.note.set_val(str(self.s.at[self.i,'Notes']))
        done=int(self.s.Decision.ne('Pending').sum())
        self.status.set_text(f'Reviewed {done}/{len(self.keys)} | Current: {self.s.at[self.i,"Decision"]} | Evidence: {self.s.at[self.i,"Evidence_ID"]}')
        self.fig.canvas.draw_idle()

    def decide(self,decision):
        if not self.loaded and decision!='Pending':
            print('Image load failed; no decision saved.'); return
        note=self.note.text.strip()
        if decision in ('Same_Source','Different_Source') and not note:
            self.status.set_text('Enter a short evidence note before confirming Same or Different.'); self.fig.canvas.draw_idle(); return
        self.s.loc[self.i,['Decision','Evidence_ID','Notes','Reviewed_At']]=[decision,self.groups[self.keys[self.i]].iloc[self.j].Review_ID if decision!='Pending' else '',note,datetime.now().isoformat(timespec='seconds')]
        self.save()
        if decision!='Pending':
            remaining=[(self.i+k)%len(self.keys) for k in range(1,len(self.keys)+1) if self.s.at[(self.i+k)%len(self.keys),'Decision']=='Pending']
            if remaining: self.i=remaining[0]; self.j=0
        self.show()

    def move(self,delta):
        self.i=(self.i+delta)%len(self.keys); self.j=0; self.show()

    def pair(self,delta):
        self.j=(self.j+delta)%len(self.groups[self.keys[self.i]]); self.show()

    def key(self,e):
        if self.note.capturekeystrokes: return
        if e.key in ('0','1','2','3'): self.decide(DECISIONS[int(e.key)])
        elif e.key=='left': self.move(-1)
        elif e.key=='right': self.move(1)
        elif e.key=='up': self.pair(-1)
        elif e.key=='down': self.pair(1)
        elif e.key in ('q','Q'): plt.close(self.fig)


if __name__=='__main__':
    d,s=prepare()
    print('Candidate pairs:',len(d),'Group relations:',len(s))
    print(s.Decision.value_counts().to_string())
    print('Output:',OUT)
    if len(s):
        # Avoid default shortcuts interfering with review keys.
        for key in ['keymap.quit','keymap.back','keymap.forward','keymap.home','keymap.xscale','keymap.yscale']:
            plt.rcParams[key]=[]
        reviewer=Reviewer(d,s)
        plt.show()
        reviewer.save()
        print(reviewer.s.Decision.value_counts().to_string())
