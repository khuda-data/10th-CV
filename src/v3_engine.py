"""SelfiePreference v3: shared DINOv2 side pass, selective aligned CLIP pass."""
try:
    from src.capture import PairedBurst,chosen,create_models
    from src.recommendation import ANGLES,ORDER,cheek,allowed,side_result,recommend
except ImportError:
    from capture import PairedBurst,chosen,create_models
    from recommendation import ANGLES,ORDER,cheek,allowed,side_result,recommend
from pathlib import Path
import csv,cv2,numpy as np,base64,threading,queue,traceback,time
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
HEADS=('A-Q','A')
class Engine:
    def __init__(self):
        import torch,open_clip
        from transformers import Dinov2Model
        from huggingface_hub import hf_hub_download
        torch.set_num_threads(3)
        self.torch=torch
        self.dino=Dinov2Model.from_pretrained(str(ROOT/'data/dinov2-base'),local_files_only=True).eval()
        path=ROOT/'data/open_clip_model.safetensors'
        if not path.exists():
            path=hf_hub_download('laion/CLIP-ViT-B-16-laion2B-s34B-b88K','open_clip_model.safetensors',local_files_only=True)
        model,_,pre=open_clip.create_model_and_transforms('ViT-B-16',pretrained=str(path))
        self.visual=model.visual.eval()
        self.mean=torch.tensor(pre.transforms[-1].mean).view(1,3,1,1)
        self.std=torch.tensor(pre.transforms[-1].std).view(1,3,1,1)
        self.head={}
        for name,file in [('A-Q','AQ'),('A','A'),('C','C')]:
            with np.load(ROOT/'weights'/(file+'.npz')) as f:self.head[name]=(f['weight'],f['bias'])
    def score(self,tile,side):
        torch=self.torch
        with torch.inference_mode():
            x=torch.from_numpy(tile[None]).float()/255
            x=torch.cat((x,x.flip(2)))
            if side:
                y=((x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])).permute(0,3,1,2).contiguous()
                z=self.dino(y).last_hidden_state
                features=torch.cat((z[:,0],z[:,1:].mean(1)),1)
            else:features=self.visual((x.permute(0,3,1,2)-self.mean)/self.std)
            f=torch.nn.functional.normalize(features,dim=1).mean(0).numpy().astype(float)
            return {k:float(f@self.head[k][0]+self.head[k][1]) for k in (HEADS if side else ('C',))}

def encode_preview(tile):
    buf=cv2.imencode('.jpg',cv2.cvtColor(tile,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,91])[1]
    return 'data:image/jpeg;base64,'+base64.b64encode(buf).decode()

class Session:
    def __init__(self):
        self.burst=PairedBurst()
        self.frames={};self.sides={};self.clip={}
        self.prefs=(None,0,.3)
        self.jobs=queue.Queue()
        self.closed=threading.Event()
        self.error='';self.loading=True
        self.last=time.monotonic()
        self.saved=None
    def frame(self,det,mesh,rgb,active):
        b=self.burst
        n=len(self.frames)
        if n==17:return dict(n=n)
        y,q=b.measure(mesh,rgb)
        hint=q if isinstance(q,str) else '정면을 보고 시작하세요'
        if active:
            hint=b.step(det,rgb,y,q)
            if len(b.groups)>n:
                t=ORDER[n]
                self.frames[t]=chosen(b.groups,t)
                self.jobs.put(t)
                n+=1
        return dict(n=n,yaw=y,hint=hint,target=ORDER[n] if n<17 else None,count=len(b.pending),done=list(self.frames))
    def work(self,engine):
        self.loading=False
        while not self.closed.is_set() and len(self.sides)<17:
            try:t=self.jobs.get(timeout=.25)
            except queue.Empty:continue
            self.sides[t]=engine.score(self.frames[t].image,True)
        while not self.closed.is_set():
            missing=self.needed()-self.clip.keys()
            if not missing:
                self.closed.wait(.15)
                continue
            t=min(missing,key=abs)
            self.clip[t]=engine.score(self.frames[t].team,False)['C']
    def needed(self):
        targets=set()
        for h in HEADS:
            info=side_result(self.sides,h,self.prefs)
            targets.update(allowed(info['side']))
        return targets
    def status(self):
        if self.error:raise ValueError(self.error)
        n=len(self.sides)
        needed=self.needed() if n==17 else set()
        state=dict(loading=self.loading,count=n,extra=len(needed),scored=len(needed.intersection(self.clip.keys())))
        if needed and needed.issubset(self.clip):
            state['results']={k:recommend(self.clip,side_result(self.sides,k,self.prefs),self.prefs) for k in HEADS}
            state['curve']={t:self.clip[t] for t in sorted(needed)}
        return state
    def save(self):
        state=self.status()
        if 'results' not in state:raise ValueError('분석이 끝나면 저장할 수 있어요.')
        if self.saved and self.saved[0]==self.prefs:return self.saved[1]
        path=ROOT/datetime.now().strftime('SelfieV3_%Y%m%d_%H%M%S_%f')
        path.mkdir()
        def write(name,rows):
            with (path/name).open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
        rows=[]
        for t in ANGLES:
            f=self.frames[t]
            for name,tile in [('ours',f.image),('team',f.team)]:
                cv2.imencode('.png',cv2.cvtColor(tile,cv2.COLOR_RGB2BGR))[1].tofile(str(path/f'{name}_{t:+d}.png'))
            rows.append({'프레임':f.frame_id,'구간':cheek(t),'목표각(왼얼사+)':t,'측정각(왼얼사+)':f.yaw,
                '경계복제비율':f.edge,'선택':t==self.prefs[0],**self.sides[t],'C':state['curve'].get(t,'')})
        write('scores.csv',rows)
        fav,d,w=self.prefs
        write('summary.csv',[{'좌우모델':k,'각도모델':'C','AI 판정':v['side'],'좌우차':v['gap'],'AI 추천':cheek(v['angle']),
                '선호 사진':cheek(fav) if fav is not None else '없음','선호 방향':{1:'왼얼사',0:'없음',-1:'오얼사'}[d],
                '비중':w if d or fav is not None else 0,'오차':abs(fav-v['angle']) if fav is not None else '',
                '개인화 오차':abs(fav-v['custom']) if fav is not None else '', '개인화 판정':v['personal'],'개인화 추천':cheek(v['custom'])} for k,v in state['results'].items()])
        self.saved=(self.prefs,str(path))
        return str(path)
