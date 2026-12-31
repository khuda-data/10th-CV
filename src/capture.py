"""SelfiePreference preprocessing. Input arrays are RGB."""
from pathlib import Path
from dataclasses import dataclass
import math
import time
try:
    from src.recommendation import ORDER
except ImportError:
    from recommendation import ORDER
from zipfile import ZipFile
import cv2
import mediapipe as mp
import numpy as np

TASK = Path(__file__).resolve().parents[1] / 'data' / 'face_landmarker.task'
vision = mp.tasks.vision

def create_models():
    with ZipFile(TASK) as bundle:
        weights = bundle.read('face_detector.tflite')
    face = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=weights),
        min_detection_confidence=0.5))
    pose = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=TASK.read_bytes()),
        output_facial_transformation_matrixes=True))
    return face, pose

def image(rgb):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

def crop_face(face, rgb):
    boxes = [d.bounding_box for d in face.detect(image(rgb)).detections]
    if not boxes:
        return None
    b = max(boxes, key=lambda r: r.width*r.height)
    n = max(1, round(1.35*max(b.width,b.height)))
    x = round(b.origin_x + (b.width-n)/2)
    y = round(b.origin_y + (b.height-n)/2)
    h,w = rgb.shape[:2]
    tile = np.zeros((n,n,3), dtype=rgb.dtype)
    left, top = max(x,0), max(y,0)
    right, bottom = min(x+n,w), min(y+n,h)
    if right<=left or bottom<=top:
        return None
    tile[top-y:bottom-y,left-x:right-x] = rgb[top:bottom,left:right]
    method = cv2.INTER_AREA if n>224 else cv2.INTER_LINEAR
    return cv2.resize(tile,(224,224),interpolation=method)

def inspect(mesh,rgb,*,landmarks=None):
    h,w=rgb.shape[:2]
    scale=min(1,640/max(h,w))
    res=mesh.detect(image(cv2.resize(rgb,None,fx=scale,fy=scale)))
    if not res.face_landmarks:return None,'얼굴을 화면 중앙에 맞춰 주세요'
    rot=res.facial_transformation_matrixes[0]
    yaw=float(np.degrees(np.arcsin(np.clip(rot[2,0],-1,1))))
    pitch=np.degrees(np.arctan2(rot[2,1],rot[2,2]))
    roll=np.degrees(np.arctan2(rot[1,0],rot[0,0]))
    p=np.array([(v.x*w,v.y*h) for v in res.face_landmarks[0]])
    if landmarks is not None:landmarks.append(p)
    dist=lambda a,b:np.linalg.norm(p[a]-p[b])
    lo=p.min(0).astype(int);hi=p.max(0).astype(int)
    if min(lo)<1 or hi[0]>=w or hi[1]>=h:return yaw,'얼굴 전체가 보이게 해 주세요'
    if hi[1]-lo[1]<max(80,h*.24):return yaw,'조금 더 가까이 와 주세요'
    if abs(roll)>13 or abs(pitch)>19:return yaw,'고개를 세우고 카메라를 눈높이에 맞춰 주세요'
    if min(dist(159,145)/max(1,dist(33,133)),dist(386,374)/max(1,dist(362,263)))<.115:
        return yaw,'눈을 자연스럽게 떠 주세요'
    gray=cv2.cvtColor(rgb[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_RGB2GRAY)
    tile=cv2.resize(gray,(128,128),interpolation=cv2.INTER_AREA)
    center=tile[32:96,22:106]
    if center.mean()<42 or center.mean()>231:return yaw,'얼굴에 비치는 빛의 밝기를 조절해 주세요'
    if abs(center[:,:42].mean()-center[:,42:].mean())>62:return yaw,'얼굴 양쪽에 고르게 빛을 비춰 주세요'
    sharp=cv2.Laplacian(tile,cv2.CV_32F).var()
    if sharp<12:return yaw,'잠시 멈춰서 초점을 맞춰 주세요'
    return yaw,float(sharp)

COUNT=3
TOTAL=len(ORDER)*COUNT

@dataclass
class Shot:
    yaw: float
    image: np.ndarray
    sharp: float
    timestamp: float

def representative(target,group):
    return min(range(len(group)),key=lambda j:abs(group[j].yaw-target)-min(group[j].sharp,300)/300)

class Burst:
    def __init__(self):
        self.groups={}
        self.pending=[]
    def step(self,detector,rgb,yaw,quality):
        target=ORDER[len(self.groups)]
        if isinstance(quality,str) or yaw is None or abs(yaw-target)>2.35:
            if isinstance(quality,str):return quality
            return '오른쪽으로 조금 더 →' if yaw<target else '← 왼쪽으로 조금 더'
        now=time.monotonic()
        if self.pending and now-self.pending[-1].timestamp<.25:
            return '잠시 그대로 계세요'
        tile=crop_face(detector,rgb)
        if tile is None:return '얼굴을 화면 중앙에 맞춰 주세요'
        if any(np.array_equal(tile,f.image) for f in self.pending):
            return '같은 프레임이에요. 카메라를 확인하세요'
        self.pending.append(Shot(yaw,tile,quality,now))
        if len(self.pending)==COUNT:
            self.groups[target]=self.pending
            self.pending=[]
            return '촬영 완료'
        return '좋아요. 초록색이 될 때까지 유지하세요'

def aligned(rgb,points):
    # Same geometry and edge policy as khuda_cv.crop.align_crop.
    p=points[:468,:2].astype(float)
    eye=p[[263,362,386,374]].mean(0)-p[[33,133,159,145]].mean(0)
    angle=math.degrees(math.atan2(eye[1],eye[0]))
    h=np.ptp(p[:,1])/max(.5,math.cos(math.radians(angle)))
    width=1.6*max(h,np.ptp(p[:,0]))
    center=p.mean(0)
    M=cv2.getRotationMatrix2D(tuple(center),angle,224/width)
    M[0,2]+=112-center[0]
    M[1,2]+=112-center[1]
    tile=cv2.warpAffine(rgb,M,(224,224),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)
    # Measure the fraction of the team crop sampling outside the original frame.
    A=cv2.invertAffineTransform(M)
    y,x=np.ogrid[:224,:224]
    u,v=[a*x+b*y+c for a,b,c in A]
    edge=((u<0)|(u>rgb.shape[1]-1)|(v<0)|(v>rgb.shape[0]-1)).mean()
    return tile,float(edge)

@dataclass
class Pair:
    yaw:float
    image:np.ndarray
    sharp:float
    timestamp:float
    team:np.ndarray
    edge:float
    frame_id:int
    size:str

class PairedBurst(Burst):
    def __init__(self):
        super().__init__()
        self.frame_id=0
    def measure(self,mesh,frame):
        self.frame_id+=1
        self.points=[]
        return inspect(mesh,frame,landmarks=self.points)
    def step(self,detector,rgb,yaw,quality):
        target=len(self.groups)
        b=len(self.pending)
        hint=super().step(detector,rgb,yaw,quality)

        group=self.groups.get(ORDER[target],self.pending)
        if len(group)>b:
            f=group[b]
            tile,edge=aligned(rgb,self.points[0])
            group[b]=Pair(f.yaw,f.image,f.sharp,f.timestamp,tile,edge,self.frame_id,
                          f'{rgb.shape[1]}x{rgb.shape[0]}')
        return hint

def chosen(groups,t):
    return groups[t][representative(t,groups[t])]
