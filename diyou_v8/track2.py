import numpy as np, json, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw
from common import *
def img(im): return mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(np.array(im)))
face=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path='assets/face_landmarker.task'),num_faces=1,min_face_detection_confidence=0.3))
hand=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path='assets/hand_landmarker.task'),num_hands=2,min_hand_detection_confidence=0.2,min_hand_presence_confidence=0.2))
def faces(fr):
    out=[]
    for box in ((600,120,1150,700),(0,120,550,700),(1150,120,1700,700)):      # bride, man, woman
        r=face.detect(img(fr.crop(box).resize(((box[2]-box[0])*2,(box[3]-box[1])*2))))
        if r.face_landmarks:
            P=np.array([(box[0]+l.x*(box[2]-box[0]),box[1]+l.y*(box[3]-box[1])) for l in r.face_landmarks[0]]); c=(P.min(0)+P.max(0))/2
            out.append([float(c[0]),float(c[1]),float((P.max(0)-P.min(0)).max()/2)])
        else: out.append(None)
    return out
def hands(fr):
    box=(350,200,1200,1080); r=hand.detect(img(fr.crop(box).resize((1700,1760))))
    return [[(box[0]+l.x*850,box[1]+l.y*880) for l in h] for h in r.hand_landmarks]
T={}
for name,t,n in (('clap',4.66,59),('turn',23.0,36)):
    rows=[{'faces':faces(f),'hands':hands(f)} for f in read(t,n)]
    T[name]=rows
    print(name,'bride',sum(r['faces'][0] is not None for r in rows),'/',n,'hands',[len(r['hands']) for r in rows])
o=json.load(open('work/track2.json')); o.update(T); json.dump(o,open('work/track2.json','w'))
