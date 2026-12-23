import numpy as np, json, mediapipe as mp, cv2
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw
from common import *
def mpimg(im): return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.array(im.convert('RGB'))))
face=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path='assets/face_landmarker.task'),num_faces=1,min_face_detection_confidence=0.3))
hand=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path='assets/hand_landmarker.task'),num_hands=4,min_hand_detection_confidence=0.2,min_hand_presence_confidence=0.2))
def run_face(im,box):
    x0,y0,x1,y1=box; c=im.crop(box).resize(((x1-x0)*3,(y1-y0)*3),Image.LANCZOS); r=face.detect(mpimg(c))
    if not r.face_landmarks: return None
    return [(x0+l.x*(x1-x0), y0+l.y*(y1-y0)) for l in r.face_landmarks[0]]
def run_hands(im,box):
    x0,y0,x1,y1=box; c=im.crop(box).resize(((x1-x0)*2,(y1-y0)*2),Image.LANCZOS); r=hand.detect(mpimg(c))
    return [[(x0+l.x*(x1-x0), y0+l.y*(y1-y0)) for l in h] for h in r.hand_landmarks]
if __name__=='__main__':
    pose=Image.open('work/pose.png')
    f=run_face(pose,(430,430,960,1010)); h=run_hands(pose,(80,330,620,900))
    print('face',None if f is None else len(f),'hands',len(h))
    json.dump({'face':f,'hands':h},open('work/pose_lm.json','w'))
    g=pose.copy(); d=ImageDraw.Draw(g)
    for x,y in (f or []): d.ellipse([x-1.5,y-1.5,x+1.5,y+1.5],fill=(0,255,255))
    for hh in h:
        for i,(x,y) in enumerate(hh): d.ellipse([x-5,y-5,x+5,y+5],fill=(0,255,0)); d.text((x+6,y-6),str(i),fill=(255,255,255))
    g.crop((100,380,980,1100)).resize((1760,1440)).save('work/lm.png')
    pose.crop((500,520,940,960)).resize((1320,1320),Image.LANCZOS).save('work/facezoom.png')
    pose.crop((130,400,520,880)).resize((975,1200),Image.LANCZOS).save('work/handzoom.png')
    # per-frame tracking for the graphics section
    out={}
    for name,t,box in (('clap',5.60,(700,840,860)),('turn',23.20,None)):
        frames=read(t,25); rows=[]
        for fr in frames:
            f=run_face(fr,(640,230,1160,720) if name=='clap' else (600,150,1150,650))
            hs=run_hands(fr,(560,450,1150,1000) if name=='clap' else (380,250,900,800))
            rows.append({'face':f,'hands':hs})
        print(name,'face found',sum(r['face'] is not None for r in rows),'hands/frame',[len(r['hands']) for r in rows])
        out[name]=rows
    json.dump(out,open('work/track.json','w'))
