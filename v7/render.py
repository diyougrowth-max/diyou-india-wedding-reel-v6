"""DIYOU India Haldi 30 s, V7.  python3 render.py prep | render | still t1 t2 ..."""
import sys, os, pickle, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0,'../cinema'); from film import load, grade
import toon
FPS=25; DUR=30.0; W,H=1080,1920
ORANGE=(255,121,0); WHITE=(255,255,255); GOLD=(255,196,70); IVORY=(255,244,222)
FOOT='../diyou_v5/footage'; YATRA='../diyou_v8/assets/Yatra.ttf'
def font(s,w=800,file=f'{FOOT}/Montserrat.ttf'):
    f=ImageFont.truetype(file,s)
    if file.endswith('Montserrat.ttf'): f.set_variation_by_axes([w])
    return f
# reel start, end, source start, speed, subject, crop height (from,to), face height in frame, kind
SEG=[( 0.0, 4.0, 8.70,1.0,'bride',(880,800),.40,'open'),
     ( 4.0, 5.0, 0.30,1.0,'group',(1080,1010),.45,'real'),
     ( 5.0, 6.0,20.20,1.0,'man',  (800,740),.34,'real'),
     ( 6.0, 7.0,25.20,0.6,'bride',(820,760),.36,'real'),
     ( 7.0, 7.5,28.60,1.0,'friend',(780,740),.34,'real'),
     ( 7.5, 8.0,14.60,0.6,'bride',(700,660),.36,'real'),
     ( 8.0,10.5, 4.66,1.0,'bride',(980,880),.36,'clap'),
     (10.5,11.0,30.00,0.6,'group',(1080,1040),.40,'real'),
     (11.0,12.0,16.20,1.0,'tri',  (1000,960),.34,'tri'),
     (12.0,17.0,12.00,1.0,'bride',(1060,1000),.42,'haldi'),
     (17.0,18.0,31.20,1.0,'man',  (900,820),.36,'real'),
     (18.0,19.0, 1.20,1.0,'friend',(900,820),.36,'real'),
     (19.0,20.5,22.80,0.6,'bride',(860,780),.36,'real'),
     (20.5,22.0,32.00,0.6,'group',(1080,1080),.45,'card'),
     (22.0,25.0,29.20,1.0,'bride',(900,820),.36,'close'),
     (25.0,30.0,31.80,0.3,'bride',(820,780),.45,'end')]
ILLO=[(1.0,4.0),(14.0,17.0),(23.4,30.0)]                                   # reel times that need painted frames
def seg(t): return next(i for i,s in enumerate(SEG) if s[0]<=t<s[1]-1e-6)
def sidx(s,t): return min((s[2]+(t-s[0])*s[3])*FPS, 838.0)
BOX={'bride':(600,100,1150,700),'man':(0,100,550,700),'friend':(1150,100,1700,700)}
DEF={'bride':(900,510),'man':(250,420),'friend':(1500,450),'group':(960,480),'tri':(900,520)}
def window(k,t,sub,cen):
    """crop rectangle x0,y0,w,h in source pixels"""
    s=SEG[k]; u=(t-s[0])/(s[1]-s[0]); e=u*u*(3-2*u); ch=s[5][0]+(s[5][1]-s[5][0])*e; cw=ch*W/H
    cx,cy=cen; return (float(np.clip(cx-cw/2,0,1920-cw)), float(np.clip(cy-ch*s[6],0,1080-ch)), cw, ch)
def cut(img,r):
    x0,y0,cw,ch=r; A=np.float32([[cw/W,0,x0],[0,ch/H,y0]])
    return cv2.warpAffine(img,A,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
# ------------------------------------------------ preparation
def prep():
    import mediapipe as mp, onnxruntime as ort
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    F=load(); os.makedirs('work/t',exist_ok=True)
    det=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path='../diyou_v8/assets/face_landmarker.task'),num_faces=1,min_face_detection_confidence=0.3))
    C={}
    for sub,(x0,y0,x1,y1) in BOX.items():
        pts=[]
        for f in F:
            c=cv2.cvtColor(cv2.imdecode(f,1)[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
            r=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.resize(c,None,fx=2,fy=2))))
            if r.face_landmarks:
                P=np.array([(x0+l.x*(x1-x0),y0+l.y*(y1-y0)) for l in r.face_landmarks[0]]); pts.append((P.min(0)+P.max(0))/2)
            else: pts.append(None)
        good=[i for i,p in enumerate(pts) if p is not None]; print(sub,len(good),'/',len(F),flush=True)
        C[sub]=np.stack([np.interp(range(len(F)),good,[pts[i][a] for i in good]) for a in (0,1)],1)
    net=ort.InferenceSession('/root/.rembg/models/u2net_human_seg/u2net_human_seg.onnx',providers=['CPUExecutionProvider'])
    pickle.dump(C,open('work/centres.pkl','wb'))
    done=0
    need=[]
    for n in range(int(DUR*FPS)):
        t=n/FPS; k=seg(t); s=SEG[k]
        illo=any(a<=t<b for a,b in ILLO); live=s[7]=='haldi' and t<14.0
        if illo or live:
            i=int(round(sidx(s,t)/2)*2)                                                   # painted on twos
            key=(k,i)
            if live: key=(k,int(sidx(s,t)))
            if key not in need: need.append(key)
    for k,i in need:
        s=SEG[k]; t=s[0]+(i/FPS-s[2])/s[3]; t=min(max(t,s[0]),s[1]-.001)
        r=window(k,t,s[4],C['bride'][i]); c=cut(cv2.imdecode(F[i],1),r)
        if not (s[7]=='haldi' and t<14.0-.001):
            cx,cy=C['bride'][i]; face=((cx-r[0])*W/r[2],(cy-r[1])*H/r[3],120*H/r[3])
            cv2.imwrite(f'work/t/{k}_{i}.png',toon.style(c,face))
        done+=1
        if done%20==0: print(done,'/',len(need),flush=True)
    print('prepared',len(need))
# ------------------------------------------------ art
def marigold(d,x,y,r,spin=0,a=255):
    d.ellipse([x-r*.86,y-r*.86,x+r*.86,y+r*.86],fill=(222,108,0,a))
    for rr,n,col in ((.68,11,(255,150,0)),(.44,8,(255,188,20)),(.18,5,(255,220,80))):
        for k in range(n):
            th=spin+k*2*np.pi/n+rr*5; px,py=x+np.cos(th)*r*rr,y+np.sin(th)*r*rr; q=r*.28
            d.ellipse([px-q,py-q,px+q,py+q],fill=col+(a,),outline=(196,92,0,a))
FL=Image.new('RGBA',(120,120),(0,0,0,0)); marigold(ImageDraw.Draw(FL),60,60,56)
def flower(o,x,y,r,spin=0):
    f=FL.rotate(np.degrees(spin),Image.BICUBIC).resize((max(int(2*r),2),)*2,Image.LANCZOS); o.alpha_composite(f,(int(x-r),int(y-r))) if -r<x<W+r and r<y<H-r and r<x<W-r else None
def backdrop(t,beat):
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    rad=np.clip(np.hypot(xx-540,yy-820)/1300,0,1)[...,None]
    im=np.array((255,132,8),np.float32)*(1-rad)+np.array((92,12,18),np.float32)*rad
    ang=np.arctan2(yy-820,xx-540)+t*.22
    rays=((np.sin(ang*18)>0).astype(np.float32)*(1-rad[...,0])*26)[...,None]
    o=Image.fromarray(np.clip(im+rays,0,255).astype(np.uint8)).convert('RGBA'); g=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(g)
    for ring,(R,n,sp) in enumerate(((420,24,.35),(560,32,-.25),(720,40,.18))):
        R=R*(1+.035*beat)
        for k in range(n):
            th=k*2*np.pi/n+t*sp; x,y=540+np.cos(th)*R,820+np.sin(th)*R; q=38+ring*8
            d.arc([x-q,y-q,x+q,y+q],np.degrees(th)-90,np.degrees(th)+90,fill=(255,214,130,110),width=4); d.ellipse([x-6,y-6,x+6,y+6],fill=(255,230,170,150))
        d.ellipse([540-R+46,820-R+46,540+R-46,820+R-46],outline=(255,205,110,70),width=3)
    return Image.alpha_composite(o,g)
def garlands(o,t,beat,drop):
    d=ImageDraw.Draw(o)
    for gi,x in enumerate((58,150,930,1022)):
        ln=(9,6,6,9)[gi]; sway=np.sin(t*np.pi+gi*1.3)*(16+10*beat)
        for k in range(ln):
            y=-30+k*62+(1-drop)*-700; px=x+sway*(k/ln)**1.4
            marigold(d,px,y,30,spin=k+gi)
def petals(o,t,bursts):
    d=ImageDraw.Draw(o)
    for bi,(at,cx,cy) in enumerate(bursts):
        a=t-at
        if not 0<=a<1.6: continue
        rng=np.random.default_rng(bi*7+3)
        for k in range(46):
            th=rng.uniform(0,6.28); v=rng.uniform(350,1100); x=cx+np.cos(th)*v*a*np.exp(-a*.8); y=cy+np.sin(th)*v*a*np.exp(-a*.8)+620*a*a
            r=rng.uniform(9,22); ph=th+a*rng.uniform(-9,9); al=int(255*min(1,(1.6-a)*2))
            col=[(255,170,0),(255,205,40),(240,100,0),(255,236,170)][k%4]
            pts=[(x+np.cos(ph+q)*r*(1 if q%3 else .45),y+np.sin(ph+q)*r*(.7 if q%3 else .3)) for q in np.linspace(0,6.28,8)[:-1]]
            d.polygon(pts,fill=col+(al,))
def back_ease(k): k=min(max(k,0),1)-1; return 1+2.9*k*k*k+1.9*k*k
def word(o,s,cx,cy,size,t,t0,beat,step=.045):
    """festival lettering, letters drop in one after another and then dance on the beat"""
    f=font(size,file=YATRA); total=sum(f.getlength(c) for c in s); x=cx-total/2
    for i,c in enumerate(s):
        cw=f.getlength(c); k=(t-t0-i*step)/.28
        if k>0:
            pad=60; g=Image.new('RGBA',(int(cw)+pad*2,int(size*1.6)+pad),(0,0,0,0)); d=ImageDraw.Draw(g); mid=(g.width/2,g.height/2)
            d.text((mid[0]+10,mid[1]+14),c,font=f,fill=(70,6,10,255),anchor='mm',stroke_width=12,stroke_fill=(70,6,10,255))
            d.text(mid,c,font=f,fill=IVORY+(255,),anchor='mm',stroke_width=12,stroke_fill=(128,20,14,255))
            grad=np.linspace(0,1,g.height)[:,None]; fill=np.zeros((g.height,g.width,4),np.uint8)
            fill[...,:3]=(np.array((255,236,130))*(1-np.clip((grad-.3)*2.2,0,1))[...,None]+np.array((255,128,0))*np.clip((grad-.3)*2.2,0,1)[...,None]).astype(np.uint8)
            m=Image.new('L',g.size,0); ImageDraw.Draw(m).text(mid,c,font=f,fill=255,anchor='mm'); fill[...,3]=np.array(m); g.alpha_composite(Image.fromarray(fill))
            sc=max(back_ease(k),.05); ang=(1-min(k,1))*(18 if i%2 else -18)+np.sin(t*2*np.pi+i*.9)*2.6
            g=g.resize((max(int(g.width*sc),1),max(int(g.height*sc*(1+.06*beat)),1)),Image.LANCZOS).rotate(ang,Image.BICUBIC,expand=True)
            y=cy-(1-min(k,1))*140-beat*12*(1 if i%2 else .4)
            o.alpha_composite(g,(int(x+cw/2-g.width/2),int(y-g.height/2)))
        x+=cw
def arch_points(top,half=486,cusps=11):
    """scalloped wedding arch, open at the bottom"""
    spring=top+430; P=[(540-half,H+40)]
    for side in (-1,1):
        u=np.linspace(0,1,240); x=540+side*half*np.cos(u*np.pi/2)**.85; y=spring-(spring-top)*np.sin(u*np.pi/2)**1.15
        sc=np.abs(np.sin(u*np.pi*cusps/2))*22; x=x-side*sc*np.cos(u*np.pi/2); y=y+sc*np.sin(u*np.pi/2)
        pts=list(zip(x,y)); P+=pts if side<0 else pts[::-1]
    return P+[(540+half,H+40)]
def arch(bg,rgb,dy,top,t,beat):
    """the painted frame seen through the arch: nobody is cut out, so hands and faces stay whole"""
    P=arch_points(top)
    m=Image.new('L',(W*2,H*2),0); ImageDraw.Draw(m).polygon([(x*2,y*2) for x,y in P],fill=255); m=m.resize((W,H),Image.LANCZOS)
    pic=np.array(rgb); pic=cv2.warpAffine(pic,np.float32([[1,0,0],[0,1,dy]]),(W,H),borderMode=cv2.BORDER_REPLICATE)
    out=bg.copy(); out.paste(Image.fromarray(pic),(0,0),m); d=ImageDraw.Draw(out)
    d.line(P,fill=IVORY+(255,),width=20,joint='curve'); d.line(P,fill=GOLD+(255,),width=10,joint='curve')
    Q=np.array(P[1:-1]); L=np.r_[0,np.cumsum(np.hypot(*np.diff(Q,axis=0).T))]
    for j,s in enumerate(np.arange(0,L[-1],74)):
        marigold(d,np.interp(s,L,Q[:,0]),np.interp(s,L,Q[:,1]),(30 if j%2 else 23)*(1+.12*beat*(j%2)),spin=t*1.6+j)
    for x in (540-486,540+486):
        for k in range(16): marigold(d,x+np.sin(t*np.pi+k*.5)*5,top+470+k*64,26,spin=k+t)
    return out
def wipe(a,b,k,n):
    """brush sweep from a to b with a gold edge, k 0..1"""
    if k<=0: return a
    if k>=1: return b
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    nz=cv2.resize(np.random.default_rng(4).standard_normal((48,27)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)
    f=(xx*.55+yy)/(W*.55+H)
    pos=-.08+1.16*k*k*(3-2*k); m=np.clip((pos-f)/.004,0,1)[...,None]
    out=a*(1-m)+b*m
    edge=np.exp(-((f-pos)/.011)**2)[...,None]; out=out*(1-edge)+np.array((255,214,110),np.float32)*edge
    im=Image.fromarray(np.clip(out,0,255).astype(np.uint8)).convert('RGBA'); g=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(g)
    for j,x in enumerate(range(0,W+1,86)):
        y=pos*(W*.55+H)-x*.55
        if -40<y<H+40: marigold(d,x,y,44 if j%2 else 32,spin=k*9+j)
    return np.array(Image.alpha_composite(im,g).convert('RGB'))
# ------------------------------------------------ type and brand
LOCK=Image.open(f'{FOOT}/lockup.png').convert('RGBA'); LOCK=LOCK.crop(LOCK.getbbox())
def lockup(w,tag=True):
    l=LOCK if tag else LOCK.crop((0,0,LOCK.width,int(LOCK.height*.66)))
    l=l.crop(l.getbbox()); return l.resize((w,round(l.height*w/l.width)),Image.LANCZOS)
def text(o,xy,s,size,weight=800,fill=WHITE,a=1.0,anchor='mm',shadow=True):
    if a<=0: return
    g=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(g); f=font(size,weight)
    if shadow:
        d.text((xy[0],xy[1]+4),s,font=f,fill=(0,0,0,230),anchor=anchor); g=g.filter(ImageFilter.GaussianBlur(9)); d=ImageDraw.Draw(g)
        d.text((xy[0]+1,xy[1]+2),s,font=f,fill=(0,0,0,120),anchor=anchor)
    d.text(xy,s,font=f,fill=fill+(255,),anchor=anchor)
    if a<1: g.putalpha(g.getchannel('A').point(lambda v:int(v*a)))
    o.alpha_composite(g)
def rise(t,t0,dur=.35): k=min(max((t-t0)/dur,0),1); return k*k*(3-2*k)
def chrome(o,brand=True):
    d=ImageDraw.Draw(o)
    d.rounded_rectangle([54,196,520,246],radius=25,fill=(0,0,0,165)); d.text((287,221),'Editing demo • Stock footage',font=font(25,600),fill=WHITE+(255,),anchor='mm')
    if brand:
        d.rounded_rectangle([730,184,1030,258],radius=18,fill=(0,0,0,215))
        l=lockup(268,False); o.alpha_composite(l,(746,221-l.height//2))
# ------------------------------------------------ frame
class Ctx: pass
def real(X,k,t):
    s=SEG[k]; x=sidx(s,t); i=int(x); a=x-i
    im=cv2.imdecode(X.F[i],1)
    if a>.05 and s[3]<1:                                                                   # smooth slow motion
        B=cv2.imdecode(X.F[i+1],1); g=[cv2.cvtColor(cv2.resize(z,(960,540)),cv2.COLOR_BGR2GRAY) for z in (im,B)]
        d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); f,b=[cv2.resize(d.calc(p,q,None),(1920,1080))*2 for p,q in (g,g[::-1])]
        yy,xx=np.mgrid[0:1080,0:1920].astype(np.float32)
        im=cv2.addWeighted(cv2.remap(im,xx-a*f[...,0],yy-a*f[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT),1-a,
                           cv2.remap(B,xx-(1-a)*b[...,0],yy-(1-a)*b[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT),a,0)
    return im
def finish(bgr):
    bl=cv2.GaussianBlur(bgr,(0,0),1.5); bgr=np.clip(bgr.astype(np.float32)+(bgr.astype(np.float32)-bl)*.45,0,255).astype(np.float32)
    g=grade(bgr)*X_vig; return (np.clip(g,0,1)*255).astype(np.uint8)[...,::-1]
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
X_vig=(1-.30*np.clip(((xx/W-.5)/.64)**2+((yy/H-.46)/.64)**2-.14,0,1))[...,None].astype(np.float32)
def painted(k,t):
    s=SEG[k]; i=int(round(sidx(s,t)/2)*2)
    im=cv2.imread(f'work/t/{k}_{i}.png'); assert im is not None,(k,i,t)
    return im[...,::-1].copy(),None
def centre(X,k,t):
    s=SEG[k]; i=int(sidx(s,t)); sub=s[4]
    if sub in X.C:
        lo,hi=max(int(s[2]*FPS),i-12),min(838,i+13); return X.C[sub][lo:hi].mean(0)
    return np.array(DEF[sub],float)
def frame(X,n):
    t=n/FPS; k=seg(t); s=SEG[k]; kind=s[7]; beat=float(np.exp(-((t%.5))*11))
    zoom=1.0
    def shot(kk=k,tt=t,cen=None,z=1.0,sub=None):
        r=window(kk,tt,sub or SEG[kk][4],centre(X,kk,tt) if cen is None else cen)
        if z!=1: x0,y0,cw,ch=r; r=(x0+cw*(1-1/z)/2,y0+ch*(1-1/z)*.4,cw/z,ch/z)
        return finish(cut(real(X,kk,tt),r))
    punch=1+.045*max(0,1-(t-s[0])/.24) if t>=4 else 1
    over=Image.new('RGBA',(W,H),(0,0,0,0)); brand=True
    if kind=='open':
        live=shot(z=1+.02*beat)
        if t<1.0: out=live
        else:
            p,m=painted(k,t)
            bg=backdrop(t,beat); garlands(bg,t,beat,rise(t,1.5,.6))
            art=arch(bg,p,70,300,t,beat); petals(art,t,[(2.0,540,900),(3.0,200,700)]); art=np.array(art.convert('RGB'))
            out=wipe(live,art,(t-1.0)/.8,n)
        if t<1.15:
            a=1-rise(t,.9,.25); text(over,(540,1380),'Still in your',88,800,a=a); text(over,(540,1488),'gallery?',112,900,ORANGE,a=a)
        elif t>=2.0:
            a=rise(t,2.0,.25); text(over,(540,1460+int(40*(1-a))),'Watch it',80,600,a=a); b=rise(t,2.5,.25); text(over,(540,1570+int(40*(1-b))),'come alive.',108,900,ORANGE if False else WHITE,a=b)
    elif kind=='real': out=shot(z=punch)
    elif kind=='card':                                                            # the whole celebration in one frame
        x=sidx(s,t); full=real(X,k,t); u=(t-s[0])/(s[1]-s[0])
        bg=cv2.GaussianBlur(cut(full,(656,0,608,1080)),(0,0),22)*.45
        cw=1500-90*u; ch=cw*1180/1080; ch=min(ch,1080); cw=ch*1080/1180
        pane=cv2.warpAffine(full,np.float32([[cw/1080,0,960-cw/2],[0,ch/1180,1080-ch]]),(1080,1180),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
        out=bg.astype(np.uint8)[...,::-1].copy(); out[370:1550]=(np.clip(grade(pane.astype(np.float32)),0,1)*255).astype(np.uint8)[...,::-1]
        d=ImageDraw.Draw(over)
        for y in (362,1550): d.rectangle([0,y,W,y+8],fill=ORANGE+(255,))
    elif kind=='clap':
        out=shot(z=punch+.05*max([0]+[1-(t-c)/.25 for c in X.claps if 0<=t-c<.25]))
        d=ImageDraw.Draw(over)
        for c,(hx,hy) in zip(X.claps,X.hands):
            q=(t-c)/.36
            if 0<=q<1:
                x0,y0,cw,ch=window(k,t,'bride',centre(X,k,t)); px,py=(hx-x0)*W/cw,(hy-y0)*H/ch
                for j in range(12):
                    th=j*np.pi/6; a=int(255*(1-q))
                    d.line([(px+np.cos(th)*(50+210*q),py+np.sin(th)*(50+210*q)),(px+np.cos(th)*(100+260*q),py+np.sin(th)*(100+260*q))],fill=(255,228,140,a),width=9)
                petals(over,t,[(c,px,py)])
    elif kind=='tri':
        out=(shot(sub='bride').astype(np.float32)*.55).astype(np.uint8); out=cv2.GaussianBlur(out,(0,0),14)
        for j,(sub,cen) in enumerate((('man',X.C['man']),('bride',X.C['bride']),('friend',X.C['friend']))):
            a=rise(t,s[0]+j*.12,.22)
            c=cen[int(sidx(s,t))]; ch=560.0; cw=ch*1080/636
            x0=np.clip(c[0]-cw/2,0,1920-cw); y0=np.clip(c[1]-ch*(.56 if j==0 else .38),0,1080-ch)
            pane=cv2.warpAffine(real(X,k,t),np.float32([[cw/1080,0,x0],[0,ch/636,y0]]),(1080,636),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
            pane=(np.clip(grade(pane.astype(np.float32)),0,1)*255).astype(np.uint8)[...,::-1]
            off=int((1-a)*W)*(1 if j%2 else -1); y=j*642
            if off>0: out[y:y+636,off:]=pane[:,:W-off]
            else: out[y:y+636,:W+off]=pane[:,-off:]
        d=ImageDraw.Draw(over)
        for y in (636,1278): d.rectangle([0,y,W,y+6],fill=ORANGE+(255,))
    elif kind=='haldi':
        if t<14.0:
            i=int(sidx(s,t)); r=window(k,s[0]+(i/FPS-s[2]),'bride',X.C['bride'][i])
            rgb=finish(cut(cv2.imdecode(X.F[i],1),r)); m=None
        def scene(rgb,m):
            bg=backdrop(t,beat); garlands(bg,t,beat,rise(t,12.0,.5))
            art=arch(bg,rgb,390+int(14*beat),790,t,beat)
            word(art,'HALDI',540,430,292,t,12.0,beat); word(art,'HAI!',540,690,215,t,12.5,beat)
            petals(art,t,[(12.0,540,430),(12.5,540,700),(14.0,180,900),(15.0,900,800),(16.0,540,500)])
            return np.array(art.convert('RGB'))
        if t<13.9: out=scene(rgb,m)
        else:
            p,pm=painted(k,max(t,14.0))
            if t<14.6:
                j=int(sidx(s,13.96)); rgb,m=finish(cut(cv2.imdecode(X.F[j],1),window(k,13.96,'bride',X.C['bride'][j]))),None
                out=wipe(scene(rgb,m),scene(p,pm),(t-13.9)/.7,n)
            else: out=scene(p,pm)
        brand=True
    elif kind=='close':
        live=shot()
        if t>=23.4:
            p,m=painted(k,t); bg=backdrop(t,beat); garlands(bg,t,beat,1); art=arch(bg,p,60,290,t,beat)
            petals(art,t,[(23.5,540,800),(24.0,860,600)]); out=wipe(live,np.array(art.convert('RGB')),(t-23.4)/.55,n)
        else: out=live
        sh=np.zeros((H,W,4),np.uint8); sh[...,3]=(np.clip((np.arange(H)/H-.62)/.2,0,1)*190*rise(t,22.0))[:,None].astype(np.uint8); over=Image.fromarray(sh)
        a=rise(t,22.2); text(over,(540,1450+int(36*(1-a))),'You capture the joy.',68,600,a=a)
        b=rise(t,23.5); text(over,(540,1565+int(36*(1-b))),'We bring it to life.',80,900,GOLD,a=b)
    else:                                                                                  # closing screen
        o=Image.new('RGBA',(W,H),(9,7,7,255))
        glow=np.zeros((H,W,4),np.uint8); glow[...,0]=255; glow[...,1]=121
        glow[...,3]=(np.clip(1-np.hypot(xx-540,yy-600)/760,0,1)**1.6*95).astype(np.uint8); o=Image.alpha_composite(o,Image.fromarray(glow))
        p,m=painted(k,t); a=rise(t,25.0,.5); R=int(300*(.9+.1*a)); cx,cy=540,590
        x0,y0,cw,ch=window(k,t,'bride',centre(X,k,t)); c=centre(X,k,t); fx,fy=(c[0]-x0)*W/cw,(c[1]-y0)*H/ch
        half=400; bx=int(np.clip(fx-half,0,W-2*half)); by=int(np.clip(fy-half,0,H-2*half))
        por=Image.fromarray(p[by:by+2*half,bx:bx+2*half]).resize((2*R,2*R),Image.LANCZOS).convert('RGBA')
        mk=Image.new('L',(2*R*3,2*R*3),0); ImageDraw.Draw(mk).ellipse([0,0,2*R*3-1,2*R*3-1],fill=255); por.putalpha(mk.resize((2*R,2*R),Image.LANCZOS))
        o.alpha_composite(por,(cx-R,cy-R)); d=ImageDraw.Draw(o)
        d.ellipse([cx-R-8,cy-R-8,cx+R+8,cy+R+8],outline=ORANGE+(255,),width=8)
        for j in range(36):
            th=j*np.pi/18+t*.16; d.ellipse([cx+np.cos(th)*(R+34)-5,cy+np.sin(th)*(R+34)-5,cx+np.cos(th)*(R+34)+5,cy+np.sin(th)*(R+34)+5],fill=GOLD+(230,))
        for txt,y,size,wt,col,t0 in (('Your memories.',1000,92,400,WHITE,25.2),('Reimagined.',1110,118,900,ORANGE,25.6),('Same-day delivery available',1222,44,600,WHITE,26.0)):
            q=rise(t,t0); text(o,(540,y+int(30*(1-q))),txt,size,wt,col,q,shadow=False)
        q=rise(t,26.4)
        if q:
            pill=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(pill); w=int(245*(1+.025*beat*(t>27)))
            d.rounded_rectangle([540-w,1288,540+w,1402],radius=57,fill=ORANGE+(int(255*q),)); d.text((540,1345),'DM “WEDDING”',font=font(52,900),fill=(0,0,0,int(255*q)),anchor='mm'); o=Image.alpha_composite(o,pill)
        text(o,(540,1448),'Subject to edit complexity and availability.',33,500,(205,200,196),rise(t,26.6),shadow=False)
        l=lockup(580); q=rise(t,26.8)
        l2=l.copy(); l2.putalpha(l.getchannel('A').point(lambda v:int(v*q))); o.alpha_composite(l2,(540-l.width//2,1505))
        art=np.array(o.convert('RGB')); brand=False
        if t<25.5:
            prev=painted(k-1,24.96); bg=backdrop(t,beat); garlands(bg,t,beat,1); prev=np.array(arch(bg,prev[0],60,290,t,beat).convert('RGB'))
            f=rise(t,25.0,.45); out=(prev*(1-f)+art*f).astype(np.uint8)
        else: out=art
    # whip on the fast montage cuts
    if 4.0<=t<12.0 or 17.0<=t<22.0:
        q=t-s[0]
        if q<.11 and k not in (8,): out=cv2.blur(out,(max(1,int(90*(1-q/.11))),1))
    chrome(over,brand)
    res=Image.alpha_composite(Image.fromarray(out).convert('RGBA'),over).convert('RGB')
    return np.array(res)
def context():
    X=Ctx(); X.F=load(); X.C=pickle.load(open('work/centres.pkl','rb'))
    V=__import__('json').load(open('../diyou_v8/work/track2.json'))['clap']
    src=(5.16,6.92); X.claps=[8.0+(c-4.66) for c in src]
    X.hands=[]
    for c in src:
        r=V[min(int(round((c-4.66)*FPS)),len(V)-1)]; h=[np.array(q).mean(0) for q in r['hands']]
        X.hands.append(np.mean(h,axis=0) if h else X.C['bride'][int(c*FPS)]+(0,230))
    return X
if __name__=='__main__':
    c=sys.argv[1]
    if c=='prep': prep()
    elif c=='still':
        X=context(); ims=[Image.fromarray(frame(X,int(round(float(a)*FPS)))).resize((360,640),Image.LANCZOS) for a in sys.argv[2:]]
        sheet=Image.new('RGB',(360*min(len(ims),6),640*((len(ims)+5)//6)))
        for i,im in enumerate(ims): sheet.paste(im,((i%6)*360,(i//6)*640))
        sheet.save('work/still.png')
    else:
        X=context(); out='out/DIYOU_India_Haldi_30s_V7_REVIEW.mp4'
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-i','audio/score.wav',
          '-c:v','libx264','-preset','medium','-crf','18','-maxrate','11M','-bufsize','22M','-pix_fmt','yuv420p','-af','loudnorm=I=-14:TP=-3:LRA=11,alimiter=limit=0.6:level=false',
          '-ar','48000','-c:a','aac','-b:a','224k','-t',str(DUR),'-movflags','+faststart',out],stdin=subprocess.PIPE)
        for n in range(int(DUR*FPS)):
            p.stdin.write(frame(X,n).tobytes())
            if n%100==0: print(n,flush=True)
        p.stdin.close(); assert p.wait()==0; print('done',out)
