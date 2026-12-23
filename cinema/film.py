"""Cinematic wedding edit of one continuous take. python3 film.py prep | score | v | h [still seconds...]"""
import sys, subprocess, pickle, wave, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
SRC='../diyou_v5/footage/wedding.mp4'; FONT='../diyou_v5/footage/Montserrat.ttf'
FPS=25; SR=48000; BEAT=0.625; BAR=4*BEAT; DUR=30.0; ORANGE=(255,121,0)
# name, bars, source start s, speed, subject, vertical crop height (start,end), landscape crop width (start,end), blur
SHOTS=[('bride_open',1,7.6,.40,'bride',(820,730),(1150,1000),1),
 ('man_open',1,9.4,.40,'man',(760,720),(1100,1000),1),
 ('friends',1,16.0,.45,'friend',(720,780),(1000,1100),1),
 ('bride_look',1,25.0,.35,'bride',(880,800),(1320,1180),1),
 ('drop_wide',1,0.2,1.0,'group',(1080,1000),(1920,1760),0),
 ('bride_mid',1,11.4,.50,'bride',(940,840),(1350,1200),1),
 ('man_hit',.5,20.2,1.0,'man',(720,760),(1000,1060),1),
 ('friend_hit',.5,28.6,1.0,'friend',(760,720),(1060,980),1),
 ('bride_close',1,14.4,.35,'bride',(730,720),(980,960),1),
 ('wide_two',1,29.4,1.0,'group',(960,1080),(1700,1900),0),
 ('turn',1,22.6,.40,'bride',(900,780),(1280,1100),1),
 ('end',2,30.6,.35,'group',(1000,1080),(1760,1920),0)]
def shots():
    t=0
    for s in SHOTS:
        d=s[1]*BAR; yield t,d,s; t+=d
def load():
    p=subprocess.Popen(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
    n=1920*1080*3; out=[]
    while True:
        b=p.stdout.read(n)
        if len(b)<n: return out
        out.append(cv2.imencode('.jpg',np.frombuffer(b,np.uint8).reshape(1080,1920,3),[1,96])[1])
def used(s,d): a=int(s[2]*FPS); return range(a,int((s[2]+d*s[3])*FPS)+2)
def prep():
    import mediapipe as mp, onnxruntime as ort
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    F=load()
    det=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path='../diyou_v8/assets/face_landmarker.task'),num_faces=1,min_face_detection_confidence=0.3))
    net=ort.InferenceSession('/root/.rembg/models/u2net_human_seg/u2net_human_seg.onnx',providers=['CPUExecutionProvider'])
    boxes={'bride':(600,100,1150,700),'man':(0,100,550,700),'friend':(1150,100,1700,700)}
    default={'bride':(880,340),'man':(230,350),'friend':(1420,350),'group':(960,480),'smoke':(1050,330)}
    C=[]; M={}
    for t,d,s in shots():
        idx=used(s,d); sub=s[4]; pts=[]
        for i in idx:
            c=None
            if sub in boxes:
                x0,y0,x1,y1=boxes[sub]; crop=cv2.cvtColor(cv2.imdecode(F[i],1)[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
                r=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.resize(crop,None,fx=2,fy=2))))
                if r.face_landmarks:
                    P=np.array([(x0+l.x*(x1-x0),y0+l.y*(y1-y0)) for l in r.face_landmarks[0]]); c=(P.min(0)+P.max(0))/2
            pts.append(c)
        good=[k for k,c in enumerate(pts) if c is not None]
        if good: P=np.stack([np.interp(range(len(pts)),good,[pts[k][a] for k in good]) for a in (0,1)],1)
        else: P=np.tile(default[sub],(len(pts),1)).astype(float)
        P=np.stack([np.convolve(np.pad(P[:,a],12,'edge'),np.ones(25)/25,'valid') for a in (0,1)],1)
        C.append(P); print(s[0],'faces',len(good),'/',len(pts),P.mean(0).astype(int),flush=True)
        if s[7]:
            for i in idx:
                if i in M: continue
                x=cv2.resize(cv2.imdecode(F[i],1),(320,320))[:,:,::-1].astype(np.float32)/255
                x=((x/max(x.max(),1e-6))-[0.485,0.456,0.406])/[0.229,0.224,0.225]
                y=net.run(None,{net.get_inputs()[0].name:x.transpose(2,0,1)[None].astype(np.float32)})[0][0,0]
                y=(y-y.min())/(y.max()-y.min()+1e-6)
                M[i]=cv2.resize((y*255).astype(np.uint8),(480,270))
    pickle.dump((C,M),open('work/prep.pkl','wb'))
# ---------------- picture ----------------
dis=None
def interp(F,x,cache):
    """frame at fractional source index x, using two-way optical flow"""
    i=int(x); a=x-i
    def get(k):
        if ('f',k) not in cache: cache[('f',k)]=cv2.imdecode(F[k],1)
        return cache[('f',k)]
    A=get(i)
    if a<0.02: return A.astype(np.float32)
    B=get(i+1)
    if ('o',i) not in cache:
        g=[cv2.cvtColor(cv2.resize(z,(960,540)),cv2.COLOR_BGR2GRAY) for z in (A,B)]
        d=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        cache[('o',i)]=tuple(cv2.resize(d.calc(p,q,None),(1920,1080))*2 for p,q in (g,g[::-1]))
    f,b=cache[('o',i)]; yy,xx=np.mgrid[0:1080,0:1920].astype(np.float32)
    w0=cv2.remap(A,xx-a*f[...,0],yy-a*f[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
    w1=cv2.remap(B,xx-(1-a)*b[...,0],yy-(1-a)*b[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
    return w0.astype(np.float32)*(1-a)+w1.astype(np.float32)*a
def grade(x):
    """warm highlights, teal shadows, calmer yellow, filmic curve"""
    x=x/255.0; lum=(x*[0.11,0.59,0.30]).sum(2,keepdims=True).astype(np.float32)
    x=lum+(x-lum)*0.90
    x=np.clip((x-0.5)*1.10+0.5,0,1); x=x*x*(3-2*x)*0.45+x*0.55
    sh=np.clip(1-lum*1.8,0,1); hi=np.clip((lum-0.45)*1.8,0,1)
    x=x+sh*np.array([0.055,0.022,-0.035],np.float32)+hi*np.array([-0.035,0.004,0.028],np.float32)
    return np.clip(0.018+x*0.975,0,1).astype(np.float32)
def font(s,w):
    f=ImageFont.truetype(FONT,s); f.set_variation_by_axes([w]); return f
def overlay(W,H,fmt,t):
    o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o); v=fmt=='v'
    def tx(xy,s,size,a=1.0,w=800,fill=(255,255,255),anchor='mm'):
        if a<=0: return
        d.text((xy[0]+2,xy[1]+3),s,font=font(size,w),fill=(0,0,0,int(150*a)),anchor=anchor)
        d.text(xy,s,font=font(size,w),fill=fill+(int(255*a),),anchor=anchor)
    fade=lambda t0,t1,r=.45: float(np.clip(min((t-t0)/r,(t1-t)/r),0,1))
    ly=200 if v else 69; lx=64 if v else 70
    tx((lx,ly),'Editing demo • Stock footage',27 if v else 26,1,600,anchor='lm')
    tx((W-lx,ly),'DIYOU Growth',31 if v else 30,1,800,anchor='rm'); d.rectangle([W-lx-190,ly+24,W-lx,ly+28],fill=ORANGE+(255,))
    cx=W//2
    tx((cx,1390 if v else 820),'T H E   H A L D I',44 if v else 46,fade(.6,4.8),500)
    tx((cx,1390 if v else 820),'A  W E D D I N G   F I L M',32 if v else 30,fade(5.4,9.6),500)
    if t>=25:
        a=float(np.clip((t-25.2)/.8,0,1))
        g=np.zeros((H,W,4),np.uint8); g[...,3]=(np.clip((np.arange(H)/H-.35)/.45,0,1)*190*a).astype(np.uint8)[:,None]
        o=Image.alpha_composite(Image.fromarray(g),o); d=ImageDraw.Draw(o)
        y=1200 if v else 545
        tx((cx,y),'Your day,',96 if v else 84,a,300); tx((cx,y+(115 if v else 100)),'cut like a film.',96 if v else 84,float(np.clip((t-25.9)/.8,0,1)),800)
        b=float(np.clip((t-26.8)/.6,0,1))
        if b:
            y2=y+(230 if v else 185); d.rounded_rectangle([cx-190,y2,cx+190,y2+86],radius=43,fill=ORANGE+(int(255*b),))
            d.text((cx,y2+43),'DM  EDIT',font=font(44,900),fill=(0,0,0,int(255*b)),anchor='mm')
            tx((cx,y2+138),'Wedding Reel editing from ₹1,999' if v else 'Wedding films  •  diyougrowth.com',34,b,600)
            if v: tx((cx,y2+192),'diyougrowth.com',32,b,600)
    return o
def render(fmt,stills=()):
    W,H=(1080,1920) if fmt=='v' else (1920,1080); F=load(); C,M=pickle.load(open('work/prep.pkl','rb')); S=list(shots())
    rng=np.random.default_rng(3); grain=[cv2.resize(rng.standard_normal((H//2,W//2)).astype(np.float32),(W,H))[...,None] for _ in range(7)]
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    vig=(1-0.42*np.clip(((xx/W-.5)/.62)**2+((yy/H-.48)/.62)**2-0.12,0,1))[...,None].astype(np.float32)
    leak=np.clip(1-np.hypot((xx-W*.92)/(W*.9),(yy-H*.12)/(H*.6)),0,1)[...,None]**2*np.array([0.05,0.38,0.95],np.float32)
    cache={}; name=f"out/DIYOU_wedding_cinematic_{'reel_9x16' if fmt=='v' else 'film_16x9'}.mp4"
    frames=[int(s*FPS) for s in stills] or range(int(DUR*FPS))
    if not stills:
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-i','work/mix.wav',
          '-c:v','libx264','-preset','medium','-crf','19','-pix_fmt','yuv420p','-af','loudnorm=I=-14:TP=-3:LRA=11,alimiter=limit=0.6:level=false',
          '-ar','48000','-c:a','aac','-b:a','224k','-shortest','-movflags','+faststart',name],stdin=subprocess.PIPE)
    last=-1; shown=[]
    for n in frames:
        t=n/FPS; k=max(i for i,(t0,_,_) in enumerate(S) if t>=t0-1e-6); t0,d,s=S[k]; u=(t-t0)/d
        if k!=last: cache={}; last=k
        x=(s[2]+(t-t0)*s[3])*FPS; i=int(x); first=used(s,d)[0]
        im=interp(F,x,cache)
        for key in [q for q in cache if q[1]<i]: del cache[key]
        if s[7]:
            a=x-i; m=(M[i]*(1-a)+M.get(i+1,M[i])*a)/255.0
            m=cv2.resize(m.astype(np.float32),(1920,1080))
            fx,fy_=C[k][min(i-first,len(C[k])-1)]; keep=np.zeros((1080,1920),np.float32)
            cv2.ellipse(keep,(int(fx),int(fy_)),(150,185),0,0,360,1,-1); cv2.ellipse(keep,(int(fx),int(fy_)+420),(250,340),0,0,360,1,-1)
            if s[4]=='friend': cv2.ellipse(keep,(int(fx)+230,int(fy_)+300),(190,480),0,0,360,1,-1)
            m=np.maximum(m,cv2.GaussianBlur(keep,(0,0),25))
            m=cv2.GaussianBlur(m,(0,0),5)[...,None]
            soft=cv2.resize(cv2.GaussianBlur(cv2.resize(im,(480,270)),(0,0),2.1),(1920,1080))
            im=im*m+soft*(1-m)
        cx,cy=C[k][min(i-first,len(C[k])-1)]; e=u*u*(3-2*u)
        if fmt=='v':
            ch=s[5][0]+(s[5][1]-s[5][0])*e; cw=ch*W/H
        else:
            cw=s[6][0]+(s[6][1]-s[6][0])*e; ch=cw*H/W
        fy={'group':.40,'smoke':.5}.get(s[4],.34 if fmt=='v' else .40)
        x0=np.clip(cx-cw/2,0,1920-cw); y0=np.clip(cy-ch*fy,0,1080-ch)
        if s[0] in('drop_wide','man_hit','friend_hit') and t-t0<.24:                       # beat shake
            q=(1-(t-t0)/.24)*7; x0=np.clip(x0+q*np.sin(n*2.3),0,1920-cw); y0=np.clip(y0+q*np.cos(n*3.1),0,1080-ch)
        A=np.float32([[cw/W,0,x0],[0,ch/H,y0]])
        im=cv2.warpAffine(im,A,(W,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
        blur=cv2.GaussianBlur(im,(0,0),1.6); im=np.clip(im+(im-blur)*0.55,0,255)
        g=grade(im)
        hl=cv2.resize(cv2.GaussianBlur(cv2.resize(np.clip(g-0.68,0,1)*2.2,(W//4,H//4)),(0,0),7),(W,H))
        g=1-(1-g)*(1-hl*np.array([0.20,0.28,0.48],np.float32))                           # bloom and warm halation
        g*=vig; g+=grain[n%7]*0.016
        lk=max(0,1-abs(t-10)/.55)*0.9+max(0,1-abs(t-25)/.6)*0.6
        if lk>0: g=1-(1-g)*(1-leak*lk)
        if k and t-t0<.08 and t0>=10: g=g*1.14
        g*=min(1,t/.9)*(min(1,(DUR-t)/.7))
        out=(np.clip(g,0,1)*255).astype(np.uint8)
        if fmt=='h': bar=138; out[:bar]=0; out[-bar:]=0
        o=np.array(overlay(W,H,fmt,t)); al=o[...,3:]/255.0
        out=(out*(1-al)+o[...,2::-1]*al).astype(np.uint8)
        if stills: shown.append(out)
        else: p.stdin.write(out.tobytes())
    if stills:
        sm=[cv2.resize(z,(360,640) if fmt=='v' else (640,360)) for z in shown]; per=6 if fmt=='v' else 3
        while len(sm)%per: sm.append(sm[0]*0)
        cv2.imwrite(f'work/still_{fmt}.png',np.vstack([np.hstack(sm[i:i+per]) for i in range(0,len(sm),per)]))
    else:
        p.stdin.close(); assert p.wait()==0; print('done',name)
# ---------------- original score (FluidR3 GM samples, MIT) ----------------
def score():
    import mido
    N=int(DUR*SR)
    def part(events,program=0,drum=False,gain=1.0):
        mf=mido.MidiFile(ticks_per_beat=480); tr=mido.MidiTrack(); mf.tracks.append(tr); ch=9 if drum else 0
        tr_ev=[] if drum else [(0,mido.Message('program_change',channel=ch,program=program))]
        for s,l,k,v in events:
            tr_ev+=[(int(s/BEAT*480),mido.Message('note_on',channel=ch,note=k,velocity=v)),(int((s+l)/BEAT*480),mido.Message('note_off',channel=ch,note=k))]
        tr_ev.sort(key=lambda e:e[0]); last=0
        for k,m in tr_ev: m.time=k-last; last=k; tr.append(m)
        tr.insert(0,mido.MetaMessage('set_tempo',tempo=int(BEAT*1e6)))
        mf.save('work/p.mid'); subprocess.run(['fluidsynth','-ni','-q','-g','0.7','-r',str(SR),'-F','work/p.wav','/usr/share/sounds/sf2/FluidR3_GM.sf2','work/p.mid'],check=True,stdout=subprocess.DEVNULL)
        with wave.open('work/p.wav') as w: x=np.frombuffer(w.readframes(w.getnframes()),'<i2').reshape(-1,2)/32768
        y=np.zeros((N,2)); l=min(N,len(x)); y[:l]=x[:l]
        return y/max(np.abs(y).max(),1e-6)*gain
    chords=[(38,[50,57,62,65]),(34,[50,53,58,62]),(41,[48,53,57,65]),(36,[48,52,55,64])]   # Dm Bb F C
    pad=[]; low=[]; arp=[]; brass=[]
    for b in range(12):
        r,c=chords[b%4]; t=b*BAR
        pad+=[(t,BAR,k,52 if b<4 else 78) for k in c]; low+=[(t,BAR,r,70 if b<4 else 100)]
        if b<4 or b>=10: arp+=[(t+i*BEAT/2,BEAT,c[[0,1,2,3,2,1,2,3][i]]+12,58) for i in range(8)]
        else: brass+=[(t,BEAT*1.5,c[2]+12,100),(t+BEAT*2,BEAT*1.8,c[3]+12,106)]
    mel=[(0,3,74),(3,1,72),(4,2,74),(6,1,77),(7,1,76),(8,3,77),(11,1,76),(12,2,72),(14,2,69)]
    sit=[(BAR*0+(s)*BEAT,l*BEAT,k,82) for s,l,k in mel]
    for o in (4,8):
        sit+=[(o*BAR+s*BEAT/2,l*BEAT/2,k,104) for s,l,k in [(0,1,74),(1,1,77),(2,2,81),(4,1,79),(5,1,77),(6,2,74),(8,1,74),(9,1,77),(10,2,82),(12,2,81),(14,2,77),(16,1,72),(17,1,77),(18,2,81),(20,2,84),(22,2,81),(24,1,79),(25,1,76),(26,2,79),(28,4,72)]]
    mix=part(pad,48,gain=.34)+part(low,43,gain=.30)+part(arp,46,gain=.24)+part(sit,104,gain=.30)+part(brass,61,gain=.20)
    dr=[]
    for b in range(4,10):
        t=b*BAR
        for i,v in [(0,127),(1.5,90),(2,115),(3,100),(3.5,95)]: dr.append((t+i*BEAT,.2,36,v))
        dr+=[(t+i*BEAT,.1,45 if i%1 else 41,95) for i in (.75,1,2.5,2.75,3.25)]
        dr+=[(t+i*BEAT/2,.05,42,48+20*(i%2==0)) for i in range(8)]+[(t+BEAT,.2,39,88),(t+3*BEAT,.2,39,96)]
    dr+=[(10,1.5,49,115),(20,1,49,95),(25,3,49,108),(25,.3,36,127)]
    mix+=part(dr,drum=True,gain=.55)
    mix+=part([(10,2,38,127),(12.5,1,38,100),(15,2,38,120),(20,2,38,115),(22.5,1,38,105),(25,4,26,127)],116,gain=.40)
    mix+=part([(t,BAR/2,60,110) for t in (8.6,23.7)],119,gain=.22)
    mix+=part([(9.0+i*.125,.1,38,50+i*9) for i in range(8)],drum=True,gain=.3)
    for t in (10.0,25.0):                                                   # sub impact
        n=int(1.4*SR); s=np.sin(2*np.pi*np.cumsum(np.linspace(62,32,n))/SR)*np.exp(-np.linspace(0,4,n))*.5
        i=int(t*SR); mix[i:i+n]+=s[:,None]
    mix*=np.clip((DUR-np.arange(N)/SR)/1.2,0,1)[:,None]
    mix=np.tanh(mix*1.15)*.85
    with wave.open('work/mix.wav','wb') as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype('<i2').tobytes())
if __name__=='__main__':
    c=sys.argv[1]
    if c=='prep': prep()
    elif c=='score': score()
    else: render(c,[float(a) for a in sys.argv[2:]])
