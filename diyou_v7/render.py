import subprocess, os, sys, json
from common import *
from illo import spline, character, frame as anim_frame
from rembg import remove, new_session
R='../diyou_v5/footage'
IVORY,ORANGE,MARI,BLACK,INK=(255,244,222),(255,121,0),(255,176,20),(0,0,0),(58,14,20)
def font(s,w):
    f=ImageFont.truetype(f'{R}/Montserrat.ttf',s); f.set_variation_by_axes([w]); return f
def smooth(k): k=min(max(k,0.0),1.0); return k*k*(3-2*k)
def back(k): k=min(max(k,0.0),1.0)-1; return 1+2.7*k*k*k+1.7*k*k
MARK=Image.open(f'{R}/logo_white.png'); MARK=MARK.crop((0,0,int(MARK.height*0.985),MARK.height)); MARK=MARK.resize((74,round(MARK.height*74/MARK.width)),Image.LANCZOS)
def pill(d,x,y,s,size,fill,col):
    f=font(size,700); w=f.getlength(s)
    d.rounded_rectangle([x,y,x+w+44,y+size+26],radius=(size+26)//2,fill=fill); d.text((x+22,y+(size+26)//2),s,font=f,fill=col,anchor='lm')
def overlay(im,label=None):
    o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o)
    pill(d,56,186,'Editing demo • Licensed stock footage',30,(0,0,0,190),(255,255,255,255))
    o.alpha_composite(MARK,(W-74-60,180))
    if label: pill(d,56,268,label,34,IVORY+(245,) if label=='Original' else ORANGE+(255,),(0,0,0,255))
    return Image.alpha_composite(im.convert('RGBA'),o).convert('RGB')
def marigold(d,c,r,spin=0,a=255):
    d.ellipse([c[0]-r*.86,c[1]-r*.86,c[0]+r*.86,c[1]+r*.86],fill=(214,104,4,a),outline=(90,30,0,a),width=2)
    for rr,n,col in ((0.68,11,(255,160,8)),(0.44,8,(255,200,40)),(0.18,5,(255,226,96))):
        for k in range(n):
            t=spin+k*2*np.pi/n+rr*5; x,y=c[0]+np.cos(t)*r*rr,c[1]+np.sin(t)*r*rr; q=r*0.28
            d.ellipse([x-q,y-q,x+q,y+q],fill=col+(a,)); d.arc([x-q,y-q,x+q,y+q],np.degrees(t)-80,np.degrees(t)+80,fill=(190,88,4,a),width=2)
def star(d,c,r,a=255):
    pts=[(c[0]+np.cos(t)*(r if n%2==0 else r*0.14),c[1]+np.sin(t)*(r if n%2==0 else r*0.14)) for n,t in enumerate(np.linspace(0,2*np.pi,9)[:-1]-np.pi/2)]
    d.polygon(pts,fill=(255,252,230,a))

# ---- tracked graphics ----
TR=json.load(open('work/track.json'))
SESSION=new_session('u2net_human_seg')
def series(name,manual):
    """per-frame hand anchor and face circle in source pixels"""
    k=np.array(manual,float); f=np.arange(25); guess=np.stack([np.interp(f,k[:,0],k[:,1]),np.interp(f,k[:,0],k[:,2])],1)
    hand=np.full((25,2),np.nan); face=np.full((25,3),np.nan)
    for i,row in enumerate(TR[name]):
        best=None
        for h in row['hands']:
            h=np.array(h); p=h[[5,9,13]].mean(0); d=np.linalg.norm(p-guess[i])
            if d<170 and (best is None or d<best[0]): best=(d,p)
        if best: hand[i]=best[1]
        if row['face']:
            P=np.array(row['face']); c=(P.min(0)+P.max(0))/2; face[i]=(*c,(P.max(0)-P.min(0)).max()/2)
    for arr,fallback in ((hand,guess),(face,None)):
        for j in range(arr.shape[1]):
            ok=~np.isnan(arr[:,j]); arr[:,j]=np.interp(f,f[ok],arr[ok,j]) if ok.sum()>2 else fallback[:,j]
    pad=np.pad(hand,((2,2),(0,0)),'edge'); hand=np.stack([np.convolve(pad[:,j],[1/9,2/9,3/9,2/9,1/9],'valid') for j in range(2)],1)
    return hand,face
def graphics(base,pts,i,face,glints=()):
    """older flowers pass behind the people, the newest sits at the hand; nothing may enter the face circle"""
    matte=remove(base,session=SESSION,only_mask=True,post_process_mask=True).filter(ImageFilter.GaussianBlur(1.2))
    behind=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(behind)
    hist=np.array(pts[max(i-16,0):i+1])
    if len(hist)>2:
        P=spline(hist,8,closed=False)
        for wd,col in ((26,(255,150,10,110)),(9,(255,238,170,235))): d.line([tuple(p) for p in P],fill=col,width=wd,joint='curve')
        for k in range(len(hist)-1,-1,-2):
            age=(len(hist)-1-k)/16; j=np.array((np.sin(k*2.1)*46,np.cos(k*1.7)*46))*(0.4+age)
            marigold(d,hist[k]+j,52*(1-age*0.55),spin=i*0.15+k)
        rng=np.random.default_rng(i//2)
        for _ in range(9):
            q=P[rng.integers(len(P))]+rng.uniform(-80,80,2); star(d,q,rng.uniform(8,20),200)
    front=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(front)
    marigold(d,np.array(pts[i])+(-46,-34),30,spin=i*0.3); marigold(d,np.array(pts[i])+(34,42),21,spin=-i*0.3)
    for at,p in glints:
        k=(i-at)/7
        if 0<=k<1:
            a=int(255*(1-k*0.7)); star(d,p,170*np.sin(np.pi*min(k+0.22,1)),a)
            for q in range(10):
                t=q*0.628; v=np.array((np.cos(t),np.sin(t))); d.line([tuple(np.array(p)+v*(70+190*k)),tuple(np.array(p)+v*(120+230*k))],fill=(255,230,150,a),width=8)
    inv=Image.eval(matte,lambda v:255-v)
    behind.putalpha(Image.composite(behind.getchannel('A'),Image.new('L',(W,H),0),inv))
    safe=Image.new('L',(W,H),255); x,y,r=face; ImageDraw.Draw(safe).ellipse([x-r*1.25,y-r*1.45,x+r*1.25,y+r*1.3],fill=0)
    safe=safe.filter(ImageFilter.GaussianBlur(6))
    out=base.convert('RGBA')
    for layer in (behind,front):
        layer.putalpha(Image.fromarray((np.array(layer.getchannel('A'),np.uint16)*np.array(safe,np.uint16)//255).astype(np.uint8))); out.alpha_composite(layer)
    return out.convert('RGB')

# ---- poster freeze ----
def yatra(s): return ImageFont.truetype('assets/Yatra.ttf',s)
def word(text,size):
    """festive display lettering: extruded maroon, ivory keyline, marigold-to-saffron face with dotted inlay"""
    f=yatra(size); l,t,r,b=f.getbbox(text,stroke_width=18); w,h=r-l+60,b-t+70
    def mask(sw,dx=0,dy=0):
        m=Image.new('L',(w,h),0); ImageDraw.Draw(m).text((30-l+dx,25-t+dy),text,font=f,fill=255,stroke_width=sw,stroke_fill=255); return m
    im=Image.new('RGBA',(w,h),(0,0,0,0))
    def fill(m,col): im.paste(Image.new('RGB',(w,h),col),(0,0),m)
    for k in range(20,0,-2): fill(mask(15,k*0.6,k),(52,4,16))
    fill(mask(16),(98,8,30)); fill(mask(10),IVORY); fill(mask(4),(110,10,32))
    y=np.linspace(0,1,h)[:,None,None]; top=np.array((255,222,70)); mid=np.array((255,158,8)); bot=np.array((240,92,0))
    g=np.where(y<0.55,top+(mid-top)*(y/0.55),mid+(bot-mid)*((y-0.55)/0.45))
    face=mask(0); im.paste(Image.fromarray(np.broadcast_to(g,(h,w,3)).astype(np.uint8)),(0,0),face)
    dots=Image.new('L',(w,h),0); d=ImageDraw.Draw(dots)
    for yy in range(8,h,26):
        for xx in range(8+(yy//26%2)*13,w,26): d.ellipse([xx-3,yy-3,xx+3,yy+3],fill=170)
    inner=face.filter(ImageFilter.MinFilter(9))
    fill(Image.composite(dots,Image.new('L',(w,h),0),inner),(255,246,200))
    return im
HALDI=word('HALDI',318); HAI=word('HAI!',292)
def toran(d,y,prog,sway):
    for seg in range(5):
        x0=seg*230-40; pts=[(x0+230*t,y+70*np.sin(np.pi*t)) for t in np.linspace(0,1,9)]
        for j,(x,yy) in enumerate(pts[:-1]):
            if (seg*8+j)/40<prog: marigold(d,(x,yy),30 if j%2 else 36,spin=j+seg)
        if seg*0.2<prog:
            for k in range(1,4):
                yy=y+k*40; x=x0+np.sin(sway+seg+k*.4)*k*5; marigold(d,(x,yy),25-k*3,spin=k)
            d.polygon([(x0+115-22,y+92),(x0+115+22,y+92),(x0+115,y+160)],fill=(52,120,44,255),outline=(20,60,20,255))
            d.line([(x0+115,y+92),(x0+115,y+148)],fill=(150,190,90,255),width=3)
def place(im,sprite,cx,cy,scale,angle):
    if scale<=0.02: return
    s=sprite.resize((max(int(sprite.width*scale),1),max(int(sprite.height*scale),1)),Image.LANCZOS).rotate(angle,resample=Image.BICUBIC,expand=True)
    im.alpha_composite(s,(int(cx-s.width/2),int(cy-s.height/2)))
def dancer():
    fr=read(F,1)[0]; pose=crop(fr,POSE); m=Image.open('work/mask.png').convert('L'); d=ImageDraw.Draw(m)
    d.polygon([(0,1185),(55,1205),(250,1305),(335,1335),(300,1500),(285,1700),(420,1920),(0,1920)],fill=0)
    m=m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.2))
    cut=pose.convert('RGBA'); cut.putalpha(m)
    edge=m.filter(ImageFilter.MaxFilter(21)).filter(ImageFilter.GaussianBlur(1))
    st=Image.new('RGBA',(W,H),IVORY+(0,)); st.putalpha(edge)
    return pose,cut,st
def freeze_frame(i,pose,cut,sticker,base):
    out_=smooth((i-33)/9)                        # poster clears, she settles back to the true pose
    dy=int(385*back(i/7)*(1-out_)); im=base.copy(); d=ImageDraw.Draw(im,'RGBA')
    rays=Image.new('RGBA',(W,H),(0,0,0,0)); rd=ImageDraw.Draw(rays)
    for k in range(18):
        a=k*np.pi/9+i*0.006; rd.polygon([(540,900),(540+1900*np.cos(a-0.07),900+1900*np.sin(a-0.07)),(540+1900*np.cos(a+0.07),900+1900*np.sin(a+0.07))],fill=(255,166,40,int(52*(1-out_))))
    im.alpha_composite(rays)
    lay=Image.new('RGBA',(W,H),(0,0,0,0))
    toran(ImageDraw.Draw(lay),250,i/9,i*0.12)
    place(lay,HALDI,540,458,0.92*back((i-1)/7)*(1+0.012*np.sin(i*0.25)),2.5)
    place(lay,HAI,408,688,0.86*back((i-6)/7),-4)
    ld=ImageDraw.Draw(lay)
    for k,(x,y,r) in enumerate(((905,720,40),(975,800,24),(866,812,18),(75,690,26))):
        if i>9+k: marigold(ld,(x,y),r*back((i-9-k)/6),spin=i*0.05+k)
    if out_>0: lay.putalpha(lay.getchannel('A').point(lambda v:int(v*(1-out_))))
    im.alpha_composite(lay)
    rng=np.random.default_rng(4)
    for x,y,s,ph in rng.uniform(0,1,(46,4)):
        if x<0.14 or x>0.86: marigold(d,(x*W,(y*H+i*(2+4*s))%H),14+22*s,spin=ph*6+i*0.04,a=int(255*(1-out_)))
    if out_<0.85: im.alpha_composite(sticker,(0,dy))
    im.alpha_composite(cut,(0,dy))
    if i<3: im=Image.blend(im,Image.new('RGBA',(W,H),IVORY+(255,)),[0.75,0.4,0.15][i])
    return im.convert('RGB')

def circle(c,r):
    m=Image.new('L',(W,H),0); ImageDraw.Draw(m).ellipse([c[0]-r,c[1]-r,c[0]+r,c[1]+r],fill=255); return m
def ring(im,c,r):
    d=ImageDraw.Draw(im,'RGBA')
    d.ellipse([c[0]-r,c[1]-r,c[0]+r,c[1]+r],outline=(255,196,40,255),width=14)
    for k in range(int(r/22)):
        a=k/int(r/22)*2*np.pi; p=(c[0]+np.cos(a)*r,c[1]+np.sin(a)*r)
        if -50<p[0]<W+50 and -50<p[1]<H+50: marigold(d,p,26,spin=a)
def inked(photo,lines,alpha):
    o=photo.convert('RGBA'); a=lines.getchannel('A')
    glow=Image.new('RGBA',(W,H),(255,238,190,0)); glow.putalpha(a.filter(ImageFilter.MaxFilter(5)).point(lambda v:int(v*alpha*0.85))); o.alpha_composite(glow)
    l=Image.new('RGBA',(W,H),INK+(0,)); l.putalpha(a.point(lambda v:int(v*alpha))); o.alpha_composite(l)
    return o.convert('RGB')

def build(preview=None):
    silent='work/silent.mp4'; n=[0]
    if preview is None:
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
            '-c:v','libx264','-preset','slow','-crf','16','-pix_fmt','yuv420p','-profile:v','high',silent],stdin=subprocess.PIPE)
    def put(im,label=None):
        out=overlay(im,label)
        if preview is None: p.stdin.write(out.tobytes())
        else: out.resize((540,960),Image.LANCZOS).save(f'work/pv/{n[0]:03d}.png')
        n[0]+=1
    A=7.80
    for fr in read(A,50,False):                                       # 0-2 original
        bg=crop(fr,(960,540,1080)).resize((135,240)).filter(ImageFilter.GaussianBlur(5)).resize((W,H),Image.BICUBIC)
        bg=Image.blend(bg,Image.new('RGB',(W,H),BLACK),0.55); bg.paste(fr.resize((W,608),Image.LANCZOS),(0,656)); put(bg,'Original')
    for i,fr in enumerate(read(A,50)):                                 # 2-4 DIYOU edit
        punch=1+0.07*(1-smooth(i/6))
        put(crop(fr,(POSE[0],POSE[1]+8*(1-i/50),POSE[2]*punch*(1-0.03*i/50))),'DIYOU edit')
    # 4-5 claps
    hand,face=series('clap',[(0,849,807),(7,849,805),(13,860,732),(19,797,660),(24,765,606)]); pts=[]; fr_=read(5.60,25)
    for i,fr in enumerate(fr_):
        box=(850-12*i/24,660,880); cx,cy,h=box; w=h*W/H; x0=min(max(cx-w/2,0),1920-w); y0=min(max(cy-h/2,0),1080-h); z=H/h
        pts.append(((hand[i][0]-x0)*z,(hand[i][1]-y0)*z)); f=((face[i][0]-x0)*z,(face[i][1]-y0)*z,face[i][2]*z)
        put(graphics(crop(fr,box),pts,i,f,glints=[(k,pts[k]) for k in (0,12) if k<=i]))
    # 5-6 turn, frame opens to the second dancer
    hand,face=series('turn',[(0,618,409),(6,622,449),(12,643,501),(18,660,596),(24,670,585)]); pts=[]
    for i,fr in enumerate(read(23.20,25)):
        k=smooth((i-3)/12)
        a=np.array((580,80,1120,1040),float); b=np.array((80,0,1330,1080),float)
        x0,y0,x1,y1=a+(b-a)*k; vh=int(round(H+(W*1080/1250-H)*k)); vy=(H-vh)//2; z=W/(x1-x0)
        bg=crop(fr,(700,540,1080)).resize((135,240)).filter(ImageFilter.GaussianBlur(4)).resize((W,H),Image.BICUBIC)
        im=Image.blend(bg,Image.new('RGB',(W,H),(120,18,10)),0.45); im.paste(fr.resize((W,vh),Image.LANCZOS,box=(x0,y0,x1,y1)),(0,vy))
        pts.append(((hand[i][0]-x0)*z,(hand[i][1]-y0)*vh/(y1-y0)+vy)); f=((face[i][0]-x0)*z,(face[i][1]-y0)*vh/(y1-y0)+vy,face[i][2]*z)
        im=graphics(im,pts,i,f)
        if vy>30:
            d=ImageDraw.Draw(im,'RGBA')
            for y in (vy,vy+vh):
                for x in range(10,1100,70): marigold(d,(x,y+(x//70%2)*14),38,spin=x+i*0.05)
        put(im)
    # 6-8 poster freeze, then her outlines draw themselves over the photograph
    pose,cut,sticker=dancer()
    base=Image.blend(pose.filter(ImageFilter.GaussianBlur(30)),Image.new('RGB',(W,H),(150,16,22)),0.74).convert('RGBA')
    lines=character(0,1); photo=None
    for i in range(50):
        im=freeze_frame(i,pose,cut,sticker,base)
        if i==49: photo=im
        if i>=40:
            k=(i-39)/10; m=circle((330,520),int(120+1900*smooth(k)))
            im=Image.composite(inked(im,lines,min(1,k*1.6)),im,m)
        put(im)
    lined=inked(photo,lines,1.0)
    # 8-11 animation: u=0 and u=3 are the live pose
    cache=None
    for i in range(75):
        u=min(i/24,3.0)
        imp={25:1,26:2,50:1,51:2}.get(i,0)
        if i>=72:                                                      # drawing hands back to the photograph
            k=[0.3,0.58,0.82][i-72]; r=int(1750*(1-k)); drawn=anim_frame(3.0)
            im=Image.composite(drawn,inked(pose,lines,1.0),circle((720,760),r)); ring(im,(720,760),r); put(im); continue
        if imp or i%2==0 or i in (27,52) or cache is None: cache=anim_frame(u,imp)
        im=cache
        if i<9:                                                        # colour floods out from the raised hand
            r=int(60+2100*smooth((i+1)/9.5)); im=Image.composite(cache,lined,circle((340,520),r)); ring(im,(340,520),r)
        put(im)
    for i,fr in enumerate(read(F,25)):                                 # 11-12 live smile
        im=crop(fr,(POSE[0],POSE[1],POSE[2]*(1-0.025*i/25)))
        if i<4: im=inked(im,lines,[0.85,0.55,0.3,0.12][i])
        put(im)
    assert n[0]==300,n
    if preview is not None: return
    p.stdin.close(); assert p.wait()==0
    subprocess.run(['python3','score.py'],check=True)
    subprocess.run(['ffmpeg','-y','-v','error','-i',silent,'-i','audio/score.wav','-c:v','copy','-af','loudnorm=I=-14:TP=-2:LRA=11,alimiter=limit=0.75:level=false',
        '-ar','48000','-c:a','aac','-b:a','256k','-shortest','-movflags','+faststart','out/DIYOU_India_proof_V5r2_12s.mp4'],check=True)
    os.remove(silent)
os.makedirs('work/pv',exist_ok=True)
build(preview=True if 'preview' in sys.argv else None)
