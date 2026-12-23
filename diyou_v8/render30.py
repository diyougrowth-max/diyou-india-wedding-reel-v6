import subprocess, os, sys, json
from common import *
from illo import spline, character, hand_tip, frame as anim_frame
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
TR=json.load(open('work/track2.json'))
SESSION=new_session('u2net_human_seg')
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
    safe=Image.new('L',(W,H),255)
    for x,y,r in face: ImageDraw.Draw(safe).ellipse([x-r*1.25,y-r*1.45,x+r*1.25,y+r*1.3],fill=0)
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
    out_=smooth((i-44)/5)                        # poster clears, she settles back to the true pose
    dy=int(420*back(i/7)*(1-out_)); im=base.copy(); d=ImageDraw.Draw(im,'RGBA')
    rays=Image.new('RGBA',(W,H),(0,0,0,0)); rd=ImageDraw.Draw(rays)
    for k in range(18):
        a=k*np.pi/9+i*0.006; rd.polygon([(540,900),(540+1900*np.cos(a-0.07),900+1900*np.sin(a-0.07)),(540+1900*np.cos(a+0.07),900+1900*np.sin(a+0.07))],fill=(255,166,40,int(52*(1-out_))))
    im.alpha_composite(rays)
    lay=Image.new('RGBA',(W,H),(0,0,0,0))
    toran(ImageDraw.Draw(lay),305,i/9,i*0.12)
    place(lay,HALDI,540,505,0.92*back((i-1)/7)*(1+0.012*np.sin(i*0.25)),2.5)
    place(lay,HAI,408,735,0.86*back((i-11)/6),-4)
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

# ================= the 30-second master =================
OUT='out/DIYOU_India_Haldi_30s_V6_REVIEW.mp4'
def overlay(im,label=None):                      # disclosure left, approved-logo-pending text mark right
    o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o)
    pill(d,56,186,'Editing demo • Stock footage',30,(0,0,0,205),(255,255,255,255))
    f=font(31,800); w=f.getlength('DIYOU Growth'); x1=W-64
    d.rounded_rectangle([x1-w-40,184,x1,244],radius=14,fill=(0,0,0,235)); d.text((x1-20-w,214),'DIYOU Growth',font=f,fill=(255,255,255,255),anchor='lm')
    d.rectangle([x1-w-20,235,x1-20,239],fill=ORANGE+(255,))
    if label: pill(d,56,268,label,34,IVORY+(245,) if label=='Original' else ORANGE+(255,),(0,0,0,255))
    return Image.alpha_composite(im.convert('RGBA'),o).convert('RGB')
def cbox(box):                                   # clamped source rectangle for a 9:16 crop
    cx,cy,h=box; w=h*W/H; x=min(max(cx-w/2,0),1920-w); y=min(max(cy-h/2,0),1080-h); return x,y,H/h
def smoothseq(a,k=4):
    a=np.array(a,float); pad=np.pad(a,((k,k),(0,0)),'edge'); w=np.bartlett(2*k+3)[1:-1]; w/=w.sum()
    return np.stack([np.convolve(pad[:,j],w,'valid') for j in range(a.shape[1])],1)
def tracked(name,n,guess):
    """bride's working hand and both nearby faces per frame, gaps filled and smoothed"""
    g=np.array(guess,float); f=np.arange(n); gs=np.stack([np.interp(f,g[:,0],g[:,1]),np.interp(f,g[:,0],g[:,2])],1)
    hand=np.full((n,2),np.nan); faces=[np.full((n,3),np.nan) for _ in range(3)]
    for i,row in enumerate(TR[name][:n]):
        best=None
        for h in row['hands']:
            h=np.array(h); p=h[[5,9,13]].mean(0); d=np.linalg.norm(p-gs[i])
            if d<190 and (best is None or d<best[0]): best=(d,p)
        if best: hand[i]=best[1]
        for k,fc in enumerate(row['faces']):
            if fc: faces[k][i]=fc
    for arr,fb in [(hand,gs)]+[(a,None) for a in faces]:
        ok=~np.isnan(arr[:,0])
        for j in range(arr.shape[1]):
            if ok.sum()>2: arr[:,j]=np.interp(f,f[ok],arr[ok,j])
            elif fb is not None: arr[:,j]=fb[:,j]
    return smoothseq(hand,2),[smoothseq(a,2) for a in faces if not np.isnan(a).any()]
def mapf(faces,i,x0,y0,zx,zy=None,vy=0): return [((a[i][0]-x0)*zx,(a[i][1]-y0)*(zy or zx)+vy,a[i][2]*zx) for a in faces]
def shade(im,y0,y1,a0,a1,col=(20,2,4)):
    g=np.zeros(H); g[y0:y1]=np.linspace(a0,a1,y1-y0); g[y1:]=a1
    o=Image.new('RGBA',(W,H),col+(0,)); o.putalpha(Image.fromarray(np.repeat((g*255).astype(np.uint8)[:,None],W,1))); return Image.alpha_composite(im.convert('RGBA'),o)
def ctext(d,cx,y,s,size,weight,fill,shadow=True):
    f=font(size,weight)
    if shadow: d.text((cx+2,y+4),s,font=f,fill=(0,0,0,170),anchor='mm')
    d.text((cx,y),s,font=f,fill=fill,anchor='mm'); return f.getbbox(s)
def window(fr,x0,x1,dim=0.5,top=None):
    """a wider slice of the original frame placed in the vertical canvas over its own blur"""
    bg=crop(fr,((x0+x1)/2,540,1080)).resize((135,240)).filter(ImageFilter.GaussianBlur(4)).resize((W,H),Image.BICUBIC)
    bg=Image.blend(bg,Image.new('RGB',(W,H),(40,6,6)),dim); h=int(round(1080*W/(x1-x0))); y=(H-h)//2 if top is None else top
    bg.paste(fr.resize((W,h),Image.LANCZOS,box=(x0,0,x1,1080)),(0,y)); return bg,y,h

CLAP_START=4.66; CLAP_AT=175
CONTACTS=[round((CLAP_AT/25)+(t-CLAP_START),3) for t in (5.16,6.92)]
json.dump(CONTACTS,open('work/claps.json','w'))

def build(preview=False):
    silent='work/silent.mp4'; n=[0]
    if not preview:
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
            '-c:v','libx264','-preset','slow','-crf','17','-pix_fmt','yuv420p','-profile:v','high',silent],stdin=subprocess.PIPE)
    else: os.makedirs('work/pv',exist_ok=True)
    def put(im,label=None):
        out=overlay(im,label)
        if preview: out.resize((540,960),Image.LANCZOS).save(f'work/pv/{n[0]:03d}.png')
        else: p.stdin.write(out.tobytes())
        n[0]+=1
    # 00-03 the whole group, mid-dance
    for i,fr in enumerate(read(30.55,75)):
        k=i/74; im,y,h=window(fr,390+20*k,1600-10*k,0.55,top=690)
        o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o); a=int(255*min(1,(i+3)/6))
        for s,yy in (('Still sitting in',420),('your gallery?',535)): ctext(d,540,yy,s,104,900,IVORY+(a,))
        d.rounded_rectangle([390,615,690,627],radius=6,fill=ORANGE+(a,))
        put(Image.alpha_composite(im.convert('RGBA'),o))
    # 03-05 original, natural colour and speed
    for fr in read(7.80,50,False):
        bg=crop(fr,(960,540,1080)).resize((135,240)).filter(ImageFilter.GaussianBlur(5)).resize((W,H),Image.BICUBIC)
        bg=Image.blend(bg,Image.new('RGB',(W,H),BLACK),0.55); bg.paste(fr.resize((W,608),Image.LANCZOS),(0,656)); put(bg,'Original')
    # 05-07 the same two seconds, tracked vertical crop that keeps the whole palm
    boxes=[]
    for row in json.load(open('work/track2.json'))['raise']:
        face=row['faces'][0]; lo,hi,top=face[0]-face[2]*1.5,face[0]+face[2]*1.5,face[1]-face[2]*2
        for h in row['hands']:
            h=np.array(h)
            if h[:,1].mean()<face[1]+face[2]*1.5 and h[:,0].mean()<face[0]: lo=min(lo,h[:,0].min()-45); top=min(top,h[:,1].min()-60)
        hh=min(max((hi-lo)/0.5625,960),1080); boxes.append(((lo+hi)/2,min(600,top+hh/2),hh))
    boxes=smoothseq(boxes,6)
    for i,fr in enumerate(read(7.80,50)): put(crop(fr,tuple(boxes[i])),'DIYOU edit')
    # 07-09.36 claps: glint at real contact, short drawn trail
    hand,faces=tracked('clap',59,[(0,880,780),(13,849,807),(20,849,805),(26,860,732),(32,797,660),(37,765,606),(58,830,800)])
    hits=[int(round((c*25)-CLAP_AT)) for c in CONTACTS]; pts=[]
    for i,fr in enumerate(read(CLAP_START,59)):
        box=(858-14*i/58,660,900); x0,y0,z=cbox(box); pts.append(((hand[i][0]-x0)*z,(hand[i][1]-y0)*z))
        put(graphics(crop(fr,box),pts[max(0,i-9):i+1],min(i,9),mapf(faces,i,x0,y0,z),glints=[(9-(i-h),pts[h]) for h in hits if 0<=i-h<8] and [(min(i,9)-(i-h),pts[h]) for h in hits if 0<=i-h<8]))
    # 09.36-10.8 the turn: open out to the dancer answering her
    hand,faces=tracked('turn',36,[(0,618,409),(6,622,449),(12,643,501),(18,660,596),(24,670,585),(35,660,600)]); pts=[]
    for i,fr in enumerate(read(23.00,36)):
        k=smooth((i-5)/16); a=np.array((580,80,1120,1040),float); b=np.array((130,0,1250,1080),float)
        x0,y0,x1,y1=a+(b-a)*k; vh=int(round(H+(W*1080/1120-H)*k)); vy=(H-vh)//2; z=W/(x1-x0); zy=vh/(y1-y0)
        bg=crop(fr,(700,540,1080)).resize((135,240)).filter(ImageFilter.GaussianBlur(4)).resize((W,H),Image.BICUBIC)
        im=Image.blend(bg,Image.new('RGB',(W,H),(96,14,8)),0.5); im.paste(fr.resize((W,vh),Image.LANCZOS,box=(x0,y0,x1,y1)),(0,vy))
        pts.append(((hand[i][0]-x0)*z,(hand[i][1]-y0)*zy+vy))
        im=graphics(im,pts[max(0,i-9):i+1],min(i,9),mapf(faces,i,x0,y0,z,zy,vy))
        if vy>30:
            d=ImageDraw.Draw(im,'RGBA')
            for y in (vy,vy+vh): d.rectangle([0,y-4,W,y+4],fill=(255,170,20,255))
        put(im)
    # 10.8-12 land on the raised-hand laugh, left completely alone
    for i,fr in enumerate(read(F-29/25,30)):
        k=smooth(i/29); put(crop(fr,(815+(1-k)*25,600,960+(1-k)*60)))
    assert n[0]==300,n
    # 12-14 poster; the finished design holds for over a second
    pose,cut,sticker=dancer()
    base=Image.blend(pose.filter(ImageFilter.GaussianBlur(30)),Image.new('RGB',(W,H),(150,16,22)),0.74).convert('RGBA')
    still=None
    for i in range(50):
        im=freeze_frame(i,pose,cut,sticker,base)
        if i==49: still=im
        put(im)
    # 14-17 ink over the pose, colour from the palm, two drawn accents, back to the same pose
    lines=character(0,1); lined=inked(still,lines,1.0); cache=None
    for i in range(75):
        if i<8:
            k=(i+1)/8; put(Image.composite(inked(still,lines,min(1,k*1.5)),still,circle((330,560),int(150+1900*smooth(k))))); continue
        if i>=70:
            r=int(1750*(1-[0.2,0.45,0.68,0.86,1.0][i-70])); drawn=anim_frame(3.0)
            im=Image.composite(drawn,pose,circle((720,760),r)) if r>0 else pose.copy()
            if r>0: ring(im,(720,760),r)
            put(im); continue
        u=float(np.interp(i,[8,25,50,70],[0,1,2,3]))
        if i%2==0 or i in (25,69) or cache is None: cache=anim_frame(u)
        im=cache.copy()
        for hit in (25,50):                                            # short strokes around the palm only
            k=(i-hit)/6
            if 0<=k<1:
                d=ImageDraw.Draw(im,'RGBA'); c=hand_tip(u)+(-25,10)
                for q in range(9):
                    t=np.radians(150+q*19); v=np.array((np.cos(t),np.sin(t)))
                    d.line([tuple(c+v*(150+45*k)),tuple(c+v*(195+75*k))],fill=(255,244,214,int(255*(1-k))),width=9)
        if i<17:
            r=int(60+2100*smooth((i-7)/9.5)); im=Image.composite(im,lined,circle((340,520),r)); ring(im,(340,520),r)
        put(im)
    # 17-19 the live laugh again
    for i,fr in enumerate(read(F,50)): put(crop(fr,(815+i*0.5,600-i*0.3,960+i*1.2)))
    # 19-22 a fresh shared step: both of them, longer take
    for i,fr in enumerate(read(16.20,75)):
        k=i/74; im,y,h=window(fr,70+40*k,1130+10*k,0.5); put(im)
    # 22-25 moving footage with the line, set below the faces
    for i,fr in enumerate(read(0.00,75)):
        k=i/74; im=crop(fr,(860+25*k,540,1080-30*k)); im=shade(im,1050,1350,0,0.78)
        o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o); a=int(255*min(1,(i+2)/7))
        ctext(d,500,1285,'You capture the joy.',76,900,IVORY+(a,))
        if i>=14: ctext(d,500,1395,'We bring it to life.',76,900,MARI+(int(255*min(1,(i-13)/7)),))
        put(Image.alpha_composite(im,o))
    # 25-30 offer over a gently moving shot
    card=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(card); C=510
    ctext(d,C,745,'DIYOU Growth',84,900,(255,255,255,255))
    d.rounded_rectangle([C-90,808,C+90,818],radius=5,fill=ORANGE+(255,))
    ctext(d,C,880,'Wedding Reel editing from',52,700,IVORY+(255,))
    ctext(d,C,1025,'₹1,999',220,900,MARI+(255,))
    ctext(d,C,1170,'Delivery in 1–3 days on eligible edits',39,600,IVORY+(255,))
    d.rounded_rectangle([C-260,1230,C+260,1336],radius=53,fill=ORANGE+(255,)); ctext(d,C,1283,'DM WEDDING',62,900,(0,0,0,255),False)
    ctext(d,C,1400,'sales@diyougrowth.com',44,700,(255,255,255,255))
    ctext(d,C,1466,'www.diyougrowth.com',44,700,(255,255,255,255))
    end=read(11.60,125); ys=[]; last=300.0
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    det=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path='assets/face_landmarker.task'),num_faces=1,min_face_detection_confidence=0.3))
    for i,fr in enumerate(end):                              # keep her face above the offer on every frame
        r=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(np.array(fr.crop((500,0,1250,800))))))
        if r.face_landmarks: last=float(np.mean([l.y for l in r.face_landmarks[0]])*800)
        ys.append([last])
    ys=smoothseq(ys,10)[:,0]
    for i,fr in enumerate(end):
        k=i/124; full=crop(fr,(830+20*k,540,1080-20*k),(W,H)); dy=int(np.clip(ys[i]*H/(1080-20*k)-500,0,440)); im=Image.new('RGB',(W,H),(20,2,4)); im.paste(full,(0,-dy)); im=shade(im,600,860,0,0.86); im=shade(im,1180,1470,0,1.0)
        c=card
        if i<8: c=card.copy(); c.putalpha(c.getchannel('A').point(lambda v:int(v*(i+1)/9)))
        put(Image.alpha_composite(im,c))
    assert n[0]==750,n
    if preview: return
    p.stdin.close(); assert p.wait()==0
    subprocess.run(['python3','score.py'],check=True)
    subprocess.run(['ffmpeg','-y','-v','error','-i',silent,'-i','audio/score.wav','-c:v','copy','-af','loudnorm=I=-14:TP=-3:LRA=11,alimiter=limit=0.55:level=false:attack=2:release=60',
        '-ar','48000','-ac','2','-c:a','aac','-b:a','256k','-shortest','-movflags','+faststart',OUT],check=True)
    os.remove(silent)
build('preview' in sys.argv)
