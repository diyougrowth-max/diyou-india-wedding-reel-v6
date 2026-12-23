import subprocess, os
from common import *
from illo import draw, spline
R='../diyou_v5/footage'
IVORY,ORANGE,MARI,BLACK,INK=(255,246,228),(255,121,0),(255,176,20),(0,0,0),(48,22,18)
def font(s,w):
    f=ImageFont.truetype(f'{R}/Montserrat.ttf',s); f.set_variation_by_axes([w]); return f
def smooth(k): k=min(max(k,0.0),1.0); return k*k*(3-2*k)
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
    for rr,col,n in ((1.0,(245,138,8),10),(0.62,MARI,8),(0.32,(255,208,60),6)):
        for k in range(n):
            t=spin+k*2*np.pi/n+rr*3; x,y=c[0]+np.cos(t)*r*rr*0.66,c[1]+np.sin(t)*r*rr*0.66; q=r*rr*0.4
            d.ellipse([x-q,y-q,x+q,y+q],fill=col+(a,),outline=INK+(a,),width=2)
def star(d,c,r,a=255):
    pts=[(c[0]+np.cos(t)*(r if n%2==0 else r*0.16),c[1]+np.sin(t)*(r if n%2==0 else r*0.16)) for n,t in enumerate(np.linspace(0,2*np.pi,9)[:-1]-np.pi/2)]
    d.polygon(pts,fill=(255,255,255,a))
def trail(im,pts,i):
    """drawn marigold trail behind the hand: pts are output-pixel positions, one per frame up to now"""
    o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o)
    hist=np.array(pts[max(i-13,0):i+1])
    if len(hist)>2:
        P=spline(hist,8,closed=False)
        d.line([tuple(p) for p in P],fill=(255,226,120,170),width=7,joint='curve')
        for k in range(len(hist)-2,-1,-2):
            age=(len(hist)-1-k)/13.0; j=np.array((np.sin(k*2.1)*22,np.cos(k*1.7)*22))
            marigold(d,hist[k]+j,44*(1-age*0.6),spin=i*0.15+k,a=int(255*(1-age*0.7)))
    return Image.alpha_composite(im.convert('RGBA'),o)
def track(keys,n):   # keys: [(frame, x, y)] in source pixels
    k=np.array(keys,float); f=np.arange(n)
    return np.stack([np.interp(f,k[:,0],k[:,1]),np.interp(f,k[:,0],k[:,2])],1)
def to_out(p,box):
    cx,cy,h=box; w=h*W/H; x=min(max(cx-w/2,0),1920-w); y=min(max(cy-h/2,0),1080-h)
    return ((p[0]-x)*W/w,(p[1]-y)*H/h)

# ---- poster freeze ----
STROKES={'H':[[(0,0),(0,1)],[(1,0),(1,1)],[(0,.52),(1,.46)]],'A':[[(0,1),(.5,0),(1,1)],[(.2,.66),(.82,.62)]],
 'L':[[(0,0),(0,1),(.85,.97)]],'D':[[(0,0),(0,1)],[(0,0),(.55,.03),(.95,.27),(1,.55),(.85,.85),(.5,1),(0,1)]],
 'I':[[(.5,0),(.5,1)],[(.15,0),(.85,0)],[(.15,1),(.85,1)]],'!':[[(.5,0),(.44,.68)],[(.42,.93),(.43,.96)]]}
def lettering(word,x,y,cw,ch,gap,prog,seed):
    o=Image.new('RGBA',(W*2,H*2),(0,0,0,0)); d=ImageDraw.Draw(o); rng=np.random.default_rng(seed)
    strokes=[]; cx=x
    for ch_ in word:
        if ch_!=' ':
            for s in STROKES[ch_]: strokes.append([((cx+px*cw+rng.uniform(-6,6))*2,(y+py*ch+rng.uniform(-6,6))*2) for px,py in s])
        cx+=(cw*0.55 if ch_==' ' else cw*(0.55 if ch_ in '!I' else 1))+gap
    n=len(strokes)
    for col,wd,off in ((INK,84,(10,14)),(IVORY,58,(0,0)),(MARI,18,(-4,-5))):
        for i,s in enumerate(strokes):
            k=min(max(prog*n-i,0),1)
            if k<=0: continue
            seg=np.array(s,float); L=np.r_[0,np.cumsum(np.hypot(*np.diff(seg,axis=0).T))]; t=np.linspace(0,L[-1]*k,40)
            P=np.stack([np.interp(t,L,seg[:,0]),np.interp(t,L,seg[:,1])],1)+np.array(off)*2
            d.line([tuple(p) for p in P],fill=col+(255,),width=wd,joint='curve')
            for p in (P[0],P[-1]): d.ellipse([p[0]-wd/2,p[1]-wd/2,p[0]+wd/2,p[1]+wd/2],fill=col+(255,))
    return o.resize((W,H),Image.LANCZOS)

def dancer():
    fr=read(F,1)[0]; pose=crop(fr,POSE); m=Image.open('work/mask.png').convert('L'); d=ImageDraw.Draw(m)
    d.polygon([(0,1185),(55,1205),(250,1305),(335,1335),(300,1500),(285,1700),(420,1920),(0,1920)],fill=0)   # other people
    m=m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.2))
    cut=pose.convert('RGBA'); cut.putalpha(m)
    edge=m.filter(ImageFilter.MaxFilter(23)).filter(ImageFilter.GaussianBlur(1))
    st=Image.new('RGBA',(W,H),IVORY+(0,)); st.putalpha(edge)
    return pose,cut,st

def build():
    silent='work/silent.mp4'
    p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
        '-c:v','libx264','-preset','slow','-crf','16','-pix_fmt','yuv420p','-profile:v','high',silent],stdin=subprocess.PIPE)
    n=[0]
    def put(im,label=None): p.stdin.write(overlay(im,label).tobytes()); n[0]+=1
    A=7.80
    # 0-2 original wide composition, untouched colour and speed
    for fr in read(A,50,False):
        bg=crop(fr,(960,540,1080)).resize((135,240)).filter(ImageFilter.GaussianBlur(5)).resize((W,H),Image.BICUBIC)
        bg=Image.blend(bg,Image.new('RGB',(W,H),BLACK),0.68); bg.paste(fr.resize((W,608),Image.LANCZOS),(0,656)); put(bg,'Original')
    # 2-4 the same frames, vertical and graded
    for i,fr in enumerate(read(A,50)):
        punch=1+0.07*(1-smooth(i/6))
        put(crop(fr,(POSE[0],POSE[1]+8*(1-i/50),POSE[2]*punch*(1-0.03*i/50))),'DIYOU edit')
    # 4-5 claps with drawn trail and bangle glints
    path=track([(0,849,807),(7,849,805),(13,860,732),(19,797,660),(24,765,606)],25); pts=[]
    for i,fr in enumerate(read(5.60,25)):
        box=(850-12*i/24,660,880); pts.append(to_out(path[i],box)); im=trail(crop(fr,box),pts,i)
        o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o)
        for hit in (0,12):
            k=(i-hit)/6
            if 0<=k<1: star(d,(pts[i][0]-70,pts[i][1]+50),120*np.sin(np.pi*min(k+0.25,1)),int(255*(1-k*0.6)))
        put(Image.alpha_composite(im,o))
    # 5-6 turn: the frame opens to the second dancer
    path=track([(0,618,409),(6,622,449),(12,643,501),(18,660,596),(24,670,585)],25); pts=[]
    border=Image.new('RGB',(W,H),(128,24,14)); d=ImageDraw.Draw(border)
    for row,y in ((0,400),(1,1545)):
        for x in range(20,1100,76): marigold(ImageDraw.Draw(border,'RGBA'),(x,y+(x//76%2)*18),42,spin=x)
    for i,fr in enumerate(read(23.20,25)):
        k=smooth((i-3)/12)
        a=np.array((850-270,560-480,850+270,560+480),float)          # 9:16 window on the dancer
        b=np.array((80,0,1330,1080),float)                            # wider window with the second dancer
        x0,y0,x1,y1=a+(b-a)*k; vw=W; vh=int(round(H+(W*1080/1250-H)*k)); vy=(H-vh)//2
        im=border.copy(); im.paste(fr.resize((vw,vh),Image.LANCZOS,box=(x0,y0,x1,y1)),(0,vy))
        pts.append(((path[i][0]-x0)*vw/(x1-x0),(path[i][1]-y0)*vh/(y1-y0)+vy))
        put(trail(im,pts,i))
    # 6-8 freeze: HALDI HAI!
    pose,cut,sticker=dancer()
    base=Image.blend(pose.filter(ImageFilter.GaussianBlur(38)),Image.new('RGB',(W,H),(176,30,12)),0.62).convert('RGBA')
    rng=np.random.default_rng(4); petals=rng.uniform(0,1,(60,4))
    for i in range(50):
        back=smooth((i-39)/10)                       # returns to the true pose for the match cut
        dy=int(340*smooth(i/6)*(1-back)); im=base.copy(); d=ImageDraw.Draw(im,'RGBA')
        for x,y,s,ph in petals:
            cx,cy=x*W,y*H+i*3*s
            if y<0.3 or x<0.12 or x>0.88: marigold(d,(cx,cy%H),16+26*s,spin=ph*6+i*0.03)
        fade=1-back
        for word,x,y,cw,ch,seed,start in (('HALDI',84,350,158,210,3,1),('HAI!',190,610,196,215,5,10)):
            t=lettering(word,x,y,cw,ch,32,smooth((i-start)/14),seed)
            if fade<1: t.putalpha(t.getchannel('A').point(lambda v:int(v*fade)))
            im.alpha_composite(t)
        if back<0.9: im.alpha_composite(sticker,(0,dy+0))
        im.alpha_composite(cut,(0,dy))
        put(im)
    # 8-11 original 2D animation (drawn on twos)
    cache=None
    for i in range(75):
        if i%2==0 or i==74: cache=draw(3.0 if i==74 else i/25)
        im=cache
        if i<4:                                      # marigold ring opens from the freeze into the drawing
            live=base.copy(); live.alpha_composite(cut); mask=Image.new('L',(W,H),0)
            r=int(300+i*520); ImageDraw.Draw(mask).ellipse([720-r,720-r,720+r,720+r],fill=255)
            im=Image.composite(cache,live.convert('RGB'),mask); ImageDraw.Draw(im).ellipse([720-r,720-r,720+r,720+r],outline=MARI,width=22)
        put(im)
    # 11-12 back to the live smile, in motion
    for i,fr in enumerate(read(F,25)):
        put(crop(fr,(POSE[0],POSE[1],POSE[2]*(1-0.025*i/25))))
    p.stdin.close(); assert p.wait()==0 and n[0]==300,n
    subprocess.run(['python3','score.py'],check=True)
    out='out/DIYOU_India_proof_V5_12s.mp4'
    subprocess.run(['ffmpeg','-y','-v','error','-i',silent,'-i','audio/score.wav','-c:v','copy','-af','loudnorm=I=-14:TP=-2:LRA=11,alimiter=limit=0.75:level=false',
        '-ar','48000','-c:a','aac','-b:a','256k','-shortest','-movflags','+faststart',out],check=True)
    os.remove(silent)
build()
