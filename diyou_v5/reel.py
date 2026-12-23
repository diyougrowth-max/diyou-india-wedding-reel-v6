"""26 s reels. python3 reel.py india usa   (reuses the grade, crop, type and score code in edit.py)"""
import sys, subprocess, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from edit import *

def S(kind, clip, t, n, a, b=None, label=None): return dict(kind=kind, clip=clip, t=t, n=n, a=a, b=b or a, label=label)
W_, P_ = 'wedding.mp4', 'podcast.mp4'
# (source time, start crop, end crop) in 1920x1080 space; 15 frames = one beat
EVENT = [S('full',W_,19.6,15,(780,500,820),(795,495,770),'CLOSE-UP'), S('full',W_,22.4,15,(330,590,940),(315,575,900),'THE CIRCLE'),
         S('full',W_,19.2,15,(1420,570,920),(1500,560,890),'REACTIONS'), S('full',W_,28.0,15,(930,540,1080),(930,520,1000),'THE ROOM')]
TALK = [S('full',P_,2.9,15,(430,450,800),(425,440,775),'PUNCH-IN'),
        S('split',P_,1.5,30,((420,500,800),(1430,600,800)),((420,490,765),(1420,590,765)),'SPLIT VIEW'),
        S('full',P_,4.3,15,(425,400,760),(425,395,740),'SPEAKER FOCUS')]
REEL = {
 'india': dict(
   head=['Every moment','deserves a story.'], price='Starting at ₹1,999',
   montage = EVENT + [S('full',W_,5.6,15,(880,640,780),(890,620,760),'DETAILS'), S('full',W_,31.2,15,(960,540,1080),(940,520,980),'CANDIDS')],
   hero = S('full',W_,11.0,45,(910,540,1080),(915,520,940)),
   story = [S('wide',P_,0.2,30,(960,540,1080),label='INTERVIEWS + PODCASTS')] + TALK,
   design=105, still=(W_,9.2,(900,500,900)),
   post=('CELEBRATION','HIGHLIGHTS','Colour. Rhythm. Joy.'), promo=('YOUR DAY,','ON REPLAY.','HIGHLIGHT REEL'),
   toon=(W_,14.0,(910,540,1080),(920,520,960)), back=(W_,23.5,(920,540,1080),(920,530,1000))),
 'usa': dict(
   head=['You capture it.','We make it count.'], price='Starting at $59',
   montage = TALK + [S('full',P_,2.2,15,(1430,580,900),(1420,565,860),'CUTAWAY'), S('full',P_,0.4,15,(430,540,1040),(428,530,990),'MEDIUM')],
   hero = S('full',P_,0.9,45,(430,540,1080),(425,500,940)),
   story = [S('wide',W_,8.0,30,(960,540,1080),label='EVENT COVERAGE')] + EVENT,
   design=90, still=(P_,4.4,(430,470,900)),
   post=('NEW','EPISODE','The conversation, cut to the point.'), promo=('ONE TALK.','MANY CLIPS.','SHORT-FORM KIT'),
   toon=(P_,1.4,(430,540,1080),(425,500,920)), back=(P_,2.0,(430,540,1080),(425,510,1000))),
}

def cfg(mk, clip): return dict(SPEC[mk], clip=clip)
def grade_for(clip): return SPEC['india' if clip==W_ else 'usa']['grade']
def frames_of(mk, clip, t, n, graded=True): return read(cfg(mk,clip), t, n, grade_for(clip) if graded else '')

def fitfont(s, size, wt, maxw):
    while font(size,wt).getlength(s) > maxw: size -= 2
    return font(size,wt)

# ---- design demo: footage still -> post -> promo creative ----
def creative(still, lines, style, mk):
    cw,ch = 860,1075
    if style=='post':
        c = still.resize((cw,ch), Image.LANCZOS).convert('RGBA')
        g = np.zeros((ch,cw,4),np.uint8); g[...,3] = (np.clip((np.linspace(0,1,ch)-0.45)/0.45,0,1)*235).astype(np.uint8)[:,None]
        c.alpha_composite(Image.fromarray(g,'RGBA'))
    else:
        c = Image.new('RGBA',(cw,ch),ORANGE+(255,))
        c.paste(still.resize((cw,ch), Image.LANCZOS).crop((0,40,cw,700)), (0,0))
        ImageDraw.Draw(c).polygon([(0,610),(cw,530),(cw,ch),(0,ch)], fill=ORANGE+(255,))
    return c
def creative_type(base, lines, style, k):
    c = base.copy(); o = Image.new('RGBA',c.size,(0,0,0,0)); d = ImageDraw.Draw(o); ch = c.height
    col = WHITE if style=='post' else BLACK
    for j,s in enumerate(lines[:2]):
        e = smooth((k-j*0.18)/0.35)
        if e>0: d.text((56-int((1-e)*120), 850+j*86), s, font=fitfont(s,84,900,750), fill=col+(int(255*e),), anchor='ls')
    e = smooth((k-0.45)/0.3)
    if e>0:
        d.rectangle([56,985,56+int(110*e),993], fill=(ORANGE if style=='post' else BLACK)+(255,))
        d.text((56,1040), lines[2], font=fitfont(lines[2],36,600,750), fill=col+(int(255*e),), anchor='ls')
    c.alpha_composite(o); return c

# ---- anime-style treatment (rotoscoped from the footage) with hand-drawn overlays ----
def toon(im):
    sm = im.resize((540,960), Image.LANCZOS).filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.SMOOTH_MORE)
    col = np.asarray(ImageEnhance.Color(sm).enhance(1.25)).astype(float)
    lum = col @ [0.299,0.587,0.114]
    step = 28.0; q = (np.floor(lum/step)+0.62)*step
    col = np.clip(col*(q/np.maximum(lum,1))[...,None], 0, 255)
    g = sm.convert('L')
    d = np.asarray(g.filter(ImageFilter.GaussianBlur(0.7))).astype(float) - np.asarray(g.filter(ImageFilter.GaussianBlur(2.2))).astype(float)
    ink = np.clip((-d-3.8)/6.0, 0, 1)
    col = col*(1-ink[...,None]*0.8)
    return Image.fromarray(col.astype(np.uint8)).resize((W,H), Image.LANCZOS)
rng = np.random.default_rng(5)
PETALS = rng.uniform(0,1,(46,5)); STARS = [(150,520),(930,700),(190,1330),(900,1450),(830,330),(120,930)]
def doodles(im, i, fps, mk):
    d = ImageDraw.Draw(im); t = i/fps
    for k in range(70):                                   # manga focus lines, redrawn on twos
        a = 2*np.pi*((k*0.618+(i//2)*0.137)%1); r0 = 860+((k*53+(i//2)*97)%220); r1 = 1400
        c,s_ = np.cos(a), np.sin(a); cx,cy = W/2, H*0.44
        d.polygon([(cx+c*r0,cy+s_*r0),(cx+c*r1-s_*9,cy+s_*r1+c*9),(cx+c*r1+s_*9,cy+s_*r1-c*9)], fill=WHITE)
    for j,(x,y) in enumerate(STARS):
        p = (t*1.7 + j*0.29) % 1.0
        r = 58*np.sin(np.pi*min(p*1.6,1))
        if r>3:
            pts = [(x+np.cos(a)*(r if n%2==0 else r*0.22), y+np.sin(a)*(r if n%2==0 else r*0.22)) for n,a in enumerate(np.linspace(0,2*np.pi,9)[:-1])]
            d.polygon(pts, fill=WHITE, outline=BLACK, width=3)
    for x0,y0,sp,ph,sz in PETALS:
        x = x0*W + np.sin(t*2+ph*6)*40; y = ((y0 + t*(0.12+0.16*sp)) % 1.0)*H
        if mk=='india':                                   # petals
            a = t*3+ph*6; r = 12+14*sz
            pts = [(x+np.cos(a+q)*r*(1 if n%2==0 else 0.45), y+np.sin(a+q)*r*(1 if n%2==0 else 0.45)) for n,q in enumerate((0,1.57,3.14,4.71))]
            d.polygon(pts, fill=ORANGE if sp>0.4 else (255,200,40), outline=BLACK, width=2)
        elif sp>0.55:                                     # floating notes
            r = 9+7*sz; d.ellipse([x-r,y-r*0.7,x+r,y+r*0.7], fill=ORANGE, outline=BLACK, width=3)
            d.line([(x+r-2,y),(x+r-2,y-r*4),(x+r*2.2,y-r*3)], fill=ORANGE, width=6)
    return im

def render_reel(mk):
    c = SPEC[mk]; R_ = REEL[mk]; fps = c['fps']
    total = 650 if mk=='india' else 624
    silent = f'{R}/work/{mk}_reel.mp4'
    p = subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',c['rate'],'-i','-',
        '-c:v','libx264','-preset','slow','-crf','17','-pix_fmt','yuv420p','-profile:v','high',silent], stdin=subprocess.PIPE)
    # section starts, for the timeline markers and the score
    marks=[]; at=45; marks.append(at); at+=60
    for s in R_['montage']: marks.append(at); at+=s['n']
    marks.append(at); at+=R_['hero']['n']
    story_at = at
    for s in R_['story']: marks.append(at); at+=s['n']
    design_at = at; marks.append(at); at+=R_['design']
    toon_at = at; marks.append(at); at+=75
    end_at = at; marks.append(at)
    count=[0]
    def put(im, draw=None):
        p.stdin.write(finish(im, count[0], total, marks, draw).tobytes()); count[0]+=1
    PY,PH = 700,608
    def panel_bg(fr):
        bg = crop(fr,(960,540,1080)).resize((135,240)).filter(ImageFilter.GaussianBlur(5)).resize((W,H), Image.BICUBIC)
        return Image.blend(bg, Image.new('RGB',(W,H),BLACK), 0.62)
    def hook(d,a=255):
        f = font(min(76, min(int(76*900/font(76,800).getlength(s)) for s in c['hook'])),800)
        for j,s in enumerate(c['hook']): txt(d,(80,420+j*int(f.size*1.22)), s, f, (ORANGE if j else WHITE)+(a,))

    # ---- 0-4 s: the approved proof opening ----
    t0 = c['original'][0]; clip = c['clip']
    for fr in frames_of(mk,clip,t0,45,False):
        im = panel_bg(fr); im.paste(fr.resize((W,PH), Image.LANCZOS),(0,PY))
        put(im, lambda d,o: (hook(d), tag(d,80,PY+PH+28,c['labels'][0])))
    raw = frames_of(mk,clip,t0,60,False); fin = frames_of(mk,clip,t0,60); A,B = c['same']
    for i in range(60):
        box = mix(A,B,i/60); k = smooth(i/15)
        if k<1:
            bg = panel_bg(raw[i]); cw = 1920+(box[2]*9/16-1920)*k; cx = 960+(box[0]-960)*k
            x = min(max(cx-cw/2,0),1920-cw); ph = int(PH+(H-PH)*k)
            bg.paste(raw[i].resize((W,ph), Image.BICUBIC, box=(x,0,x+cw,1080)), (0,int(PY*(1-k))))
            put(bg, lambda d,o: hook(d,int(255*(1-k)))); continue
        a = crop(raw[i],box); b = vignette(crop(fin[i],box)); wx = int(W*smooth((i-19)/26)); im = a.copy()
        if wx>0: im.paste(b.crop((0,0,wx,H)),(0,0))
        def dr(d,o,wx=wx):
            if 0<wx<W: d.rectangle([wx-3,0,wx+3,H], fill=WHITE+(255,)); d.ellipse([wx-30,930,wx+30,990], fill=ORANGE+(255,))
            if wx<W-460: tag(d,W-64-int(font(30,700).getlength(c['labels'][0]))-52,250,c['labels'][0])
            if wx>500: tag(d,64,250,c['labels'][1])
        put(im,dr)

    def shots(lst):
        for s in lst:
            for i,fr in enumerate(frames_of(mk,s['clip'],s['t'],s['n'])):
                k = i/max(s['n']-1,1); lab = s['label']
                if s['kind']=='split':
                    im = Image.new('RGB',(W,H),BLACK); sl = int((1-smooth(i/7))*W)
                    im.paste(crop(fr, mix(s['a'][0],s['b'][0],k),(W,957)),(-sl,0))
                    im.paste(crop(fr, mix(s['a'][1],s['b'][1],k),(W,957)).point(lambda v:int(255*(v/255)**0.78)),(sl,963))
                    put(im, lambda d,o: (d.rectangle([0,957,W,962], fill=ORANGE+(255,)), tag(d,64,250,lab)))
                elif s['kind']=='wide':          # widescreen held, then pushed to vertical
                    z = smooth((i-14)/14); bg = panel_bg(fr); cw = 1920-(1920-608)*z; ph = int(PH+(H-PH)*z)
                    x = min(max(960+((430 if s['clip']==P_ else 900)-960)*z-cw/2,0),1920-cw)
                    bg.paste(fr.resize((W,ph), Image.BICUBIC, box=(x,0,x+cw,1080)),(0,int(PY*(1-z))))
                    put(bg, lambda d,o: tag(d,64,250,lab))
                else:
                    punch = 1-0.035*(1-smooth(i/5)); box = mix(s['a'],s['b'],k)
                    im = vignette(crop(fr,(box[0],box[1],box[2]*punch)))
                    def dr(d,o):
                        if lab: tag(d,64,250,lab)
                        if i<9: brackets(d,(60+i*3,230+i*3,W-60-i*3,1600-i*3))
                    put(im,dr)
    # ---- emotion / creator montage ----
    shots(R_['montage'])
    # ---- campaign headline over a held shot ----
    h = R_['hero']; hf = fitfont(max(R_['head'],key=len),86,800,920)
    for i,fr in enumerate(frames_of(mk,h['clip'],h['t'],h['n'])):
        im = dark(vignette(crop(fr, mix(h['a'],h['b'],i/h['n']))), BOTS)
        def dr(d,o,i=i):
            for j,s in enumerate(R_['head']):
                e = smooth((i-4-j*8)/10)
                if e>0: txt(d,(80,1300+j*108+int((1-e)*40)), s, hf, (ORANGE if j else WHITE)+(int(255*e),))
        put(im,dr)
    # ---- second story ----
    shots(R_['story'])
    # ---- design demo ----
    sc, st, sbox = R_['still']; n = R_['design']
    still = crop(frames_of(mk,sc,st,1)[0], sbox, (860,1075))
    post_base = creative(still, R_['post'],'post',mk); promo_base = creative(still, R_['promo'],'promo',mk)
    for i,fr in enumerate(frames_of(mk,sc,st,n)):
        back = Image.blend(crop(fr,(sbox[0],540,1080)).filter(ImageFilter.GaussianBlur(14)), Image.new('RGB',(W,H),BLACK), 0.66).convert('RGBA')
        k = smooth(i/14)                                   # full frame shrinks into the post
        first = creative_type(post_base, R_['post'],'post', max(i-12,0)/30)
        sw,sh = int(W+(860-W)*k), int(H+(1075-H)*k); x,y = int((W-sw)/2*k), int(380*k)
        swap = smooth((i-n*0.56)/12)
        src = first if k>=1 else crop(fr,sbox).convert('RGBA')
        back.alpha_composite(src.resize((sw,sh), Image.BICUBIC), (x-int(swap*1000), y))
        if swap>0:
            second = creative_type(promo_base, R_['promo'],'promo', (i-n*0.56-6)/26)
            back.alpha_composite(second, (110+int((1-swap)*1000), 380))
        put(back.convert('RGB'), lambda d,o: tag(d,64,250,'SOCIAL POST DESIGN' if swap<0.5 else 'PROMO CREATIVE'))
    # ---- anime-style sequence ----
    tc, tt, A, B = R_['toon']; cache = None
    for i,fr in enumerate(frames_of(mk,tc,tt,75)):
        box = mix(A,B,i/75)
        if i%2==0: cache = toon(crop(fr,box))              # animated on twos
        im = cache.copy()
        w = smooth(i/12)
        if w<1: live = crop(fr,box); live.paste(im.crop((0,0,W,int(H*w))),(0,0)); im = live
        doodles(im, i, fps, mk)
        put(im, lambda d,o: tag(d,64,250,'ANIME-STYLE · ROTOSCOPED FROM FOOTAGE'))
    # ---- end card over live footage ----
    bc, bt, A, B = R_['back']; n = total-end_at
    lock = Image.open(f'{R}/footage/lockup.png'); lock = lock.resize((760, round(lock.height*760/lock.width)), Image.LANCZOS)
    big = MARK_BIG = Image.open(f'{R}/footage/logo_white.png'); big = big.crop((0,0,int(big.height*0.985),big.height)); big = big.resize((150, round(big.height*150/big.width)), Image.LANCZOS)
    for i,fr in enumerate(frames_of(mk,bc,bt,n)):
        e = smooth(i/12); base = crop(fr, mix(A,B,i/n))
        im = Image.blend(base, Image.new('RGB',(W,H),BLACK), 0.80*e)
        def dr(d,o,i=i):
            def a(start): return int(255*smooth((i-start)/10))
            def line(y,s,size,wt,col,start):
                al=a(start)
                if al: txt(d,(W//2,y), s, fitfont(s,size,wt,940), col+(al,), 'ms')
            if a(2):
                for g,pos in ((big,((W-150)//2,330)),(lock,((W-760)//2,540))):
                    m=g.copy(); m.putalpha(g.getchannel('A').point(lambda v:v*a(2)//255)); o.alpha_composite(m,pos)
            line(800,'Professional Video Editing',62,800,WHITE,8)
            line(930,c_price,84,800,ORANGE,13)
            line(1000,'1–3 Day Delivery*',42,600,WHITE,13)
            line(1150,'sales@diyougrowth.com',48,700,WHITE,18)
            line(1225,'diyougrowth.com',48,700,WHITE,18)
            line(1340,'*Eligible standard edits, after complete footage and approved brief,',26,500,(215,215,215),22)
            line(1376,'subject to availability. Price is for standard short-form editing.',26,500,(215,215,215),22)
            line(1412,'Other work is quoted by scope.',26,500,(215,215,215),22)
        c_price = R_['price']; put(im,dr)
    p.stdin.close(); assert p.wait()==0 and count[0]==total, (count[0],total)
    score(mk, [x/fps for x in marks], total/fps, quiet=(design_at/fps, toon_at/fps), name=f'{mk}_reel')
    out = f'{R}/out/DIYOU_{mk.upper()}_reel_26s.mp4'
    subprocess.run(['ffmpeg','-y','-v','error','-i',silent,'-i',f'{R}/audio/{mk}_reel.wav','-c:v','copy',
        '-af','loudnorm=I=-14:TP=-2:LRA=11,alimiter=limit=0.75:level=false','-ar',str(SR),'-c:a','aac','-b:a','256k','-shortest','-movflags','+faststart',out], check=True)
    os.remove(silent)
    t = lambda f: round(f/fps,1)
    print(mk, dict(montage=t(105), story=t(story_at), design=t(design_at), animation=t(toon_at), endcard=t(end_at), total=t(total)))

if __name__ == '__main__':
    for mk in sys.argv[1:]: render_reel(mk)
