"""Footage-led 10 s proofs. Picture: supplied stock clips. Sound: synthesized here (no samples).
   python3 edit.py india usa        (all shot timings, crops and grades are in SPEC)"""
import sys, subprocess, wave, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
R = os.path.dirname(os.path.abspath(__file__)); W,H = 1080,1920; SR = 48000
ORANGE, WHITE, BLACK = (255,121,0), (255,255,255), (0,0,0)

# crop = (centre_x, centre_y, crop_height) in 1920x1080 source space; "a>b" = start and end of a move
SPEC = {
 'india': dict(clip='wedding.mp4', rate='25', fps=25.0, price='From ₹1,999',
   hook=['Still waiting to post','your event highlights?'],
   grade="eq=contrast=1.05:gamma=1.0:saturation=0.93,curves=all='0/0 0.2/0.165 0.5/0.505 0.8/0.83 1/0.985',"
         "colorbalance=rs=-0.04:bs=0.05:gm=0.008:bm=0.012:rm=-0.015,selectivecolor=yellows=-0.03 -0.03 -0.05 0:greens=0.08 0 0.08 0.12:reds=0 0.03 0.04 0,unsharp=5:5:0.5",
   original=(8.0,45), same=((930,540,1080),(900,540,1080)),
   cuts=[('full',19.6,15,(780,500,820),(795,495,770),'CLOSE-UP'),
         ('full',22.4,15,(330,590,940),(315,575,900),'THE CIRCLE'),
         ('full',19.2,15,(1420,570,920),(1500,560,890),'REACTIONS'),
         ('full',28.0,15,(930,540,1080),(930,520,1000),'THE ROOM')],
   end=(9.2,(900,540,1080),(910,520,980)), labels=('ORIGINAL FOOTAGE','CINEMATIC GRADE')),
 'usa': dict(clip='podcast.mp4', rate='24000/1001', fps=24000/1001, price='From $59',
   hook=['Recording is done.','Editing is still pending?'],
   grade="eq=contrast=1.08:gamma=1.24:saturation=1.0,curves=all='0/0.005 0.22/0.20 0.5/0.53 0.8/0.84 1/0.985',"
         "colorbalance=rs=-0.04:bs=0.03:rm=-0.025:bm=0.015:rh=-0.02,hqdn3d=2:1.5:3:3,unsharp=5:5:0.7",
   original=(0.2,45), same=((440,540,1080),(420,540,1080)),
   cuts=[('full',2.9,15,(430,450,800),(425,440,775),'PUNCH-IN'),
         ('split',1.5,30,((420,500,800),(1430,600,800)),((420,490,765),(1420,590,765)),'SPLIT VIEW'),
         ('full',4.3,15,(425,400,760),(425,395,740),'SPEAKER FOCUS')],
   end=(0.9,(430,540,1080),(425,510,1000)), labels=('ORIGINAL 16:9','REFRAMED + GRADED')),
}

def font(s,w):
    f = ImageFont.truetype(f'{R}/footage/Montserrat.ttf', s); f.set_variation_by_axes([w]); return f
def smooth(k): k = min(max(k,0.0),1.0); return k*k*(3-2*k)
def read(c, t, n, vf=''):
    chain = 'scale=1920:1080:flags=lanczos' + (','+vf if vf else '')
    raw = subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',f"{R}/footage/{c['clip']}",'-vf',chain,'-frames:v',str(n),
                          '-f','rawvideo','-pix_fmt','rgb24','-'], capture_output=True, check=True).stdout
    assert len(raw) == n*1920*1080*3, 'clip too short'
    return [Image.frombuffer('RGB',(1920,1080),raw[i*6220800:(i+1)*6220800]) for i in range(n)]
def crop(img, box3, size=(W,H)):
    cx,cy,h = box3; w = h*size[0]/size[1]
    x = min(max(cx-w/2,0),1920-w); y = min(max(cy-h/2,0),1080-h)
    return img.resize(size, Image.BICUBIC, box=(x,y,x+w,y+h))
def mix(a,b,k): return tuple(p+(q-p)*k for p,q in zip(a,b))

yy, xx = np.mgrid[0:H,0:W]
VIG = Image.fromarray((np.clip((((xx-W/2)/(W*0.75))**2 + ((yy-H*0.46)/(H*0.66))**2) - 0.35, 0, 1)*170).astype(np.uint8))
def vignette(im): return Image.composite(Image.new('RGB',(W,H),BLACK), im, VIG)
def shade(y0, y1, top, bottom):
    g = np.zeros((H,W),np.uint8); g[y0:y1] = np.linspace(top,bottom,y1-y0).astype(np.uint8)[:,None]; return g
TOPS = Image.fromarray(shade(0,620,190,0))
BOTS = Image.fromarray(np.maximum(shade(780,1180,0,205), shade(1180,H,205,235)))
def dark(im, m, k=1.0):
    return Image.composite(Image.new('RGB',(W,H),BLACK), im, m if k==1 else m.point(lambda v:int(v*k)))

def txt(d, xy, s, f, fill, anchor='ls', shadow=True):
    if shadow: d.text((xy[0],xy[1]+3), s, font=f, fill=(0,0,0,150), anchor=anchor)
    d.text(xy, s, font=f, fill=fill, anchor=anchor)
def tag(d, x, y, s, a=255):
    f = font(30,700); w = f.getlength(s)
    d.rectangle([x,y,x+w+52,y+56], fill=(0,0,0,int(175*a/255))); d.rectangle([x,y,x+8,y+56], fill=ORANGE+(a,))
    d.text((x+30,y+29), s, font=f, fill=WHITE+(a,), anchor='lm')
def brackets(d, box, L=70, wt=7):
    x0,y0,x1,y1 = box
    for x,y,dx,dy in ((x0,y0,1,1),(x1,y0,-1,1),(x0,y1,1,-1),(x1,y1,-1,-1)):
        d.line([(x+dx*L,y),(x,y),(x,y+dy*L)], fill=ORANGE+(255,), width=wt, joint='curve')

MARK = Image.open(f'{R}/footage/logo_white.png'); MARK = MARK.crop((0,0,int(MARK.height*0.985),MARK.height))
MARK = MARK.resize((76, round(MARK.height*76/MARK.width)), Image.LANCZOS)

def finish(im, i, total, cuts, draw=None):
    """overlay: brand mark, edit timeline with cut markers, disclosure"""
    o = Image.new('RGBA',(W,H),(0,0,0,0)); d = ImageDraw.Draw(o)
    o.alpha_composite(MARK,(W-76-64,96))
    if draw: draw(d,o)
    y = 1668; d.rectangle([80,y,W-80,y+3], fill=(255,255,255,60)); d.rectangle([80,y,80+(W-160)*(i+1)/total,y+3], fill=ORANGE+(255,))
    for c in cuts: d.rectangle([80+(W-160)*c/total-1,y-7,80+(W-160)*c/total+2,y+10], fill=(255,255,255,190))
    txt(d,(64,150),'Demonstration edit · licensed stock', font(24,600), (255,255,255,230)); txt(d,(64,182),'footage · not client work', font(24,600), (255,255,255,230))
    return Image.alpha_composite(im.convert('RGBA'), o).convert('RGB')

def render(mk):
    c = SPEC[mk]; fps = c['fps']; t0, n0 = c['original']; nsame = 60
    total = round(10*fps) if mk=='india' else 240
    ncut = sum(x[2] for x in c['cuts']); nend = total-n0-nsame-ncut
    starts = [n0, n0+nsame]; acc = n0+nsame
    for x in c['cuts']: acc += x[2]; starts.append(acc)
    cuts = sorted(set(starts))
    silent = f'{R}/work/{mk}.mp4'
    p = subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',c['rate'],'-i','-',
        '-c:v','libx264','-preset','slow','-crf','17','-pix_fmt','yuv420p','-profile:v','high',silent], stdin=subprocess.PIPE)
    count = [0]
    def put(im, draw=None):
        p.stdin.write(finish(im, count[0], total, cuts, draw).tobytes()); count[0] += 1

    PY, PH = 700, 608                                   # where the untouched 16:9 frame sits
    def panel_bg(fr):
        bg = crop(fr,(960,540,1080)).resize((135,240)).filter(ImageFilter.GaussianBlur(5)).resize((W,H), Image.BICUBIC)
        return Image.blend(bg, Image.new('RGB',(W,H),BLACK), 0.62)
    def hook(d, o, a=255):
        f = font(min(76, min(int(76*900/font(76,800).getlength(s)) for s in c['hook'])),800)
        for j,s in enumerate(c['hook']):
            txt(d,(80, 420+j*int(f.size*1.22)), s, f, (ORANGE if j else WHITE)+(a,))

    # 1. untouched original, footage from frame one
    for fr in read(c, t0, n0):
        im = panel_bg(fr); im.paste(fr.resize((W,PH), Image.LANCZOS), (0,PY))
        put(im, lambda d,o: (hook(d,o), tag(d,80,PY+PH+28,c['labels'][0])))
    # 2. same source frames: reframe, then grade wipe
    raw = read(c, t0, nsame); fin = read(c, t0, nsame, c['grade']); A,B = c['same']
    for i in range(nsame):
        box = mix(A,B,i/nsame); k = smooth(i/15)
        if k < 1:                                       # 16:9 panel pushes in to 9:16
            bg = panel_bg(raw[i])
            cw = 1920 + (box[2]*9/16-1920)*k; cx = 960+(box[0]-960)*k
            x = min(max(cx-cw/2,0),1920-cw); ph = int(PH+(H-PH)*k); py = int(PY*(1-k))
            bg.paste(raw[i].resize((W,ph), Image.BICUBIC, box=(x,0,x+cw,1080)), (0,py))
            put(bg, lambda d,o: hook(d,o,int(255*(1-k))))
            continue
        a = crop(raw[i], box); b = vignette(crop(fin[i], box))
        w = smooth((i-19)/26); wx = int(W*w)
        im = a.copy(); 
        if wx > 0: im.paste(b.crop((0,0,wx,H)), (0,0))
        def dr(d,o,wx=wx):
            if 0 < wx < W:
                d.rectangle([wx-3,0,wx+3,H], fill=WHITE+(255,)); d.ellipse([wx-30,930,wx+30,990], fill=ORANGE+(255,))
            if wx < W-460: tag(d,W-64-int(font(30,700).getlength(c['labels'][0]))-52,250,c['labels'][0])
            if wx > 500: tag(d,64,250,c['labels'][1])
        put(im, dr)
    # 3. beat cuts
    for kind,t,n,A,B,label in c['cuts']:
        for i,fr in enumerate(read(c, t, n, c['grade'])):
            k = i/max(n-1,1)
            if kind == 'split':
                im = Image.new('RGB',(W,H),BLACK)
                slide = int((1-smooth(i/7))*W)
                im.paste(crop(fr, mix(A[0],B[0],k), (W,957)), (-slide,0))
                im.paste(crop(fr, mix(A[1],B[1],k), (W,957)).point(lambda v:int(255*(v/255)**0.78)), (slide,963))
                put(im, lambda d,o: (d.rectangle([0,957,W,962], fill=ORANGE+(255,)), tag(d,64,250,label)))
            else:
                punch = 1 - 0.035*(1-smooth(i/5))            # small settle on each beat
                box = mix(A,B,k); im = vignette(crop(fr,(box[0],box[1],box[2]*punch)))
                def dr(d,o):
                    tag(d,64,250,label)
                    if i < 9: brackets(d, (60+i*3,210+i*3,W-60-i*3,1600-i*3))
                put(im, dr)
    # 4. call to action over live footage
    t, A, B = c['end']
    for i,fr in enumerate(read(c, t, nend, c['grade'])):
        e = smooth(i/10); im = dark(vignette(crop(fr, mix(A,B,i/nend))), BOTS, e)
        def dr(d,o,e=e,i=i):
            al = int(255*e); dy = int((1-e)*40)
            d.rectangle([80,1058+dy,80+int(130*e),1066+dy], fill=ORANGE+(al,))
            txt(d,(80,1150+dy), c['price'], font(86,800), WHITE+(al,))
            txt(d,(80,1214+dy), 'Professional video editing', font(42,600), WHITE+(al,))
            txt(d,(80,1268+dy), '1–3 day delivery*', font(36,600), ORANGE+(al,))
            txt(d,(80,1358+dy), 'diyougrowth.com', font(50,800), WHITE+(al,))
            txt(d,(80,1418+dy), 'sales@diyougrowth.com', font(38,600), WHITE+(al,))
            txt(d,(80,1480+dy), '*Standard short-form edits, after complete footage and approved', font(23,500), (225,225,225,al))
            txt(d,(80,1512+dy), 'brief, subject to availability.', font(23,500), (225,225,225,al))
        put(im, dr)
    p.stdin.close(); assert p.wait()==0 and count[0]==total
    Image.new('RGB',(1,1))
    score(mk, [x/fps for x in cuts], total/fps)
    subprocess.run(['ffmpeg','-y','-v','error','-i',silent,'-i',f'{R}/audio/{mk}.wav','-c:v','copy',
        '-af','loudnorm=I=-14:TP=-2:LRA=11,alimiter=limit=0.75:level=false','-ar',str(SR),'-c:a','aac','-b:a','256k','-shortest','-movflags','+faststart',
        f'{R}/out/DIYOU_{mk.upper()}_proof_10s.mp4'], check=True)
    os.remove(silent)

# ---------- original score and sound design ----------
def score(mk, cuts, D, quiet=(0,0), name=None):
    rng = np.random.default_rng(11); n = int(D*SR); m = np.zeros((n,2)); beat = cuts[0]/3 if mk=='india' else 15*1001/24000
    T = lambda d: np.arange(int(d*SR))/SR
    hz = lambda k: 440*2**((k-69)/12)
    def put(s, at, g=1.0, pan=0.0):
        i = int(at*SR); l = min(len(s), n-i)
        if i >= 0 and l > 0: m[i:i+l,0] += s[:l]*g*np.sqrt(1-pan); m[i:i+l,1] += s[:l]*g*np.sqrt(1+pan)
    def noise(d): return rng.uniform(-1,1,int(d*SR))
    def kick(): t=T(.42); return np.sin(2*np.pi*(46*t+2.2*(1-np.exp(-t*35))))*np.exp(-t*9)
    def dhol(f): t=T(.3); return (np.sin(2*np.pi*f*t+3*np.exp(-t*30))+0.3*noise(.3)*np.exp(-t*40))*np.exp(-t*13)
    def clap():
        t=T(.18); x=np.diff(noise(.18),prepend=0)
        return x*(np.exp(-t*30)+np.where(t>0.012,np.exp(-(t-0.012)*45),0))*0.7
    def hat(): t=T(.05); return np.diff(noise(.05),prepend=0)*np.exp(-t*90)
    def tone(k,d,dec):
        t=T(d); f=hz(k); return sum(np.sin(2*np.pi*f*h*t)*a*np.exp(-t*dec*h) for h,a in ((1,1),(2,.5),(3,.25),(4,.12)))*np.minimum(t/.004,1)
    def pad(ks,d):
        t=T(d); s=sum(np.sin(2*np.pi*hz(k)*(1+dt)*t) for k in ks for dt in (-.004,0,.004))/(3*len(ks))
        return s*np.minimum(t/.5,1)*np.minimum((d-t)/.5,1)
    def sweep(d, rise=True):
        x=noise(d); y=np.empty_like(x); a=0.0
        for i in range(len(x)):
            q=i/len(x); a += (0.01+0.3*(q if rise else 1-q)**2)*(x[i]-a); y[i]=a
        return y*(T(d)/d)**2 if rise else y*np.sin(np.pi*T(d)/d)**2
    end = cuts[-1]; drop = cuts[1]
    if mk=='india':
        put(pad([50,57,62,66],D),0,.35)
        for j,k in enumerate([74,76,78,81,78,76]): put(tone(k,.9,4), j*beat/2+0.02, .22, .2)   # intro motif
        b = cuts[0]; j = 0
        while b < D-0.3:
            full = b >= drop-0.01 and not quiet[0]-0.01 <= b < quiet[1]-0.01
            put(kick(), b, .8 if full else .45)
            put(dhol(180), b+beat*.5, .34, -.3); put(dhol(240), b+beat*.75, .24, .3)
            if j%2 and full: put(clap(), b, .5)
            for q in range(4): put(hat(), b+q*beat/4, .16 if full else .08, .25)
            put(tone([38,38,43,45][j//2%4], beat*.9, 5), b, .4)
            put(tone(([74,78,81,83,81,78,76,74] if (j//8)%2==0 else [81,83,81,78,76,78,74,69])[j%8], .7, 5), b, .3 if full else .18, -.2)
            put(tone([81,83,86,88,86,83,81,78][j%8], .5, 7), b+beat/2, .17 if full else 0, .3)
            b += beat; j += 1
    else:
        put(pad([45,52,55,59],end),0,.45); put(pad([41,48,55,57],D-end),end,.45)
        for j in range(int(D/(beat/2))):
            put(tone([69,72,76,72,67,72,76,79][j%8], .3, 11), j*beat/2, .18 if j*beat/2>=cuts[0] else .10, .35 if j%2 else -.35)
        b = cuts[0]; j = 0
        while b < D-0.3:
            full = b >= drop-0.01 and not quiet[0]-0.01 <= b < quiet[1]-0.01
            put(kick(), b, .75 if full else .4); put(hat(), b+beat/2, .2)
            if j%2 and full: put(clap(), b, .36)
            put(tone([33,33,29,31][j//4%4]+12, beat*.85, 4), b, .42 if full else .2)
            b += beat; j += 1
    put(sweep(.7), cuts[0]-.55, .5)                       # into the reframe
    put(sweep(.9, False), cuts[0]+19/SPEC[mk]['fps']-.1, .45)   # with the grade wipe
    for c_ in cuts[1:]:
        put(sweep(.22, False), c_-.11, .5); put(tone(96,.08,40), c_, .12)
    t=T(1.2); put(np.sin(2*np.pi*42*t)*np.exp(-t*3), end, .7)
    for dl,g in ((.047,.14),(.083,.10),(.137,.06)):
        k=int(dl*SR); m[k:] += g*m[:-k,::-1].copy()
    m *= (np.minimum(np.arange(n)/(SR*.01),1)*np.minimum((n-np.arange(n))/(SR*.5),1))[:,None]
    m = np.tanh(m/np.abs(m).max()*1.6)*0.82
    with wave.open(f'{R}/audio/{name or mk}.wav','wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((m*32767).astype('<i2').tobytes())

if __name__ == "__main__":
    for mk in sys.argv[1:]: render(mk)
