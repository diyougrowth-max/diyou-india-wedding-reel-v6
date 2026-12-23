"""10 s motion-design cut in the current DIYOU Growth identity (black / orange / white, Montserrat)."""
import sys, subprocess, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
R = os.path.dirname(os.path.abspath(__file__)); W,H,FPS,D = 1080,1920,30,10.0
ORANGE, BLACK, WHITE, GREY = (255,121,0), (0,0,0), (255,255,255), (190,190,190)

# current lockup, keyed off its black background
a = np.asarray(Image.open(f'{R}/brand/cur/i-000.png').convert('RGB').crop((185,62,672,170))).astype(float)
al = np.clip((a.max(2)-30)/190,0,1)
rgb = np.clip(a/np.maximum(al[...,None],0.05),0,255)
LOCK = Image.fromarray(np.dstack([rgb, al*255]).astype(np.uint8),'RGBA')
LOCK = LOCK.crop(LOCK.getchannel('A').point(lambda v:255 if v>60 else 0).getbbox())
LOCK = LOCK.resize((800, round(LOCK.height*800/LOCK.width)), Image.LANCZOS)
LOCK = LOCK.crop((0,0,800,128))
LOCK.save(f'{R}/brand/cur/lockup.png')
MARK = Image.open(f'{R}/brand/logo_white.png'); MARK = MARK.crop((0,0,int(MARK.height*0.985),MARK.height))

def font(s,w):
    f = ImageFont.truetype(f'{R}/brand/Montserrat.ttf', s); f.set_variation_by_axes([w]); return f
def ease(k): k = min(max(k,0),1); return 1-(1-k)**3

def ribbons(t, strength=1.0):
    """original animation: two fans of light lines, top-left and bottom-right"""
    S = 2; im = Image.new('RGB',(W//S,H//S),BLACK); d = ImageDraw.Draw(im)
    u = np.linspace(0,1,120); grow = ease(t/1.2)
    for flip in (False, True):
        for i in range(26):
            j = i/25
            x = (u*(520+420*j) - 60) / S
            y = ((470 - 420*j)*(1-u)**2 + 60*np.sin(u*3.4 + t*1.1 + j*2.6)*(0.4+j) - 40*u + 30) / S
            if flip: x, y = W/S - x, H/S - y
            n = max(int(len(u)*min(grow*1.3 - j*0.3, 1)), 0)
            if n > 1:
                c = (int(255*strength*(0.35+0.65*(1-j))), int((55+90*(1-j))*strength*(0.35+0.65*(1-j))), 0)
                d.line(list(zip(x[:n],y[:n])), fill=c, width=2)
    return im.resize((W,H), Image.BICUBIC).convert('RGBA')

def line(im, s, y, f, fill, t, start, x=None):
    k = ease((t-start)/0.4)
    if k <= 0: return
    l = Image.new('RGBA',(W,H),(0,0,0,0)); d = ImageDraw.Draw(l)
    d.text((W//2 if x is None else x, y + (1-k)*46), s, font=f, fill=fill+(int(255*k),), anchor='ms' if x is None else 'ls')
    im.alpha_composite(l)
def fit(s, size, w, maxw=900):
    while font(size,w).getlength(s) > maxw: size -= 2
    return font(size,w)

M = {'india': dict(head=['Every','moment','deserves','a story.'], a=['Weddings.','Events.','Reels.'], price='Starting at ₹1,999'),
     'usa':   dict(head=['You capture it.','We make','it count.'],  a=['Reels.','Podcasts.','Interviews.'], price='Starting at $59')}
B = ['Brand films.','Graphics.','Animation.']

def frame(mk, t):
    c = M[mk]; india = mk=='india'; X = None if india else 90
    if t < 3.0:
        im = ribbons(t, 0.9); n = len(c['head']); step = 150; y0 = 960 - step*(n-1)//2
        for i, s in enumerate(c['head']):
            accent = i >= n-(1 if india else 2)
            line(im, s, y0+i*step, font(min(fit(h,142,800).size for h in c['head']),800), ORANGE if accent else WHITE, t, 0.1+i*(1.0/n)*1.3, X)
    elif t < 4.6:
        im = Image.new('RGBA',(W,H),ORANGE+(255,))
        for i, s in enumerate(c['a']): line(im, s, 820+i*170, fit(s,136,900), BLACK, t, 3.02+i*0.3, X)
    elif t < 6.2:
        im = ribbons(t, 0.75)
        for i, s in enumerate(B): line(im, s, 820+i*170, fit(s,128,900), ORANGE if i==2 else WHITE, t, 4.62+i*0.3, X)
    else:
        im = ribbons(t, 0.55); u = t-6.2
        k = ease(u/0.45)
        if k > 0:
            m = MARK.resize((170, round(MARK.height*170/MARK.width)), Image.LANCZOS)
            m.putalpha(m.getchannel('A').point(lambda v:int(v*k))); im.alpha_composite(m, ((W-170)//2 if india else 90, 360))
            g = LOCK.copy(); g.putalpha(g.getchannel('A').point(lambda v:int(v*k))); im.alpha_composite(g, ((W-800)//2 if india else 90, 600))
        line(im,'Professional',910,font(82,800),WHITE,u,0.15,X); line(im,'Video Editing',1010,font(82,800),WHITE,u,0.15,X)
        line(im,c['price'],1130,font(62,700),ORANGE,u,0.3,X); line(im,'1–3 Day Delivery*',1205,font(40,500),WHITE,u,0.3,X)
        line(im,'sales@diyougrowth.com',1330,font(46,600),WHITE,u,0.5,X); line(im,'diyougrowth.com',1400,font(46,600),WHITE,u,0.5,X)
        for i, s in enumerate(['*Eligible standard edits, after complete footage and approved brief,',
                               'subject to availability. Price is for standard short-form editing.',
                               'Other work is quoted by scope.']):
            line(im,s,1470+i*32,font(23,500),GREY,u,0.6,X)
    for cut in (3.0,4.6,6.2):   # short wipe on each score accent
        k = (t-(cut-0.12))/0.24
        if 0 <= k <= 1:
            x = int((W+500)*k)-250; ImageDraw.Draw(im).polygon([(x-200,0),(x+120,0),(x-60,H),(x-380,H)], fill=ORANGE if cut!=3.0 else WHITE)
    return im.convert('RGB')

for mk in sys.argv[1:]:
    v = f'{R}/out/{mk}_v.mp4'
    p = subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',v], stdin=subprocess.PIPE)
    for i in range(int(D*FPS)): p.stdin.write(frame(mk,i/FPS).tobytes())
    p.stdin.close(); assert p.wait()==0
    subprocess.run(['ffmpeg','-y','-v','error','-i',v,'-i',f'{R}/audio/{mk}_score.wav','-c:v','copy','-af','loudnorm=I=-14:TP=-1.5:LRA=9','-ar','48000','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',f'{R}/out/DIYOU_{mk}_motion_10s.mp4'], check=True)
    os.remove(v)
    Image.new('RGB',(1,1))
    frames = [frame(mk,t).resize((270,480)) for t in (1.9,4.3,5.9,9.0)]
    s = Image.new('RGB',(1100,480),(90,90,90))
    for i,f in enumerate(frames): s.paste(f,(i*277,0))
    s.save(f'{R}/work/{mk}_sheet.png')
