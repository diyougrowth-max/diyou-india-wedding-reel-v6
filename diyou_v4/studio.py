"""DIYOU V4 render system.
  python3 studio.py endcard india|usa          -> end-card still + 4 s motion draft with score
  python3 studio.py proof   india|usa          -> 9.5 s proof from footage/<market>.json
  python3 studio.py post    india|usa PHOTO    -> 1080x1350 promotional post
footage/<market>.json: {"credit": "...", "hook": {"src": "a.mp4", "in": 0},
                        "shots": [{"src": "b.mp4", "in": 1.2, "caption": "..."}, {...}]}
"""
import sys, json, subprocess, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
R = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1080, 1920, 30
NAVY, BLUE, SKY, INK, IVORY = (13,43,140), (21,101,255), (91,168,255), (17,24,39), (251,247,240)
M = {
 'india': dict(head=['Every Moment','Deserves a Story.'], price='Starting at ₹1,999',
              hook=['From raw footage to','unforgettable stories.'], bg=INK, fg=IVORY, sub=SKY, logo='logo_white.png', align='c',
              services='Events • Reels • Brand Films • Graphics • Animation',
              grade="eq=contrast=1.07:saturation=1.12:gamma=0.98,colorbalance=rm=0.03:bm=-0.03:rh=0.02:bh=-0.02,curves=all='0/0 0.25/0.22 0.75/0.79 1/0.98',vignette=PI/5"),
 'usa':   dict(head=['You Capture It.','We Make It Count.'], price='Starting at $59',
              hook=['Good footage.','Great storytelling.'], bg=IVORY, fg=INK, sub=NAVY, logo='logo_colour.png', align='l',
              services='Short-Form • Events • Commercials • Graphics • Animation',
              grade="eq=contrast=1.08:saturation=0.98,colorbalance=rs=-0.02:bs=0.025:rh=0.015:bh=-0.015,curves=all='0/0.015 0.25/0.23 0.75/0.78 1/0.985'"),
}
def font(size, wt):
    f = ImageFont.truetype(f'{R}/brand/Raleway.ttf', size); f.set_variation_by_axes([wt]); return f
def text(d, xy, s, f, fill, anchor='ls', track=0):
    kw = dict(font=f, features=['lnum'])
    if not track: d.text(xy, s, fill=fill, anchor=anchor, **kw); return
    widths = [d.textlength(c, **kw) + track for c in s]; x, y = xy
    if anchor[0] == 'm': x -= (sum(widths) - track) / 2
    for c, w in zip(s, widths): d.text((x, y), c, fill=fill, anchor='ls', **kw); x += w
def fit(d, lines, size, wt, maxw):
    while max(d.textlength(l, font=font(size, wt)) for l in lines) > maxw: size -= 2
    return font(size, wt)
def layer(): return Image.new('RGBA', (W, H), (0,0,0,0))

def endcard_layers(mk):
    """list of (appear_time, RGBA layer); contacts all on screen by 1.0 s"""
    c = M[mk]; x, a = (W//2, 'ms') if c['align']=='c' else (96, 'ls'); out = []
    def add(t, fn): l = layer(); fn(ImageDraw.Draw(l), l); out.append((t, l))
    def logo(d, l):
        g = Image.open(f"{R}/brand/{c['logo']}"); w = 640; g = g.resize((w, round(g.height*w/g.width)), Image.LANCZOS)
        l.alpha_composite(g, ((W-w)//2 if a=='ms' else 96, 360))
    add(0.0, logo)
    add(0.3, lambda d,l: (text(d,(x,760),'Professional',font(96,800),c['fg'],a), text(d,(x,866),'Video Editing',font(96,800),c['fg'],a)))
    add(0.55, lambda d,l: (text(d,(x,1010),c['price'],font(64,600),c['sub'],a), text(d,(x,1096),'1–3 Day Delivery*',font(46,500),c['fg'],a)))
    add(0.8, lambda d,l: (d.line([(x-60,1185),(x+60,1185)] if a=='ms' else [(96,1185),(216,1185)], fill=BLUE, width=4),
                          text(d,(x,1280),'sales@diyougrowth.com',font(48,600),c['fg'],a), text(d,(x,1356),'diyougrowth.com',font(48,600),c['fg'],a)))
    def notes(d, l):
        for i, s in enumerate(['*Eligible standard edits, after complete footage and approved brief,',
                               'subject to availability. Price is for standard short-form editing.',
                               'Other work is quoted by scope.']):
            text(d,(x,1438+i*34), s, font(25,500), c['fg'], a)
    add(1.0, notes)
    return out

def compose(base, layers, t):
    im = base.copy()
    for start, l in layers:
        k = min(max((t-start)/0.35, 0), 1)
        if k <= 0: continue
        e = 1 - (1-k)**3; m = l.copy(); m.putalpha(l.getchannel('A').point(lambda v: int(v*e)))
        im.alpha_composite(m, (0, round((1-e)*24)))
    return im

def writer(path):
    return subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
        '-c:v','libx264','-crf','17','-preset','medium','-pix_fmt','yuv420p',path], stdin=subprocess.PIPE)
def mux(v, a, out):
    subprocess.run(['ffmpeg','-y','-v','error','-i',v,'-i',a,'-c:v','copy','-af','loudnorm=I=-14:TP=-1.5:LRA=9',
        '-ar','48000','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',out], check=True)

def frames(src, tin, dur, vf=''):
    """cover-crop to 9:16, optional grade"""
    chain = f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}" + (',' + vf if vf else '')
    raw = subprocess.run(['ffmpeg','-v','error','-ss',str(tin),'-i',src,'-t',str(dur),'-vf',chain,'-f','rawvideo','-pix_fmt','rgb24','-'],
                         capture_output=True, check=True).stdout
    n = len(raw)//(W*H*3); need = round(dur*FPS)
    if n < need: raise SystemExit(f'{src}: only {n/FPS:.1f}s after in-point, need {dur}s')
    return np.frombuffer(raw, np.uint8, need*W*H*3).reshape(need, H, W, 3)

def scrim():
    g = np.zeros((H,W,4), np.uint8); y = np.linspace(0,1,H)
    g[...,3] = (np.clip((y-0.52)/0.38,0,1)*190).astype(np.uint8)[:,None]
    return Image.fromarray(g,'RGBA')
def title(lines, size=76, wt=750, y=1380):
    l = layer(); d = ImageDraw.Draw(l); f = fit(d, lines, size, wt, W-200)
    for i, s in enumerate(lines): text(d,(80, y+i*int(f.size*1.18)-(len(lines)-1)*int(f.size*1.18)), s, f, IVORY)
    return l
def chip(s):
    l = layer(); d = ImageDraw.Draw(l); text(d,(80,270), s.upper(), font(28,700), IVORY, track=4); return l

def proof(mk):
    c = M[mk]; cfg = json.load(open(f'{R}/footage/{mk}.json')); p = lambda s: f'{R}/footage/{s}'
    out = f'{R}/out/{mk}_proof_silent.mp4'; w = writer(out); sc = scrim()
    credit = layer(); text(ImageDraw.Draw(credit),(80,1500), cfg['credit'], font(23,500), (255,255,255,190))
    def put(arr, *ls):
        im = Image.fromarray(arr).convert('RGBA'); im.alpha_composite(sc)
        for l in ls: im.alpha_composite(l)
        im.alpha_composite(credit); w.stdin.write(im.convert('RGB').tobytes())
    h = cfg['hook']; raw = frames(p(h['src']), h.get('in',0), 3.0); fin = frames(p(h['src']), h.get('in',0), 3.0, c['grade'])
    hook = title(c['hook']); before, after = chip('Camera original'), chip('DIYOU edit · colour + sound')
    for i in range(len(raw)):
        t = i/FPS; k = min(max((t-1.1)/0.6,0),1); k = k*k*(3-2*k); x = int(k*W)
        f = raw[i].copy(); f[:, :x] = fin[i][:, :x]
        if 0 < x < W: f[:, max(x-2,0):x+2] = 250
        put(f, hook, before if k < 0.5 else after)
    for s in cfg['shots']:
        a = frames(p(s['src']), s.get('in',0), 1.6, c['grade']); cap = title([s['caption']], 62, 700)
        for i in range(len(a)):
            z = 1 + 0.035*i/len(a); cw, ch = int(W/z), int(H/z)
            f = np.asarray(Image.fromarray(a[i]).crop(((W-cw)//2,(H-ch)//2,(W+cw)//2,(H+ch)//2)).resize((W,H), Image.BICUBIC))
            put(f, cap)
    base = Image.new('RGBA',(W,H),c['bg']+(255,)); ls = endcard_layers(mk)
    for i in range(round(3.3*FPS)): w.stdin.write(compose(base, ls, i/FPS).convert('RGB').tobytes())
    w.stdin.close(); assert w.wait() == 0
    mux(out, f'{R}/audio/{mk}_score.wav', f'{R}/out/{mk}_proof.mp4'); os.remove(out)

def endcard(mk):
    base = Image.new('RGBA',(W,H),M[mk]['bg']+(255,)); ls = endcard_layers(mk)
    compose(base, ls, 9).convert('RGB').save(f'{R}/out/{mk}_endcard.png')
    out = f'{R}/out/{mk}_endcard_silent.mp4'; w = writer(out)
    for i in range(4*FPS): w.stdin.write(compose(base, ls, i/FPS).convert('RGB').tobytes())
    w.stdin.close(); assert w.wait() == 0
    subprocess.run(['ffmpeg','-y','-v','error','-ss','6.2','-i',f'{R}/audio/{mk}_score.wav','-af','afade=t=in:d=0.15','/tmp/_tail.wav'], check=True)
    mux(out, '/tmp/_tail.wav', f'{R}/out/{mk}_endcard_motion.mp4'); os.remove(out)

def post(mk, photo):
    c = M[mk]; PH = 1350; im = Image.new('RGBA',(W,PH),c['bg']+(255,))
    p = Image.open(photo).convert('RGB'); k = max(W/p.width, 800/p.height)
    p = p.resize((round(p.width*k), round(p.height*k)), Image.LANCZOS); im.paste(p.crop(((p.width-W)//2,(p.height-800)//2,(p.width+W)//2,(p.height+800)//2)),(0,0))
    d = ImageDraw.Draw(im); head = [s.upper() for s in c['head']]; f = fit(d, head, 62, 800, W-144)
    for i, s in enumerate(head): text(d,(72,885+i*72), s, f, c['fg'])
    text(d,(72,1028),'Professional Video Editing & Creative Design', font(32,600), c['sub'])
    text(d,(72,1076), c['services'], fit(d,[c['services']],28,500,W-144), c['fg'])
    text(d,(72,1150), c['price'], font(46,800), c['fg']); text(d,(72,1194),'1–3 Day Delivery*', font(28,500), c['fg'])
    g = Image.open(f"{R}/brand/{c['logo']}"); g = g.resize((300, round(g.height*300/g.width)), Image.LANCZOS); im.alpha_composite(g,(W-372,1125))
    text(d,(72,1262),'sales@diyougrowth.com   |   diyougrowth.com', font(30,600), c['fg'])
    text(d,(72,1310),'*Eligible standard edits after complete footage + approved brief. Standard short-form; other work quoted by scope.', fit(d,['*Eligible standard edits after complete footage + approved brief. Standard short-form; other work quoted by scope.'],21,500,W-144), c['fg'])
    im.convert('RGB').save(f'{R}/out/{mk}_post.png')

if __name__ == '__main__':
    {'endcard':endcard, 'proof':proof, 'post':post}[sys.argv[1]](*sys.argv[2:])
