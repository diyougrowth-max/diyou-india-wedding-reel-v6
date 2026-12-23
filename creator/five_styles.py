"""'One clip. Five styles.' Same three seconds of one stock clip, five edits and five sounds."""
import subprocess, wave, os, numpy as np, mido
from PIL import Image, ImageDraw, ImageFont, ImageFilter
SRC='../diyou_v5/footage/podcast.mp4'; FONT='../diyou_v5/footage/Montserrat.ttf'
W,H=1080,1920; FPS=24000/1001; SEG=72; T=SEG/FPS; START=3.0; SR=48000
ORANGE=(255,121,0); WHITE=(255,255,255); CREAM=(246,240,230)
def font(s,w=800):
    f=ImageFont.truetype(FONT,s); f.set_variation_by_axes([w]); return f
def read(vf,n=SEG+24):
    p=subprocess.run(['ffmpeg','-v','error','-ss',str(START),'-i',SRC,'-vf',vf,'-frames:v',str(n),'-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True)
    a=np.frombuffer(p.stdout,np.uint8).reshape(-1,720,1280,3); return [Image.fromarray(x) for x in a]
raw=read('null')
grade={'film':"eq=contrast=1.08:saturation=0.95:gamma=1.12,colorbalance=rs=-0.08:bs=0.10:rh=0.07:bh=-0.07",
 'comedy':"eq=brightness=0.04:saturation=1.45:gamma=1.3:contrast=1.05",
 'vlog':"eq=brightness=0.03:saturation=1.15:gamma=1.3,colorbalance=rm=0.06:bm=-0.05:rh=0.03",
 'brand':"eq=brightness=0.02:saturation=0.85:gamma=1.22:contrast=1.04",
 'hype':"eq=contrast=1.28:saturation=1.25:gamma=1.15,unsharp=5:5:1.0"}
G={k:read(v+",hqdn3d=1.5") for k,v in grade.items()}
def crop(im,cx=288,cy=330,h=720,size=(W,H)):
    w=h*size[0]/size[1]; x=min(max(cx-w/2,0),1280-w); y=min(max(cy-h/2,0),720-h)
    return im.resize(size,Image.LANCZOS,box=(x,y,x+w,y+h)).filter(ImageFilter.UnsharpMask(2,60,3))
def text(d,xy,s,size,fill=WHITE,weight=800,anchor='mm',stroke=0,sf=(0,0,0)):
    d.text(xy,s,font=font(size,weight),fill=fill,anchor=anchor,stroke_width=stroke,stroke_fill=sf)
def chrome(im,label=None):
    o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o)
    d.rounded_rectangle([56,186,574,242],radius=28,fill=(0,0,0,200)); text(d,(315,214),'Editing demo • Stock footage',28,weight=700)
    d.rounded_rectangle([774,184,1016,244],radius=14,fill=(0,0,0,220)); text(d,(895,212),'DIYOU Growth',29); d.rectangle([794,234,996,238],fill=ORANGE)
    if label:
        w=font(46,900).getlength(label); d.rounded_rectangle([540-w/2-34,1500,540+w/2+34,1590],radius=45,fill=ORANGE+(255,)); text(d,(540,1545),label,46,(0,0,0),900)
    return Image.alpha_composite(im.convert('RGBA'),o).convert('RGB')
ease=lambda k: k*k*(3-2*k)
def s_raw(i):
    im=Image.new('RGB',(W,H),(14,14,14)); im.paste(raw[i].resize((1080,608),Image.LANCZOS),(0,656))
    d=ImageDraw.Draw(im); text(d,(540,520),'The raw clip',64); text(d,(540,1360),'No edit. No sound design.',40,(190,190,190),600); return chrome(im)
def s_film(i):
    k=i/SEG; im=crop(G['film'][i],286,320,700-70*ease(k))
    y,x=np.mgrid[0:H,0:W]; v=1-0.55*np.clip(((x-540)/760)**2+((y-900)/1250)**2-0.15,0,1)
    im=Image.fromarray((np.asarray(im)*v[...,None]).astype(np.uint8)); d=ImageDraw.Draw(im)
    d.rectangle([0,0,W,300],fill=(0,0,0)); d.rectangle([0,1640,W,H],fill=(0,0,0))
    if i>14: text(d,(540,1420),'T H E   C O N V E R S A T I O N',36,(235,225,205),500)
    return chrome(im,'FILM')
def s_comedy(i):
    step=[(0,720,288,330),(18,470,282,250),(36,720,288,330),(48,330,280,215)]
    _,h,cx,cy=[s for s in step if s[0]<=i][-1]; j=min(i,48+0) if i>=48 else i
    im=crop(G['comedy'][j],cx,cy,h); d=ImageDraw.Draw(im)
    if i>=18: text(d,(540,1330),['','ZOOM.','CUT.','FREEZE.'][sum(i>=s for s,*_ in step)-1],150,(255,226,40),900,stroke=12)
    return chrome(im,'COMEDY')
def s_vlog(i):
    k=i/SEG; im=crop(G['vlog'][i],288+10*np.sin(i/9),325+6*np.sin(i/7),690-30*k)
    card=Image.new('RGB',(W,H),CREAM); card.paste(im.resize((984,1750),Image.LANCZOS),(48,48)); d=ImageDraw.Draw(card)
    d.rounded_rectangle([96,1300,636,1400],radius=20,fill=CREAM); text(d,(366,1350),'studio day',54,(40,30,25),700)
    n=int(min(i/40,1)*len('new episode, who dis')); text(d,(96,1440),'new episode, who dis'[:n],44,WHITE,700,'lm',5)
    return chrome(card,'VLOG')
def s_brand(i):
    k=ease(i/SEG); im=Image.new('RGB',(W,H),CREAM)
    pic=crop(G['brand'][i],290,330,700-30*k,(900,1100)); im.paste(pic,(90,300)); d=ImageDraw.Draw(im)
    if i>8: text(d,(90,1650),'Your voice.',80,(25,22,20),300,'lm')
    if i>28: text(d,(90,1750),'Clearly.',80,(25,22,20),800,'lm'); d.rectangle([92,1800,92+int(200*min((i-28)/20,1)),1806],fill=ORANGE)
    o=chrome(im,None); d=ImageDraw.Draw(o); text(d,(990,1440),'BRAND AD',34,(25,22,20),800,'rm'); return o
def s_hype(i):
    j=int(np.interp(i,[0,18,30,48,60,SEG],[0,30,36,66,70,90]))                    # speed ramps
    beat=(i%12)/12; h=610+70*ease(min(beat*2,1)) if i<60 else 520
    sh=(np.sin(i*2.7)*7*(1-beat), np.cos(i*3.1)*5*(1-beat))
    im=crop(G['hype'][j],286+sh[0],300+sh[1],h)
    r,g,b=im.split()
    if beat<0.17: r=r.transform(r.size,Image.AFFINE,(1,0,14,0,1,0)); b=b.transform(b.size,Image.AFFINE,(1,0,-14,0,1,0))
    im=Image.merge('RGB',(r,g,b)); t=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(t)
    d.polygon([(0,1180),(W,1060),(W,1360),(0,1480)],fill=ORANGE+(235,))
    text(d,(540,1270),['ON','AIR','ON AIR'][min(i//24,2)],190,(0,0,0),900)
    t=t.transform((W,H),Image.AFFINE,(1,0.18,-200,0,1,0)); im=Image.alpha_composite(im.convert('RGBA'),t).convert('RGB')
    return chrome(im,'HYPE')
STYLES=[s_film,s_comedy,s_vlog,s_brand,s_hype]; NAMES=['FILM','COMEDY','VLOG','BRAND','HYPE']
def s_end(i):
    im=Image.new('RGB',(W,H),(0,0,0))
    for n,k in enumerate(['film','comedy','vlog','brand','hype']):
        a=ease(min(max((i-n*3)/10,0),1))
        if a<=0: continue
        x=int((a-1)*W); y=270+n*200
        im.paste(crop(G[k][min(i,SEG)],320,232,142,(1080,192)),(x,y)); d=ImageDraw.Draw(im)
        w=font(34,900).getlength(NAMES[n]); d.rounded_rectangle([x+40,y+70,x+88+w,y+124],radius=27,fill=ORANGE); text(d,(x+64,y+97),NAMES[n],34,(0,0,0),900,'lm')
    d=ImageDraw.Draw(im); text(d,(540,1340),'Which one is yours?',72)
    if i>16:
        d.rounded_rectangle([250,1420,830,1540],radius=60,fill=ORANGE); text(d,(540,1480),'DM  EDIT',68,(0,0,0),900)
    text(d,(540,1610),'Send us one raw clip.',42,(225,225,225),600); text(d,(540,1680),'diyougrowth.com',40,(225,225,225),600)
    return chrome(im)
HOOK=29
timeline=[]
for i in range(HOOK):
    im=crop(G['film'][40],286,320,640-40*i/HOOK); o=chrome(im); d=ImageDraw.Draw(o); text(d,(540,1330),'One clip.',130,stroke=8); 
    if i>=12: text(d,(540,1480),'Five edits.',130,ORANGE,900,stroke=8)
    timeline.append(o)
timeline+=[s_raw(i) for i in range(SEG)]
for f in STYLES: timeline+=[f(i) for i in range(SEG)]
timeline+=[s_end(i) for i in range(96)]
# ---- sound: one bed per style, sampled instruments (FluidR3 GM, MIT) ----
starts={}; t=HOOK/FPS
for n in ['raw','film','comedy','vlog','brand','hype','end']: starts[n]=t; t+=SEG/FPS
D=len(timeline)/FPS; N=int(D*SR); mix=np.zeros((N,2)); rng=np.random.default_rng(5)
def part(events,program=0,drum=False,dur=4.0,gain=1.0,at=0.0):
    mf=mido.MidiFile(ticks_per_beat=480); tr=mido.MidiTrack(); mf.tracks.append(tr); ch=9 if drum else 0
    ev=[] if drum else [(0,mido.Message('program_change',channel=ch,program=program))]
    for s,l,k,v in events:
        ev+=[(int(s*960),mido.Message('note_on',channel=ch,note=k,velocity=v)),(int((s+l)*960),mido.Message('note_off',channel=ch,note=k))]
    ev.sort(key=lambda e:e[0]); last=0
    for k,m in ev: m.time=k-last; last=k; tr.append(m)
    mf.save('work/p.mid'); subprocess.run(['fluidsynth','-ni','-q','-g','0.8','-r',str(SR),'-F','work/p.wav','/usr/share/sounds/sf2/FluidR3_GM.sf2','work/p.mid'],check=True,stdout=subprocess.DEVNULL)
    with wave.open('work/p.wav') as w: x=np.frombuffer(w.readframes(w.getnframes()),'<i2').reshape(-1,2)/32768
    x=x[:int(dur*SR)]; x=x/max(np.abs(x).max(),1e-6)*gain
    fade=min(len(x),int(.08*SR)); x[-fade:]*=np.linspace(1,0,fade)[:,None]
    i=int(at*SR); l=min(len(x),N-i); mix[i:i+l]+=x[:l]
hit=[(0,.6,36,127),(0,1.2,49,100),(0,.6,41,110)]
part(hit,drum=True,dur=1.1,gain=.8,at=0)
tone=np.convolve(rng.standard_normal(int(T*SR)),np.ones(40)/40,'same'); a=int(starts['raw']*SR); mix[a:a+len(tone)]+=np.stack([tone,tone],1)*0.04
part([(0,3,k,80) for k in (38,45,57,62)]+[(1.5,1.5,65,90),(1.5,1.5,69,80)],48,dur=T,gain=.6,at=starts['film']); part([(0,1,36,100),(1.5,1,36,115)],drum=True,dur=T,gain=.5,at=starts['film'])
part([(b*.25,.12,k,95) for b,k in enumerate([72,76,79,76,74,77,81,77,72,76,79,84])],45,dur=T,gain=.6,at=starts['comedy']); part([(.75,.2,76,110),(1.5,.2,77,110),(2.0,.2,76,120),(2.0,.8,49,70)],drum=True,dur=T,gain=.55,at=starts['comedy'])
part([(b*.25,.3,k,80+(b%2)*15) for b,k in enumerate([60,64,67,72,67,64,65,69,72,77,72,69])],25,dur=T,gain=.6,at=starts['vlog']); part([(b*.5,.1,39 if b%2 else 36,80) for b in range(6)]+[(b*.25,.05,42,50) for b in range(12)],drum=True,dur=T,gain=.4,at=starts['vlog'])
part([(0,1.5,k,62) for k in (53,60,64,69)]+[(1.5,1.5,k,58) for k in (55,62,67,71)]+[(.5,.5,76,60),(1.0,.5,77,55),(2.0,.9,79,62)],0,dur=T,gain=.5,at=starts['brand'])
part([(b*.5,.2,36,127) for b in range(6)]+[(b*.5+.25,.1,38,115) for b in range(6)]+[(b*.125,.05,42,70) for b in range(24)]+[(0,1,49,110),(2.5,.5,49,110)],drum=True,dur=T,gain=.75,at=starts['hype'])
part([(b*.5,.3,k,120) for b,k in enumerate([50,50,53,55,57,62])],61,dur=T,gain=.45,at=starts['hype'])
part(hit+[(.5,.5,36,110),(1.0,.5,36,110),(1.5,1.5,49,120),(1.5,.6,36,127)],drum=True,dur=4,gain=.7,at=starts['end']); part([(1.5,2,k,100) for k in (50,57,62,66)],61,dur=4,gain=.45,at=starts['end'])
mix=np.tanh(mix*1.2)*.8
with wave.open('work/mix.wav','wb') as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype('<i2').tobytes())
p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','24000/1001','-i','-','-i','work/mix.wav',
    '-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-af','loudnorm=I=-14:TP=-3:LRA=11,alimiter=limit=0.6:level=false',
    '-ar','48000','-c:a','aac','-b:a','224k','-shortest','-movflags','+faststart','out/DIYOU_one_clip_five_edits.mp4'],stdin=subprocess.PIPE)
for im in timeline: p.stdin.write(im.tobytes())
p.stdin.close(); assert p.wait()==0
picks=[5,20,60]+[HOOK+SEG*n+40 for n in range(1,6)]+[HOOK+SEG*2+60,len(timeline)-2]
s=Image.new('RGB',(5*360,2*640))
for n,i in enumerate(picks): s.paste(timeline[i].resize((360,640)),((n%5)*360,(n//5)*640))
s.save('work/sheet.png'); print(len(timeline),len(timeline)/FPS)
