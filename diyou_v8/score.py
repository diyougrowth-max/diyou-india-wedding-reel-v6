"""30 s original piece, 120 BPM (60 beats). Shehnai, claps, percussion: FluidR3 GM samples (MIT). Dhol: modelled in code."""
import numpy as np, wave, subprocess, mido, json
SR=48000; D=30.0; N=int(D*SR); rng=np.random.default_rng(30)
TPB=480; t2k=lambda s:int(round(s*2*TPB))
CONTACT=json.load(open('work/claps.json'))                      # reel times where her hands actually meet
def stem(name,events,program=None,ch=0,reverb=0.3):
    mf=mido.MidiFile(ticks_per_beat=TPB); tr=mido.MidiTrack(); mf.tracks.append(tr)
    ev=[(0,0,mido.Message('control_change',channel=ch,control=c,value=v)) for c,v in ((91,int(reverb*127)),(101,0),(100,0),(6,2))]
    if program is not None: ev.append((0,0,mido.Message('program_change',channel=ch,program=program)))
    for e in events: ev+=e(ch)
    ev.sort(key=lambda e:(e[0],e[1])); last=0
    for k,_,m in ev: m.time=max(k-last,0); last=max(k,last); tr.append(m)
    mf.save(f'audio/{name}.mid')
    subprocess.run(['fluidsynth','-ni','-q','-g','0.8','-r',str(SR),'-F',f'audio/{name}.wav','/usr/share/sounds/sf2/FluidR3_GM.sf2',f'audio/{name}.mid'],check=True,stdout=subprocess.DEVNULL)
    with wave.open(f'audio/{name}.wav') as w: x=np.frombuffer(w.readframes(w.getnframes()),'<i2').reshape(-1,2)/32768
    x=np.pad(x,((0,max(N-len(x),0)),(0,0)))[:N]; return x/max(np.abs(x).max(),1e-6)
def note(at,dur,key,vel=100,human=0.008):
    at=max(at+rng.uniform(-human,human),0); vel=int(np.clip(vel+rng.integers(-7,8),1,127))
    def f(ch): return [(t2k(at),2,mido.Message('note_on',channel=ch,note=key,velocity=vel)),(t2k(at+dur)-6,1,mido.Message('note_off',channel=ch,note=key))]
    return f
def reed_note(at,dur,key,vel=104,scoop=None):                    # breath swell, scoop into pitch, delayed vibrato
    at=max(at+rng.uniform(-.012,.012),0); sc=scoop if scoop is not None else (rng.uniform(.3,.8) if dur>=.25 else 0)
    rate=rng.uniform(5.4,6.4); depth=rng.uniform(.18,.32) if dur>=.45 else 0
    def f(ch):
        a,b=t2k(at),t2k(at+dur)-4; out=[(a,2,mido.Message('note_on',channel=ch,note=key,velocity=int(np.clip(vel+rng.integers(-6,7),1,127)))),(b,1,mido.Message('note_off',channel=ch,note=key))]
        for k in range(a,b,12):
            s=(k-a)/(2*TPB); bend=-sc*np.exp(-s*26)+depth*np.sin(2*np.pi*rate*s)*min(max(s-.14,0)*5,1)
            out.append((k,1,mido.Message('pitchwheel',channel=ch,pitch=int(np.clip(bend/2*8191,-8191,8191)))))
            x=s/max(dur,.1); out.append((k,1,mido.Message('control_change',channel=ch,control=11,value=int(np.clip(92+35*np.sin(np.pi*min(x*1.2,1))-10*max(x-.85,0)*5,40,127)))))
        return out
    return f
mel=[]
def line(at,seq,vel=104):
    for key,dur,*o in seq:
        if key: mel.append(reed_note(at,dur,key,vel,o[0] if o else None))
        at+=dur
line(5.0,[(74,.125),(76,.125),(78,.25),(81,.75,1.2),(83,.125),(81,.125),(78,.5)])                       # A: call
line(7.0,[(0,.5),(78,.25),(81,.25),(83,.25),(81,.75)],90)                                               # room for the clap
line(9.0,[(86,.75,2.0),(84,.125),(83,.125),(81,.25),(83,.25),(81,.25),(78,.25),(76,.5),(78,.25),(74,.75)],108) # answer to the turn
line(12.0,[(81,.5,1.0),(86,1.25,2.0),(84,.125),(83,.125)],112)                                          # poster
line(14.0,[(81,.25),(83,.125),(84,.125),(86,.5),(84,.25),(83,.25),(81,.5),(78,.25),(81,.25),(83,.5),(0,.4)],100)
line(17.0,[(86,.25),(88,.25),(86,.5,1.0),(83,.25),(81,.25),(83,.5),(81,.25),(78,.25),(76,.25),(78,.25),(81,1.0,.8)],108)
line(21.0,[(0,.25),(83,.25),(84,.25),(86,.25)],100)
line(22.0,[(88,.75,1.5),(86,.25),(84,.25),(83,.25),(81,.5),(83,.25),(78,.25),(76,.5)],102)              # C: resolve
line(25.0,[(78,1.0,.6),(81,.5),(78,.5),(0,.5),(76,.5),(78,.25),(76,.25),(74,.75),(0,.0)],76)           # soft under the offer
line(29.0,[(74,.75,1.0)],104)
drone=[note(a,d,k,v,0) for a,d,v in ((3.0,2.0,34),(5.0,11.5,42),(17.0,8.0,42),(25.0,4.9,40)) for k in (50,57)]
claps=[note(t,.12,39,127,0) for t in CONTACT]
claps+=[note(b,.1,39,int(72+rng.integers(-10,14))) for s,e in ((10.0,12.0),(17.0,22.0),(22.0,24.5)) for b in np.arange(s+.5,e,1.0)]
claps+=[note(29.0,.12,39,110)]
def shaker(s,e,soft=1.0): return [note(t,.06,54,int((80 if i%4==2 else 46)*soft)) for i,t in enumerate(np.arange(s,e-1e-6,.125))]
perc=shaker(5,12)+shaker(14,16.5,.8)+shaker(17,25)+shaker(25,29,.55)
perc+=[note(t,.4,49,v,0) for t,v in ((5.0,74),(12.0,66),(17.0,82),(29.0,70))]
perc+=[note(t,.1,37,62) for s,e in ((5.25,12),(17.25,22)) for t in np.arange(s,e,.5)]
toms=[note(t,.2,k,v) for t,k,v in ((4.5,45,64),(4.625,45,78),(4.75,43,96),(4.875,41,112),(11.625,47,74),(11.75,45,92),(11.875,43,110),
      (16.625,45,70),(16.75,43,92),(16.875,41,116),(21.5,47,70),(21.625,45,82),(21.75,43,96),(21.875,41,112))]
jingle=[note(t,.3,k,66) for t in CONTACT+[12.0,12.5,15.0,16.0] for k in (96,100)]
reed=stem('shehnai',mel,111,reverb=.38); dr=stem('drone',drone,111,reverb=.5); cl=stem('claps',claps,ch=9,reverb=.22)
pc=stem('perc',perc,ch=9,reverb=.2); tm=stem('toms',toms,117,reverb=.3); jg=stem('jingle',jingle,112,reverb=.4)
def band(x,lo,hi):
    X=np.fft.rfft(x); f=np.fft.rfftfreq(len(x),1/SR); X*=1/(1+(f/hi)**6)*(1-1/(1+(f/lo)**6)); return np.fft.irfft(X,len(x))
def bass(v):
    t=np.arange(int(.6*SR))/SR; f0=rng.uniform(70,75); ph=2*np.pi*np.cumsum(f0*(1+.55*np.exp(-t*22)*v))/SR
    x=np.sin(ph)*np.exp(-t*6.5)+.35*np.sin(1.59*ph)*np.exp(-t*11)+.18*np.sin(2.3*ph)*np.exp(-t*17)
    return np.tanh((x+.5*band(rng.uniform(-1,1,len(t)),60,900)*np.exp(-t*55))*1.6)*v
def treble(v,f0=None):
    f0=f0 or rng.uniform(318,342); t=np.arange(int(.18*SR))/SR
    x=sum(np.sin(2*np.pi*f0*m*t+rng.uniform(0,6))*a*np.exp(-t*d*rng.uniform(.85,1.2)) for m,a,d in ((1,.8,26),(1.59,.55,34),(2.14,.4,40),(2.65,.25,50),(3.6,.2,60)))
    return (x+1.3*band(rng.uniform(-1,1,len(t)),1800,8000)*np.exp(-t*85))*v*.6
dh=np.zeros((N,2))
def hit(kind,at,v,g=1.0):
    s=(bass if kind=='b' else treble)(np.clip(v*rng.uniform(.88,1.12),0,1.1)); p=.15 if kind=='t' else -.15
    i=max(int((at+rng.uniform(-.005,.006))*SR),0); l=min(len(s),N-i)
    if l>0: dh[i:i+l,0]+=s[:l]*g*(1-p); dh[i:i+l,1]+=s[:l]*g*(1+p)
def seq(t0,pat):
    for off,k,v in pat: hit(k,t0+off,v)
# 0-3 playful dholak pickup from the first frame
for bar in (0.0,1.0,2.0):
    seq(bar,[(0,'b',.55),(.25,'t',.45),(.375,'t',.3),(.5,'t',.55),(.667,'t',.3),(.75,'b',.45)])
for t in (3.0,3.5,4.0): hit('t',t,.3); hit('b',t+.25,.22)                                              # thinned for "Original"
CHAAL=[[(0,'b',1.0),(0,'t',.6),(.167,'t',.36),(.333,'t',.55),(.5,'t',.85),(.667,'t',.35),(.833,'b',.7),(.833,'t',.45)],
       [(0,'b',.9),(.167,'t',.45),(.333,'t',.5),(.5,'t',.8),(.5,'b',.45),(.833,'b',.75),(.833,'t',.5)],
       [(0,'b',1.0),(.25,'t',.4),(.333,'t',.55),(.5,'t',.9),(.667,'b',.5),(.75,'t',.4),(.833,'t',.55)],
       [(0,'b',.95),(0,'t',.5),(.333,'b',.55),(.333,'t',.6),(.5,'t',.8),(.667,'t',.45),(.75,'t',.4),(.833,'b',.8)]]
def groove(s,e,order,g=1.0):
    for n,bar in enumerate(np.arange(s,e-1e-6,1.0)): seq(bar,[(o,k,v*g) for o,k,v in CHAAL[order[n%len(order)]] if bar+o<e])
groove(5,11.5,[0,1,0,2,0,3,1]); groove(14,16.5,[1,2,1],.85); groove(17,22,[0,2,3,1,0]); groove(22,25,[1,0,1],.85); groove(25,29,[1],.5)
for t,v in ((5.0,1.0),(9.0,.9),(12.0,1.0),(12.5,1.0),(15.0,.85),(16.0,.85),(17.0,1.0),(29.0,1.0)): hit('b',t,v); hit('t',t,v)
for i,t in enumerate((13.0,13.25,13.5,13.625,13.75,13.875)): hit('t',t,.35+i*.1)
hit('b',13.0,.6); hit('b',13.5,.6)
dh/=np.abs(dh).max()
mix=.62*dh+.46*reed+.065*dr+.34*cl+.14*pc+.32*tm+.08*jg
g=np.ones(N)
def ramp(a,b,v0,v1): i,j=int(a*SR),int(b*SR); g[i:j]=np.linspace(v0,v1,j-i)
ramp(3.0,3.1,1,.6); g[int(3.1*SR):int(4.45*SR)]=.6; ramp(4.45,5.0,.6,1)
ramp(16.6,16.86,1,.35); g[int(16.86*SR):int(17.0*SR)]=.35
ramp(24.9,25.2,1,.7); g[int(25.2*SR):int(28.95*SR)]=.7; ramp(28.95,29.0,.7,1); ramp(29.35,30.0,1,0)
mix*=g[:,None]*np.minimum(np.arange(N)/(SR*.004),1)[:,None]
mix=np.tanh(mix/np.abs(mix).max()*2.0)*.8
with wave.open('audio/score.wav','wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype('<i2').tobytes())
