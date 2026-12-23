"""12 s original piece, 120 BPM. Shehnai, claps, tambourine, tom: FluidR3 GM samples (MIT licence). Dhol: modelled in code."""
import numpy as np, wave, subprocess, mido
SR=48000; D=12.0; N=int(D*SR); rng=np.random.default_rng(12)
TPB=480; t2k=lambda s:int(round(s*2*TPB))                      # 120 BPM
def stem(name,events,program=None,ch=0,reverb=0.3):
    mf=mido.MidiFile(ticks_per_beat=TPB); tr=mido.MidiTrack(); mf.tracks.append(tr)
    ev=[(0,0,mido.Message('control_change',channel=ch,control=91,value=int(reverb*127)))]
    if program is not None: ev.append((0,0,mido.Message('program_change',channel=ch,program=program)))
    ev+=[(0,0,mido.Message('control_change',channel=ch,control=c,value=v)) for c,v in ((101,0),(100,0),(6,2))]
    for e in events: ev+=e(ch)
    ev.sort(key=lambda e:(e[0],e[1])); last=0
    for k,_,m in ev: m.time=max(k-last,0); last=max(k,last); tr.append(m)
    mf.save(f'audio/{name}.mid')
    subprocess.run(['fluidsynth','-ni','-q','-g','0.8','-r',str(SR),'-F',f'audio/{name}.wav','/usr/share/sounds/sf2/FluidR3_GM.sf2',f'audio/{name}.mid'],check=True,stdout=subprocess.DEVNULL)
    with wave.open(f'audio/{name}.wav') as w: x=np.frombuffer(w.readframes(w.getnframes()),'<i2').reshape(-1,2)/32768
    x=np.pad(x,((0,max(N-len(x),0)),(0,0)))[:N]; return x/max(np.abs(x).max(),1e-6)
def note(at,dur,key,vel=100,scoop=0.0,vib=0.0):
    def f(ch):
        a,b=t2k(at),t2k(at+dur)-6; out=[(a,2,mido.Message('note_on',channel=ch,note=key,velocity=vel)),(b,1,mido.Message('note_off',channel=ch,note=key))]
        for k in range(a,b,12):                                  # meend: scoop into the note, then vibrato
            s=(k-a)/(2*TPB); bend=-scoop*np.exp(-s*26)+vib*np.sin(2*np.pi*6*s)*min(max(s-0.12,0)*6,1)
            out.append((k,1,mido.Message('pitchwheel',channel=ch,pitch=int(np.clip(bend/2*8191,-8191,8191)))))
        return out
    return f
# --- shehnai melody (D, with a flat 7th): call, answer, climax, resolve
mel=[]
def line(at,seq,vel=104):
    for key,dur,*o in seq:
        sc,vb=(o+[0,0])[:2] if o else (0.5 if dur>=0.25 else 0.0, 0.22 if dur>=0.45 else 0.0)
        mel.append(note(at,dur,key,vel,sc,vb)); at+=dur
line(2.0,[(74,.125),(76,.125),(78,.25),(81,.75,1.2,0.3),(83,.125),(81,.125),(78,.25),(76,.25)])
line(4.0,[(78,.25),(81,.25),(83,.125),(81,.125),(78,.25),(76,.25),(78,.25),(74,.5)],96)
line(6.0,[(86,1.0,2.0,0.35),(84,.125),(83,.125),(81,.25),(83,.25),(81,.25)],112)
line(8.0,[(81,.25),(83,.125),(84,.125),(86,.5),(84,.125),(83,.125),(81,.25),(78,.25),(81,.25),(83,.25),(86,.25),(88,.25),(86,.25),(83,.25),(81,.25)],108)
line(11.0,[(81,.125),(83,.125),(86,.75,2.0,0.35)],116)
drone=[note(2.0,8.7,k,44) for k in (50,57)]
claps=[note(at,.1,39,v) for at,v in [(x,88) for x in (2.5,3.5,6.5,7.5,8.5,9.5,10.5)]+[(4.0,127),(4.48,127),(5.0,112),(5.5,112),(11.0,120),(11.5,100)]]
perc=[note(2+i*.125,.08,54,86 if i%4==2 else 52) for i in range(68) if 2+i*.125<10.5]+[note(at,.3,49,v) for at,v in ((2.0,70),(8.0,80),(11.0,78))]
perc+=[note(at,.1,37,70) for at in np.arange(4.25,10.5,0.5)]
toms=[note(at,.2,k,v) for at,k,v in ((1.5,45,70),(1.625,45,80),(1.75,43,95),(1.875,41,110),(7.5,47,80),(7.625,45,90),(7.75,43,105),(7.875,41,120))]
jingle=[note(at,.3,k,70) for at in (4.0,4.48,8.0,9.0,10.0) for k in (96,100)]
reed=stem('shehnai',mel,111,reverb=.35); dr=stem('drone',drone,111,reverb=.5); cl=stem('claps',claps,ch=9,reverb=.25)
pc=stem('perc',perc,ch=9,reverb=.2); tm=stem('toms',toms,117,reverb=.3); jg=stem('jingle',jingle,112,reverb=.4)
# --- dhol: two heads, inharmonic membrane modes plus stick noise
def band(x,lo,hi):
    X=np.fft.rfft(x); f=np.fft.rfftfreq(len(x),1/SR); X*=1/(1+(f/hi)**6)*(1-1/(1+(f/lo)**6)); return np.fft.irfft(X,len(x))
def bass(v=1.0):
    t=np.arange(int(.6*SR))/SR; f=72*(1+0.55*np.exp(-t*22)*v); ph=2*np.pi*np.cumsum(f)/SR
    x=np.sin(ph)*np.exp(-t*6.5)+0.35*np.sin(1.59*ph)*np.exp(-t*11)+0.18*np.sin(2.3*ph)*np.exp(-t*17)
    return np.tanh((x+0.5*band(rng.uniform(-1,1,len(t)),60,900)*np.exp(-t*55))*1.6)*v
def treble(v=1.0,f0=330):
    t=np.arange(int(.18*SR))/SR
    x=sum(np.sin(2*np.pi*f0*m*t+rng.uniform(0,6))*a*np.exp(-t*d) for m,a,d in ((1,.8,26),(1.59,.55,34),(2.14,.4,40),(2.65,.25,50),(3.6,.2,60)))
    return (x+1.3*band(rng.uniform(-1,1,len(t)),1800,8000)*np.exp(-t*85))*v*0.6
dh=np.zeros((N,2))
def hit(s,at,g,pan):
    i=int((at+rng.uniform(-.003,.003))*SR); i=max(i,0); l=min(len(s),N-i)
    if l>0: dh[i:i+l,0]+=s[:l]*g*(1-pan); dh[i:i+l,1]+=s[:l]*g*(1+pan)
for at,k,v in ((0,'b',.6),(.25,'t',.4),(.375,'t',.3),(.5,'t',.55),(.75,'b',.5),(.875,'t',.35),(1.0,'b',.7),(1.25,'t',.5),(1.375,'t',.35),(1.5,'t',.6)):
    hit(bass(v) if k=='b' else treble(v),at,1,.15 if k=='t' else -.15)
for bar in np.arange(2.0,10.0,1.0):                              # bhangra-style chaal, swung off-beats
    for off,k,v in ((0,'b',1.0),(0,'t',.6),(.167,'t',.38),(.333,'t',.55),(.5,'t',.85),(.667,'t',.35),(.833,'b',.7),(.833,'t',.45)):
        if 7.5<=bar+off<8.0: continue
        hit(bass(v) if k=='b' else treble(v),bar+off,1,.15 if k=='t' else -.15)
for i,at in enumerate(np.arange(10.0,10.625,.125)): hit(treble(.45+i*.1),at,1,.1)
for at in (2.0,6.0,8.0,9.0,10.0,11.0): hit(bass(1.0),at,.9,0); hit(treble(1.0,300),at,.8,0)
for at,v in ((11.5,.8),(11.75,.6)): hit(bass(v),at,1,0); hit(treble(v),at,1,.1)
dh/=np.abs(dh).max()
mix=0.62*dh+0.50*reed+0.07*dr+0.36*cl+0.16*pc+0.34*tm+0.09*jg
g=np.ones(N); a,b=int(10.72*SR),int(10.98*SR); g[a:b]=np.linspace(1,0.02,b-a)**2; g[b:int(11.0*SR)]=0.0004
mix*=g[:,None]*(np.minimum(np.arange(N)/(SR*.004),1)*np.minimum((N-np.arange(N))/(SR*.15),1))[:,None]
mix=np.tanh(mix/np.abs(mix).max()*2.1)*.8
with wave.open('audio/score.wav','wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix*32767).astype('<i2').tobytes())
