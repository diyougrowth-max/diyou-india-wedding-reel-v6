"""12 s original instrumental, 120 BPM, D major. All sounds synthesized; no samples, loops or existing melody."""
import numpy as np, wave
SR=48000; D=12.0; N=int(D*SR); rng=np.random.default_rng(8); m=np.zeros((N,2))
T=lambda d: np.arange(int(d*SR))/SR
hz=lambda k: 440*2**((k-69)/12)
def put(s,at,g=1.0,pan=0.0):
    i=int(at*SR); l=min(len(s),N-i)
    if l>0: m[i:i+l,0]+=s[:l]*g*np.sqrt(1-pan); m[i:i+l,1]+=s[:l]*g*np.sqrt(1+pan)
def noise(d): return rng.uniform(-1,1,int(d*SR))
def band(x,lo,hi):
    X=np.fft.rfft(x); f=np.fft.rfftfreq(len(x),1/SR); X*=1/(1+(f/hi)**6)*(1-1/(1+(f/lo)**6)); return np.fft.irfft(X,len(x))
def dhol():   t=T(.55); return np.sin(2*np.pi*(68*t+1.6*(1-np.exp(-t*28))))*np.exp(-t*7)+0.35*band(noise(.55),900,4000)*np.exp(-t*45)
def ge(f=92): t=T(.34); ph=2*np.pi*np.cumsum(f*(1+0.45*(1-np.exp(-t*18))))/SR; return np.sin(ph)*np.exp(-t*10)
def na(f=390):t=T(.14); return (np.sin(2*np.pi*f*t)+0.5*np.sin(2*np.pi*f*2.3*t))*np.exp(-t*34)+0.3*band(noise(.14),2000,7000)*np.exp(-t*60)
def clap():
    t=T(.22); x=band(noise(.22),900,3800); env=sum(np.where(t>o,np.exp(-(t-o)*75),0) for o in (0,.009,.019))+0.25*np.exp(-t*18); return x*env*1.6
def glint():  t=T(.5); return sum(np.sin(2*np.pi*f*t)*a for f,a in ((3520,1),(4699,.6),(6272,.4)))*np.exp(-t*12)
def reed(notes):                       # shehnai-like: bright harmonics, vibrato, glide between notes
    total=sum(d for _,d in notes); t=T(total); f=np.zeros_like(t); at=0.0; prev=hz(notes[0][0])
    for k,d in notes:
        i=(t>=at)&(t<at+d+1e-9); x=t[i]-at; f[i]=hz(k)+(prev-hz(k))*np.exp(-x*45); prev=hz(k); at+=d
    vib=1+0.012*np.sin(2*np.pi*5.8*t)*np.clip((t%0.5)*5,0,1); ph=2*np.pi*np.cumsum(f*vib)/SR
    s=sum(np.sin(h*ph)*a for h,a in ((1,.55),(2,.8),(3,1.0),(4,.7),(5,.55),(6,.3),(7,.22),(8,.12)))
    env=np.minimum(t/0.03,1)*np.minimum((total-t)/0.06,1); at=0.0
    for _,d in notes: env*=1-0.35*np.exp(-np.abs(t-at)*90); at+=d
    return band(s,400,5200)*env/3.2
def flute(notes):
    total=sum(d for _,d in notes); t=T(total); f=np.zeros_like(t); at=0.0; prev=hz(notes[0][0])
    for k,d in notes:
        i=(t>=at)&(t<at+d+1e-9); x=t[i]-at; f[i]=hz(k)+(prev-hz(k))*np.exp(-x*30); prev=hz(k); at+=d
    ph=2*np.pi*np.cumsum(f*(1+0.007*np.sin(2*np.pi*5*t)))/SR
    s=np.sin(ph)+0.22*np.sin(2*ph)+0.07*np.sin(3*ph)+0.09*band(noise(total),1500,6000)[:len(t)]
    return s*np.minimum(t/0.06,1)*np.minimum((total-t)/0.12,1)
def pluck(k,d=.3): t=T(d); f=hz(k); return sum(np.sin(2*np.pi*f*h*t)/h*np.exp(-t*9*h) for h in (1,2,3,4,5))
def drone(d): t=T(d); return sum(np.sin(2*np.pi*hz(k)*(1+x)*t) for k in (50,57,62) for x in (-.003,.003))/6*np.minimum(t/.4,1)*np.minimum((d-t)/.1,1)
def groove(start,end,full=True):
    b=start
    while b<end-1e-6:                  # one beat = 0.5 s, keherwa-style feel
        i=int(round((b-start)*2))%4
        put(ge() if i in (0,2) else ge(78),b,.55 if i==0 else .38)
        put(na(),b+.25,.30,.3)
        if i in (1,3): put(na(440),b+.375,.22,.3)
        if full:
            put(na(330),b,.14,-.3)
            if i in (1,3): put(clap(),b,.30)
        b+=.5
# 0-2 playful dholak pickup
for at,kind,g in ((0,'g',.5),(.25,'n',.3),(.5,'n',.35),(.75,'g',.4),(1.0,'g',.55),(1.25,'n',.35),(1.5,'n',.4),(1.625,'n',.3),(1.75,'g',.5),(1.875,'n',.4)):
    put(ge() if kind=='g' else na(),at,g,-.2 if kind=='g' else .25)
for at,k in ((0,74),(.5,78),(1.0,81),(1.5,78)): put(pluck(k),at,.14,-.25)
# 2 the reveal
put(dhol(),2.0,1.0); put(drone(8.75),2.0,.22)
groove(2.0,6.0)
put(reed([(74,.5),(76,.25),(78,.25),(81,.75),(78,.25)]),2.0,.34,.1)     # smile answer
put(reed([(83,.25),(81,.25),(78,.5),(76,.25),(74,.75)]),4.0,.26,.1)
for at in (4.0,4.5): put(clap(),at,.8); put(glint(),at,.11,.4)
for at in (5.0,5.5): put(clap(),at,.6)
put(dhol(),6.0,.9)
groove(6.0,8.0,False)
put(flute([(81,.5),(83,.25),(81,.25),(78,.5),(81,.5)]),6.0,.30,-.15)
put(dhol(),8.0,.85); put(glint(),8.0,.1)
groove(8.0,10.5)
put(flute([(86,.75),(85,.25),(83,.5),(81,.5)]),8.0,.24,-.2)
put(reed([(78,.25),(81,.25),(83,.25),(81,.25),(78,.25),(76,.5)]),9.0,.24,.2)
for k,n in enumerate([74,81,78,81]*5): put(pluck(n,.22),8.0+k*.125,.10,.35 if k%2 else -.35)
put(na(500),10.5,.3); put(na(500),10.625,.3)
m[int(10.75*SR):int(11.0*SR)]*=np.linspace(1,0,int(11.0*SR)-int(10.75*SR))[:,None]**3   # breath before the live smile
put(dhol(),11.0,1.0); put(clap(),11.0,.6); put(reed([(81,.25),(86,.75)]),11.0,.30); put(ge(),11.5,.5); put(na(),11.75,.35)
for dl,g in ((.043,.12),(.079,.09),(.131,.06)):
    k=int(dl*SR); tail=g*m[:-k,::-1].copy(); tail[:max(int(11.0*SR)-k,0)][max(int(10.9*SR)-k,0):]=0; m[k:]+=tail
m*=(np.minimum(np.arange(N)/(SR*.005),1)*np.minimum((N-np.arange(N))/(SR*.12),1))[:,None]
m=np.tanh(m/np.abs(m).max()*1.7)*.82
with wave.open('audio/score.wav','wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((m*32767).astype('<i2').tobytes())
