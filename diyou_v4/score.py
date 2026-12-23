"""Original synthesized scores (no samples, no third-party audio). 10 s, cut points at 1.1, 3.0, 4.6, 6.2 s."""
import numpy as np, wave, os
R = os.path.dirname(os.path.abspath(__file__)); SR = 48000; D = 10.0; rng = np.random.default_rng(7)
def t_(d): return np.arange(int(d*SR))/SR
def hz(n): return 440*2**((n-69)/12)
def put(m, sig, at, g=1.0, pan=0.0):
    i = int(at*SR); n = min(len(sig), len(m)-i)
    if n > 0: m[i:i+n,0] += sig[:n]*g*(1-pan)**0.5; m[i:i+n,1] += sig[:n]*g*(1+pan)**0.5
def pluck(n, d=1.2, damp=0.996):
    p = int(SR/hz(n)); b = rng.uniform(-1,1,p); b = np.convolve(b, np.ones(4)/4, 'same'); out = np.empty(int(d*SR))
    for i in range(len(out)):
        j = i % p; out[i] = b[j]; b[j] = damp*0.5*(b[j]+b[(j+1)%p])
    return out
def pad(notes, d):
    t = t_(d); s = sum(np.sin(2*np.pi*hz(n)*(1+dt)*t + h) for n in notes for h,dt in ((0,0),(1,0.003),(2,-0.003)))
    return s/(len(notes)*3) * np.minimum(t/0.8,1) * np.minimum((d-t)/0.8,1)
def kick(f=48, d=0.45): t = t_(d); return np.sin(2*np.pi*(f*t + 40*(1-np.exp(-t*30))/30))*np.exp(-t*9)
def tom(f, d=0.25): t = t_(d); return np.sin(2*np.pi*f*t*(1+0.25*np.exp(-t*40)))*np.exp(-t*16)
def hat(d=0.06): t = t_(d); x = rng.uniform(-1,1,len(t)); return np.diff(x, prepend=0)*np.exp(-t*70)
def whoosh(d=0.55):
    t = t_(d); x = rng.uniform(-1,1,len(t)); y = np.zeros_like(x); a = 0.0
    for i in range(len(x)):
        k = 0.02 + 0.25*np.sin(np.pi*i/len(x))**2; a += k*(x[i]-a); y[i] = a
    return y*np.sin(np.pi*t/d)**2
def impact(): t = t_(1.4); return np.sin(2*np.pi*42*t)*np.exp(-t*3) + 0.15*rng.uniform(-1,1,len(t))*np.exp(-t*14)
def room(m):
    out = m.copy()
    for dl, g in ((0.043,0.22),(0.071,0.17),(0.113,0.12),(0.181,0.08)):
        n = int(dl*SR); out[n:] += g*m[:-n, ::-1]
    return out
def save(name, m):
    m = m*np.minimum(t_(D)/0.05,1)[:,None]*np.minimum((D-t_(D))/0.8,1)[:,None]; m = np.tanh(m/np.abs(m).max()*1.4)*0.85
    with wave.open(f'{R}/audio/{name}.wav','wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((m*32767).astype('<i2').tobytes())
def build(mk):
    m = np.zeros((int(D*SR),2)); fx = np.zeros_like(m)
    if mk == 'india':   # D drone, plucked motif in a Kafi-flavoured mode, 6/8-leaning hand drum, 100 bpm
        beat = 0.6
        put(m, pad([38,45,50], 10), 0, 0.5)
        for k in range(16): put(m, pluck([57,62,62,50][k%4], 1.6, 0.998), k*beat, 0.16, -0.4)
        for at, n in zip([0.1,0.7,1.3,1.6,1.9,2.5,3.1,3.4,3.7,4.3,4.9,5.2,5.5,6.2,6.8,7.4,8.6],
                         [69,72,74,72,69,67,69,72,74,77,74,72,69,74,72,69,74]):
            put(m, pluck(n, 1.4), at, 0.45, 0.2)
        b = 1.1
        while b < 8.8:
            put(m, kick(62), b, 0.55); put(m, tom(190), b+beat*0.5, 0.3, 0.3); put(m, tom(240), b+beat*0.75, 0.22, 0.3)
            put(m, tom(150), b+beat, 0.35, -0.2); put(m, hat(), b+beat*1.5, 0.18); b += beat*2
    else:               # A minor9 -> F maj7, muted pulse, restrained kit, 96 bpm
        beat = 0.625
        put(m, pad([45,52,55,59], 3.4), 0, 0.45); put(m, pad([41,48,52,57], 3.4), 3.0, 0.45); put(m, pad([45,52,57,60], 4.0), 6.0, 0.45)
        for k in range(28): put(m, pluck([64,69,71,69][k%4], 0.35, 0.985), k*beat/2, 0.22, 0.35 if k%2 else -0.35)
        for k in range(2, 14): 
            put(m, kick(), k*beat, 0.55); put(m, hat(), k*beat+beat/2, 0.14)
            if k % 2: put(m, hat(0.12), k*beat, 0.3)
    for at in (1.1, 3.0, 4.6, 6.2): put(fx, whoosh(), at-0.3, 0.55)
    put(fx, impact(), 6.2, 0.6); put(fx, impact(), 1.4, 0.3)
    save(f'{mk}_score', room(m) + fx)
for mk in ('india','usa'): build(mk)
