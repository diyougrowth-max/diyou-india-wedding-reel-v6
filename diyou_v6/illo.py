"""Original 2D rig of the 9.48 s pose. Every shape is drawn here; no pixel of footage is used.
   draw(u): u = seconds 0..3. u=0 and u=3 are exactly the live freeze pose."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
S=2; W,H=1080,1920
INK=(48,22,18); SKIN=(216,146,80); SKIN_D=(183,110,56); ARM=(196,132,96); ARM_D=(160,98,70)
HAIR=(36,22,24); HAIR_L=(84,56,48); YEL=(246,183,34); YEL_D=(214,142,20); YEL_L=(255,212,86)
GOLD=(232,178,74); CREAM=(255,240,204); ORNG=(255,128,8); MARI=(255,170,12); RED=(196,36,28)

def spline(pts,n=10,closed=True):
    P=np.array(pts,float)
    if closed: P=np.vstack([P[-1],P,P[0],P[1]])
    else: P=np.vstack([P[0],P,P[-1]])
    t=np.linspace(0,1,n,endpoint=False)[:,None]; out=[]
    for i in range(1,len(P)-2):
        a,b,c,d=P[i-1],P[i],P[i+1],P[i+2]
        out.append(0.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t**3))
    out=np.vstack(out)
    if not closed: out=np.vstack([out,P[-2]])
    return out
def rot(P,c,deg):
    a=np.radians(deg); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return (np.asarray(P,float)-c)@R.T+c
def tup(P): return [tuple(p) for p in np.asarray(P)*S]
class Pen:
    def __init__(s,im): s.im=im; s.d=ImageDraw.Draw(im,'RGBA')
    def tint(s,pts,rgba,blur=0):
        o=Image.new('RGBA',s.im.size,(0,0,0,0)); ImageDraw.Draw(o).polygon(tup(pts),fill=rgba)
        if blur: o=o.filter(ImageFilter.GaussianBlur(blur*S))
        clip=np.minimum(np.asarray(o.getchannel('A')),np.asarray(s.im.getchannel('A'))); o.putalpha(Image.fromarray(clip))
        s.im.alpha_composite(o); s.d=ImageDraw.Draw(s.im,'RGBA')
    def shape(s,pts,fill,w=5,smooth=True,ink=INK):
        P=spline(pts) if smooth else np.asarray(pts,float)
        s.d.polygon(tup(P),fill=fill)
        if w: s.d.line(tup(np.vstack([P,P[:2]])),fill=ink,width=int(w*S),joint='curve')
    def line(s,pts,col=INK,w=4,smooth=True):
        P=spline(pts,closed=False) if smooth and len(pts)>2 else np.asarray(pts,float)
        s.d.line(tup(P),fill=col,width=max(int(w*S),1),joint='curve')
        r=w/2
        for p in (P[0],P[-1]): s.dot(p,r,col,0)
    def taper(s,pts,col,w0,w1):
        P=spline(pts,closed=False); n=len(P)
        for i in range(n-1):
            w=w0+(w1-w0)*i/n; s.d.line(tup(P[i:i+2]),fill=col,width=max(int(w*S),1)); s.dot(P[i],w/2,col,0)
    def dot(s,c,r,fill,w=3,ry=None):
        x,y=c; ry=r if ry is None else ry
        s.d.ellipse([(x-r)*S,(y-ry)*S,(x+r)*S,(y+ry)*S],fill=fill,outline=INK if w else None,width=int(w*S) if w else 0)
    def flower(s,c,r,col=MARI,spin=0.0,centre=(214,110,0)):
        for ring,(rr,n,cc) in enumerate(((1.0,11,col),(0.62,8,tuple(min(v+30,255) for v in col[:3])))):
            for k in range(n):
                a=spin+k*2*np.pi/n+ring*0.4
                s.dot((c[0]+np.cos(a)*r*rr*0.66,c[1]+np.sin(a)*r*rr*0.66),r*rr*0.38,cc,2)
        s.dot(c,r*0.24,centre,2)

def background(u):
    y=np.linspace(0,1,H//4)[:,None,None]; top=np.array([150,26,14]); bot=np.array([232,92,20])
    g=np.broadcast_to(top*(1-y)+bot*y,(H//4,W//4,3)).astype(np.uint8)
    im=Image.fromarray(g.copy()).resize((W,H),Image.BICUBIC).convert('RGBA')
    far=Image.new('RGBA',(W//4,H//4),(0,0,0,0)); d=ImageDraw.Draw(far); rng=np.random.default_rng(3)
    for k in range(70):                                  # drifting colour smoke
        x,yy,r=rng.uniform(0,W),rng.uniform(0,H*0.55),rng.uniform(50,150)
        x+=np.sin(u*1.3+k)*26; yy-=u*22*(0.3+rng.uniform())
        col=[(236,58,24,70),(255,104,30,60),(186,22,18,80)][k%3]
        d.ellipse([(x-r)/4,(yy-r)/4,(x+r)/4,(yy+r)/4],fill=col)
    im.alpha_composite(far.filter(ImageFilter.GaussianBlur(7)).resize((W,H),Image.BICUBIC))
    mid=Image.new('RGBA',(W*S//2,H*S//2),(0,0,0,0)); d=ImageDraw.Draw(mid)
    for gx,ln,ph in ((60,17,0),(175,9,1.3),(930,15,2.1),(1040,22,0.7),(590,6,2.9)):
        for i in range(ln):                              # marigold strings behind her
            x=gx+np.sin(u*2.2+ph+i*0.25)*i*1.5; yy=20+i*58; col=(250,140,10) if i%3 else (255,196,30)
            for k in range(8):
                a=k*np.pi/4+i; d.ellipse([x+np.cos(a)*15-13,yy+np.sin(a)*15-13,x+np.cos(a)*15+13,yy+np.sin(a)*15+13],fill=col+(255,))
            d.ellipse([x-13,yy-13,x+13,yy+13],fill=(214,96,0,255))
    im.alpha_composite(mid.resize((W,H),Image.LANCZOS).filter(ImageFilter.GaussianBlur(3.5)))
    return im

def draw(u):
    env=np.sin(np.pi*u/3.0)**0.7 if 0<u<3 else 0.0          # zero at both ends = match cut
    turn=env*np.clip(np.sin(np.pi*(u-0.55)/1.9),0,1) if 0.55<u<2.45 else 0.0
    beat=np.sin(2*np.pi*u/1.0)*env; lag=np.sin(2*np.pi*(u-0.16)/1.0)*env; lag2=np.sin(2*np.pi*(u-0.3)/1.0)*env
    head_c=np.array((700.,960.)); tilt=9*turn+2.5*beat; bob=np.array((14*turn, -10*abs(beat)))
    def hd(P): return rot(P,head_c,tilt)+bob
    face=np.array((-30*turn,3*turn))                        # features slide across the head = turn
    def ft(P): return hd(np.asarray(P,float)+face)
    elbow=np.array((105.,1105.)); a1=8*beat; a2=17*lag
    def fore(P): return rot(P,elbow,a1)
    wrist=fore(np.array((322.,645.)))
    def hand(P): return rot(fore(P),wrist,a2)
    def wave(P,amp=1.0):
        P=np.asarray(P,float).copy(); k=np.clip((P[:,1]-1050)/800,0,1)+np.clip((P[:,0]-900)/200,0,1)*0.7
        P[:,0]+=amp*46*k*np.sin(P[:,1]/170-u*7.5)*env; P[:,1]+=amp*22*k*np.sin(P[:,0]/150-u*7.5)*env
        return P
    def sway(P,amt):
        P=np.asarray(P,float).copy(); k=np.clip((P[:,1]-640)/1100,0,1)**1.3
        P[:,0]+=amt*lag2*k; return P
    im=background(u); layer=Image.new('RGBA',(W*S,H*S),(0,0,0,0)); p=Pen(layer)
    # hair, back mass
    back=[(700,432),(800,462),(868,540),(896,650),(905,770),(950,860),(1045,945),(985,985),(875,965),(760,1010),(600,1120),(545,1420),(515,1730),(425,1800),(328,1720),(302,1450),(330,1160),(385,900),(432,710),(490,590),(560,488),(630,444)]
    p.shape(sway(hd(back),75),HAIR,6)
    for s_ in (((830,560),(890,720),(900,860),(975,945)),((470,720),(420,960),(360,1250),(372,1700))):
        p.taper(sway(hd(s_),75),HAIR_L,10,2)
    # body and drape
    body=[(540,1040),(600,1150),(720,1080),(830,985),(925,952),(1045,975),(1140,1035),(1180,1500),(1190,1980),(470,1980),(488,1520),(505,1210)]
    p.shape(wave(body),YEL,6)
    p.shape(wave([(540,1210),(620,1260),(590,1420),(520,1560),(500,1980),(470,1980),(488,1520),(505,1250)]),YEL_D,0)
    shoulder=[(215,1075),(345,1035),(480,1008),(570,1045),(545,1180),(520,1330),(390,1320),(230,1270)]
    p.shape(shoulder,YEL,6)
    # neck
    p.shape(np.vstack([ft([(640,915),(775,935)]),[(805,1040),(712,1135),(610,1065)]]),SKIN_D,5)
    # face
    jaw=[(575,560),(640,505),(735,492),(822,542),(858,620),(872,725),(860,825),(822,902),(758,962),(700,972),(640,944),(578,882),(547,800),(542,700),(552,620)]
    p.shape(hd(jaw),SKIN,5)
    p.shape(hd([(552,640),(600,760),(590,860),(640,930),(700,968),(640,946),(578,882),(547,800),(542,700)]),SKIN_D,0)
    for c,rx in (((632,792),40),((830,815),26)):            # blush
        q=ft([c])[0]; p.tint([(q[0]+np.cos(a)*rx,q[1]+np.sin(a)*rx*0.55) for a in np.linspace(0,6.28,24)],(236,90,56,110),7)
    for c,rx,ry in (((650,575),70,30),((610,775),52,48),((735,925),55,26),((748,735),20,40)):   # haldi on the skin
        q=ft([c])[0]; p.tint([(q[0]+np.cos(a)*rx,q[1]+np.sin(a)*ry) for a in np.linspace(0,6.28,24)],(250,186,30,150),9)
    # brows and eyes
    lift=8*env*max(np.sin(2*np.pi*(u-0.2)/1.5),0)
    p.taper(ft([(610,642-lift),(648,625-lift),(696,634-lift)]),INK,11,4)
    p.taper(ft([(790,662-lift),(828,657-lift),(866,686-lift)]),INK,10,4)
    opened=1.15<u<2.0
    for cx,cy,r in ((655,694,34),(822,720,31)):
        if opened:
            q=ft([(cx,cy)])[0]
            p.dot(q,r*0.72,CREAM,3,ry=r*0.5); p.dot((q[0]-5*turn,q[1]),r*0.34,(58,30,20),0)
            p.dot((q[0]-7,q[1]-7),5,(255,255,255),0)
            p.line(ft([(cx-r,cy-6),(cx,cy-r*0.72),(cx+r,cy-4)]),INK,8)
        else:
            p.line(ft([(cx-r,cy+8),(cx,cy-14),(cx+r,cy+10)]),INK,9)
            for k in (-1,0,1): p.line(ft([(cx+k*r*0.55,cy-6+abs(k)*9),(cx+k*r*0.8,cy-22+abs(k)*10)]),INK,4,False)
    # nose, ring, bindi
    p.line(ft([(742,700),(764,748),(770,768),(738,776)]),(128,66,30),5)
    p.dot(ft([(774,766)])[0],9,None,3); p.dot(ft([(742,641)])[0],10,RED,0)
    # mouth
    m=1.0+0.22*np.sin(2*np.pi*u*2)*env - 0.25*turn
    mouth=[(646,816),(688,808),(720,800),(748,810),(797,830),(772,818+58*m),(728,822+66*m),(680,818+52*m)]
    p.shape(ft(mouth),(122,20,30),5)
    p.shape(ft([(660,818),(690,812),(720,808),(748,815),(783,830),(770,842),(720,838),(676,830)]),(255,250,240),0)
    p.shape(ft([(690,826+42*m),(728,812+44*m),(762,826+44*m),(728,820+60*m)]),(226,92,92),0)
    p.line(ft([(642,812),(688,803),(718,798),(722,806),(748,803),(801,830)]),(170,28,40),7)
    # glasses
    for cx,cy,r in ((656,692,63),(823,721,58)):
        octo=[(cx+np.cos(a)*r,cy+np.sin(a)*r) for a in np.linspace(0,2*np.pi,9)[:-1]+np.pi/8]
        Q=ft(octo); p.tint(Q,(236,70,110,78)); p.line(np.vstack([Q,Q[:1]]),(255,236,200),5,False)
        p.line(ft([(cx-r*0.55,cy-r*0.1),(cx-r*0.1,cy-r*0.55)]),(255,255,255,190),7,False)
    p.line(ft([(716,690),(741,680),(766,700)]),(255,236,200),5)
    p.line(ft([(596,680),(548,672)]),(255,236,200),5,False)
    # front hair
    p.shape(hd([(712,436),(640,455),(560,512),(500,600),(468,705),(480,815),(515,765),(542,690),(568,605),(628,545),(718,502)]),HAIR,5)
    p.shape(hd([(712,436),(800,468),(862,540),(892,650),(896,765),(884,830),(866,700),(848,612),(800,545),(718,502)]),HAIR,5)
    for st,col in ((((706,458),(620,500),(550,590),(520,690)),(236,160,20)),(((690,480),(625,520),(575,590)),(255,196,40)),(((730,470),(810,505),(860,590)),HAIR_L)):
        p.taper(hd(st),col,13,3)
    p.line(hd([(712,436),(718,470),(728,494)]),GOLD,8)
    p.flower(hd([(735,537)])[0],52,spin=lag*0.3)
    for c in ((712,434),(852,505),(872,545),(522,545),(500,575)): p.flower(hd([c])[0],17,spin=u)
    # earrings swing late
    for top,r in (((512,820),40),((880,845),33)):
        a=hd([top])[0]; end=a+np.array((24*lag2,58)); p.line([a,end],GOLD,6,False); p.flower(end,r,spin=lag)
        p.flower(end+np.array((9*lag2,r+22)),r*0.48)
    # long lock over the shoulder
    lock=[(478,700),(538,722),(542,860),(578,960),(566,1100),(528,1300),(502,1500),(538,1735),(438,1795),(338,1700),(316,1455),(355,1200),(420,955)]
    p.shape(sway(hd(lock),85),HAIR,6)
    for s_,c_ in ((((500,760),(490,960),(420,1200),(400,1500),(440,1760)),HAIR_L),(((530,880),(505,1150),(450,1420),(495,1700)),(120,84,30)),(((465,900),(395,1150),(360,1420),(380,1660)),HAIR_L)):
        p.taper(sway(hd(s_),85),c_,11,2)
    # necklace
    for q in ((572,1092),(580,1128),(590,1160),(598,1188),(620,1210),(648,1216),(668,1190),(678,1160),(688,1128),(694,1098)):
        p.dot((q[0]+6*lag,q[1]-5*abs(beat)),11,CREAM,3)
    for i,q in enumerate(((545,1035),(580,1072),(648,1066),(716,1038),(770,1008),(820,975),(852,942))):
        p.flower((q[0],q[1]-6*abs(beat)),58 if i==2 else 36,MARI if i%2==0 else (255,200,30),spin=i+lag*0.25)
    # sheer dupatta, woven border, dots, folds
    sheer=Image.new('RGBA',layer.size,(0,0,0,0)); q=Pen(sheer)
    drape=[(878,955),(985,968),(1140,1035),(1190,1500),(1195,1980),(505,1980),(530,1640),(582,1500),(595,1385),(690,1205),(760,1080)]
    q.shape(wave(drape,1.25),(255,205,60,150),4)
    for f_ in (((900,1000),(1000,1220),(1085,1330)),((820,1090),(950,1340),(1090,1560)),((700,1260),(870,1480),(1090,1840)),((640,1420),(760,1640),(880,1950))):
        q.taper(wave(f_,1.25),(255,236,160,200),24,4); q.taper(wave(np.array(f_)+(34,0),1.25),(196,126,14,140),14,3)
    rng=np.random.default_rng(9)
    for gy in range(1080,1930,112):
        for gx in range(580,1130,124):
            c=np.array([(gx+(gy//112%2)*60+rng.uniform(-14,14),gy+rng.uniform(-14,14))])
            if c[0,0] > 1010-(c[0,1]-960)*0.55:
                c=wave(c,1.25)[0]
                for k in range(5): q.dot((c[0]+np.cos(k*1.257+u)*10,c[1]+np.sin(k*1.257+u)*10),7,CREAM+(235,),0)
    edge=wave(spline([(880,958),(760,1082),(692,1200),(640,1302),(592,1388),(580,1500),(522,1562),(532,1642),(502,1760),(498,1980)],14,closed=False),1.25)
    q.line(edge,GOLD,34,False); q.line(edge+(22,6),CREAM,6,False); q.line(edge-(22,6),(150,88,14),5,False)
    zz=edge[::4].copy(); zz[::2,0]+=15; zz[1::2,0]-=15; q.line(zz,CREAM,5,False)
    layer.alpha_composite(sheer)
    # raised arm: sleeve, forearm, bangles, hand
    p.shape([(18,1168),(105,1112),(228,1060),(345,1048),(336,1268),(255,1302),(128,1262),(45,1200)],GOLD,6)
    for k in range(5): p.line([(92+k*48,1120-k*14),(122+k*50,1185-k*6),(100+k*50,1245+k*6)],CREAM,7)
    p.shape(fore([(18,1128),(52,1000),(132,860),(196,752),(246,690),(262,610),(300,590),(392,655),(380,700),(306,842),(262,930),(228,1072),(140,1160),(48,1178)]),ARM,6)
    p.shape(fore([(228,1072),(262,930),(306,842),(372,716),(345,850),(285,945),(250,1085),(140,1160)]),ARM_D,0)
    L0,L1,R0,R1=np.array((163,766.)),np.array((232,606.)),np.array((312,846.)),np.array((386,688.))
    cols=[CREAM,MARI,GOLD,CREAM,(255,196,30),GOLD,CREAM,MARI,CREAM]
    for i,col in enumerate(cols):
        k=i/(len(cols)-1); a=L0+(L1-L0)*k; b=R0+(R1-R0)*k
        j=np.array((0,7*np.sin(u*13+i*0.9)*env))
        P=fore([a+j,(a+b)/2+(-9,20)+j,b+j])
        p.line(P,INK,19); p.line(P,col,12)
        if col==CREAM:
            for d_ in spline(P,9,closed=False)[::2]: p.dot(d_,7,(255,255,255),2)
    p.shape(fore([(196,682),(130,668),(152,700),(128,712),(190,704),(214,696)]),RED,4,False)
    hp=[(262,612),(266,560),(292,512),(322,462),(350,440),(368,446),(366,470),(352,500),(346,520),(372,480),(400,446),(420,442),(430,458),(414,492),(394,524),(428,478),(454,448),(474,450),(477,470),(454,504),(434,540),(466,500),(488,478),(497,490),(492,514),(470,560),(452,612),(424,655),(396,672),(330,648)]
    Q=hand(hp); p.shape(Q,(232,154,54),5)
    for a,b in (((346,522),(322,556)),((394,526),(370,560)),((434,542),(406,576)),((300,590),(384,626))):
        p.line(hand([a,((a[0]+b[0])/2-4,(a[1]+b[1])/2+6),b]),(166,92,30),4)
    p.flower(hand([(226,590)])[0],24,spin=u*2)
    im.alpha_composite(layer.resize((W,H),Image.LANCZOS))
    # petals trail behind the movement
    fx=Image.new('RGBA',(W*S,H*S),(0,0,0,0)); p=Pen(fx); rng=np.random.default_rng(21)
    for i in range(42):
        x0,y0,sp,ph=rng.uniform(0,W),rng.uniform(0,H),rng.uniform(0.4,1),rng.uniform(0,6.3)
        d_=max(u-0.25,0)
        x=x0+np.sin(d_*3+ph)*55+lag2*70*sp; y=(y0+d_*330*sp)%H
        if 430<x<950 and 560<y<1000: continue              # keep petals off the face
        r=13+15*sp; a=ph+d_*5*sp
        pts=rot([(x+r,y),(x,y+r*0.5),(x-r,y),(x,y-r*0.5)],np.array((x,y)),np.degrees(a))
        p.shape(pts,MARI if i%3 else (255,206,44),3)
    im.alpha_composite(fx.resize((W,H),Image.LANCZOS))
    return im.convert('RGB')
