"""Traced 2D character rig of the 9.48 s pose. Outlines traced from the freeze frame (face from landmarks),
drawn as cel layers once, then animated with smooth warps. No photo pixels in the drawing."""
import json, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter
S=2; W,H=1080,1920
INK=(52,22,20); SKIN=(212,152,108); SKIN_S=(178,112,76); HALDI=(236,168,36); HALDI_S=(204,128,24)
HAIR=(32,20,24); HAIR_M=(66,42,40); HAIR_H=(150,108,30); YEL=(244,184,36); YEL_S=(208,138,18); YEL_L=(255,214,90)
CREAM=(255,242,210); GOLD=(226,170,70); MARI=(255,164,10); MARI_H=(255,206,46); RED=(200,38,30); LIP=(166,40,52)
LM=np.array(json.load(open('work/pose_lm.json'))['face'])
def lm(*i): return LM[list(i)]

def spline(pts,n=10,closed=True):
    P=np.asarray(pts,float)
    P=np.vstack([P[-1],P,P[0],P[1]]) if closed else np.vstack([P[0],P,P[-1]])
    t=np.linspace(0,1,n,endpoint=False)[:,None]; out=[]
    for i in range(1,len(P)-2):
        a,b,c,d=P[i-1],P[i],P[i+1],P[i+2]
        out.append(0.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t**3))
    out=np.vstack(out)
    return out if closed else np.vstack([out,P[-2]])
tup=lambda P:[tuple(p) for p in np.asarray(P,float)*S]

class Layer:
    """colour cel + matching line-art cel (used for the ink transition)"""
    def __init__(s):
        s.c=Image.new('RGBA',(W*S,H*S),(0,0,0,0)); s.l=Image.new('RGBA',(W*S,H*S),(0,0,0,0))
        s.d=ImageDraw.Draw(s.c); s.dl=ImageDraw.Draw(s.l)
    def shape(s,pts,fill,w=4.5,smooth=True,ink=INK):
        P=spline(pts) if smooth else np.asarray(pts,float); s.d.polygon(tup(P),fill=fill)
        if w:
            Q=tup(np.vstack([P,P[:2]])); s.d.line(Q,fill=ink,width=int(w*S),joint='curve')
            s.dl.polygon(tup(P),fill=(0,0,0,0)); s.dl.line(Q,fill=INK,width=int(w*S),joint='curve')
    def tint(s,pts,rgba,blur=0,smooth=True):
        o=Image.new('L',s.c.size,0); ImageDraw.Draw(o).polygon(tup(spline(pts) if smooth else pts),fill=rgba[3])
        if blur: o=o.filter(ImageFilter.GaussianBlur(blur*S))
        a=Image.fromarray(np.minimum(np.asarray(o),np.asarray(s.c.getchannel('A'))))
        t=Image.new('RGBA',s.c.size,rgba[:3]+(0,)); t.putalpha(a); s.c.alpha_composite(t); s.d=ImageDraw.Draw(s.c)
    def taper(s,pts,col,w0,w1,line=False):
        P=spline(pts,closed=False); n=len(P)
        for i in range(n-1):
            k=i/n; w=(w0+(w1-w0)*k)*min(1,0.35+2.6*k*(1-k)+0.0)
            for d in ([s.d,s.dl] if line else [s.d]):
                d.line(tup(P[i:i+2]),fill=col,width=max(int(w*S),1)); x,y=P[i]*S; r=w*S/2; d.ellipse([x-r,y-r,x+r,y+r],fill=col)
    def line(s,pts,col=INK,w=4,smooth=True,line=True):
        P=spline(pts,closed=False) if smooth and len(pts)>2 else np.asarray(pts,float)
        for d,c in [(s.d,col)]+([(s.dl,INK)] if line else []):
            d.line(tup(P),fill=c,width=max(int(w*S),1),joint='curve')
            for p in (P[0],P[-1]): x,y=p*S; r=w*S/2; d.ellipse([x-r,y-r,x+r,y+r],fill=c)
            if d is s.dl and w>7:                                   # thick strokes become two outlines in line art
                d.line(tup(P),fill=(0,0,0,0),width=int((w-6)*S),joint='curve')
    def dot(s,c,r,fill,w=2.5,ry=None):
        x,y=c; ry=r if ry is None else ry; box=[(x-r)*S,(y-ry)*S,(x+r)*S,(y+ry)*S]
        s.d.ellipse(box,fill=fill,outline=INK if w else None,width=int(w*S) if w else 0)
        if w: s.dl.ellipse(box,outline=INK,width=int(w*S))
    def flower(s,c,r,seed=0):
        """layered marigold, the way the real jewellery is made"""
        rng=np.random.default_rng(seed)
        s.dot(c,r*0.86,(214,108,4),3)
        for rr,n,col in ((0.70,11,MARI),(0.46,8,MARI_H),(0.20,5,(255,224,90))):
            for k in range(n):
                a=k*2*np.pi/n+rng.uniform(0,6)
                p=(c[0]+np.cos(a)*r*rr,c[1]+np.sin(a)*r*rr); q=r*0.27
                s.dot(p,q,col,0); s.d.arc([(p[0]-q)*S,(p[1]-q)*S,(p[0]+q)*S,(p[1]+q)*S],np.degrees(a)-80,np.degrees(a)+80,fill=(190,92,6),width=2*S)
    def done(s): return (np.array(s.c.resize((W,H),Image.LANCZOS)), np.array(s.l.resize((W,H),Image.LANCZOS)))

# ---------------- the cels ----------------
def hair_back():
    L=Layer()
    back=[(700,430),(765,440),(822,470),(866,522),(890,606),(901,682),(920,756),(940,835),(970,890),(1000,960),(1035,1000),(960,1010),(860,975),(760,1010),(640,1100),(540,1150),(505,1300),(500,1500),(540,1700),(525,1800),(425,1845),(325,1800),(292,1650),(322,1500),(320,1300),(342,1150),(330,1000),(380,900),(422,830),(452,730),(482,605),(535,540),(585,475),(645,442)]
    L.shape(back,HAIR,5)
    for st in (((840,560),(895,720),(915,850),(990,975)),((470,700),(430,900),(370,1100),(360,1350),(330,1620),(380,1800)),((520,560),(460,760),(440,1000))):
        L.taper(st,HAIR_M,16,3)
    return L.done()
def body():
    L=Layer()
    L.shape([(520,1010),(600,1060),(700,1050),(860,985),(950,952),(1040,978),(1130,1030),(1180,1250),(1200,1990),(490,1990),(500,1600),(495,1330),(520,1150)],YEL,5)
    L.shape([(520,1150),(600,1210),(690,1190),(650,1350),(590,1500),(545,1650),(550,1990),(490,1990),(500,1600),(495,1330)],YEL_S,0)
    L.line([(525,1175),(575,1225),(645,1232),(700,1180)],INK,4)
    L.shape([(225,1090),(330,1045),(430,1030),(530,1050),(540,1200),(500,1330),(380,1340),(260,1300)],YEL_S,4)
    # neck, chest
    L.shape([(590,900),(640,945),(700,972),(750,968),(800,930),(815,1000),(760,1100),(690,1200),(600,1215),(545,1120),(585,1020)],SKIN,4)
    L.tint([(585,880),(645,950),(700,985),(760,975),(815,915),(800,1000),(720,1030),(630,1005),(580,950)],SKIN_S+(235,),3)
    return L.done()
def drape():
    L=Layer()
    sheer=[(862,985),(950,953),(1040,980),(1130,1032),(1190,1300),(1200,1990),(548,1990),(545,1760),(540,1650),(560,1580),(590,1500),(620,1430),(670,1340),(700,1260),(720,1170),(785,1088)]
    L.shape(sheer,(255,201,48,255),4)
    for f in (((950,965),(1005,1080),(1085,1190)),((880,1060),(940,1300),(1085,1480)),((790,1180),(860,1460),(1090,1720)),((690,1330),(740,1620),(1000,1920)),((640,1500),(650,1750),(770,1990))):
        L.taper(f,(255,226,110),34,5); L.taper(np.array(f)+(40,-4),(222,150,20),22,3)
    rng=np.random.default_rng(9)
    for row,gy in enumerate(range(1090,1960,98)):
        for gx in range(650,1140,112):
            c=(gx+(row%2)*56+rng.uniform(-12,12),gy+rng.uniform(-10,10))
            if c[0]<900-(c[1]-1050)*0.45 or (c[0]<660): continue
            for k in range(6): a=k*1.047+row; L.dot((c[0]+np.cos(a)*9,c[1]+np.sin(a)*9),5.5,CREAM,0)
            L.dot(c,4.5,GOLD,0)
    edge=spline([(866,982),(785,1090),(722,1170),(702,1260),(672,1340),(622,1430),(592,1500),(562,1580),(540,1655),(546,1760),(552,1990)],16,closed=False)
    L.line(edge,(214,158,60),46,False,False)
    for off,col,w in ((24,INK,3.5),(-24,INK,3.5),(13,CREAM,5),(-13,CREAM,5)): L.line(edge+(off,off*0.3),col,w,False,w<4)
    zz=edge[::5].copy(); zz[::2]+=(8,2); zz[1::2]-=(8,2); L.line(zz,CREAM,4.5,False,False)
    return L.done()
def necklace():
    L=Layer()
    for path in (((566,1085),(578,1150),(603,1205),(640,1222),(672,1196),(690,1150),(706,1095)),((585,1085),(605,1140),(632,1165),(665,1140),(682,1092))):
        P=spline(path,8,closed=False); step=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]
        for t in np.arange(0,step[-1],19): L.dot((np.interp(t,step,P[:,0]),np.interp(t,step,P[:,1])),8.5,CREAM,2)
    for i,(x,y,r) in enumerate(((556,1040,30),(590,1066,36),(690,1052,36),(733,1024,34),(772,996,30),(806,968,25),(832,946,18),(640,1068,52))):
        L.shape([(x-r*1.15,y+r*0.2),(x-r*0.5,y+r*0.95),(x-r*0.2,y+r*0.3)],(96,128,40),2.5,False); L.flower((x,y),r,i+3)
    L.flower((655,1188),17,30)
    return L.done()

def head(mouth_open=0.0,eyes_open=False):
    L=Layer()
    # ear
    L.shape([(548,712),(516,706),(496,730),(496,772),(514,808),(545,815),(556,770)],SKIN,4); L.line([(538,728),(515,736),(512,766),(530,788)],SKIN_S,4)
    face=[(552,700),(566,660),(590,604),(636,562),(690,532),(740,518),(798,530),(835,574),(857,620),(866,668),(869,730),(864,790),(853,835),(828,884),(793,928),(748,964),(702,974),(648,949),(603,908),(562,858),(542,792),(543,735)]
    L.shape(face,SKIN,4.5)
    L.tint([(548,690),(600,610),(668,560),(700,585),(690,645),(640,660),(610,720),(622,790),(600,850),(640,925),(700,958),(760,945),(700,975),(645,950),(600,908),(560,855),(541,785)],HALDI+(245,),7)
    L.tint([(800,700),(866,690),(864,800),(830,885),(780,935),(752,880),(815,820),(830,760)],HALDI+(230,),9)
    L.tint([(690,860),(740,900),(790,872),(775,940),(720,965),(670,930)],HALDI+(170,),10)
    L.tint([(720,715),(760,700),(778,748),(748,775),(722,750)],HALDI+(215,),6)
    L.tint([(795,540),(850,610),(866,700),(835,660),(800,600)],HALDI+(200,),8)
    L.tint([(548,690),(575,760),(585,850),(640,925),(700,968),(645,950),(600,908),(560,855),(541,785)],HALDI_S+(235,),3)
    for c,rx,ry in (((622,800),34,22),((826,815),22,18)):
        L.tint([(c[0]+np.cos(a)*rx,c[1]+np.sin(a)*ry) for a in np.linspace(0,6.28,20)],(238,98,58,105),8)
    # brows from landmarks
    L.taper(lm(70,63,105,66,107)+(0,-1),INK,7,12,True); L.taper(lm(336,296,334,293,300)+(0,-1),INK,12,6,True)
    # eyes: her eyes-closed laughing shape, lash line from the landmarks
    for up,lo,outer in ((lm(33,246,161,160,159,158,157,173,133),lm(33,7,163,144,145,153,154,155,133),-1),(lm(362,398,384,385,386,387,388,466,263),lm(362,382,381,380,374,373,390,249,263),1)):
        c=up.mean(0); u_=(up-c)*(1.12,1)+c
        if eyes_open:
            lo_=(lo-c)*(1.1,1.5)+c; up_=(up-c)*(1.1,1.5)+c
            L.shape(np.vstack([up_,lo_[::-1]]),CREAM,2.5); L.dot(c+(0,1),10,(70,34,22),0); L.dot(c+(-3,-3),3.2,(255,255,255),0); arc=up_
        else:
            arc=u_.copy(); arc[:,1]-=np.sin(np.linspace(0,np.pi,len(arc)))*7
        L.taper(arc,INK,7,9,True)
        end=arc[0] if outer<0 else arc[-1]
        for k,(dx,dy) in enumerate(((15,-3),(13,6))): L.line([end+(0,k*2),end+(outer*dx,dy)],INK,3.5,False)
        L.taper(lo*(1,1)+(0,5),(150,90,66),3,3)
    # nose
    L.tint([(722,690),(740,700),(734,740),(716,766),(724,772),(708,768),(716,730)],SKIN_S+(150,),5)
    L.tint([(c_[0],c_[1]) for c_ in (lm(4)[0]+(np.cos(a)*9,np.sin(a)*7-4) for a in np.linspace(0,6.28,14))],(255,226,180,190),3)
    L.tint([lm(98)[0]+(-4,4),lm(2)[0]+(0,8),lm(327)[0]+(4,0),lm(2)[0]+(0,17)],SKIN_S+(160,),5)
    L.line(lm(197,195,5)+(9,0),(150,92,62),3.5)
    L.line([lm(98)[0]+(-6,-10),lm(64)[0]+(-2,0),lm(97)[0]+(0,3),lm(2)[0]+(0,4),lm(326)[0]+(0,3),lm(294)[0]+(2,-2),lm(327)[0]+(6,-12)],(120,66,44),4)
    for i in (97,326): L.dot(lm(i)[0]+(0,-2),5,(110,56,40),0,ry=3.2)
    L.d.ellipse([(765)*S,(756)*S,(789)*S,(780)*S],outline=(255,236,196),width=4*S); L.dot((787,764),3.5,(255,255,255),0)
    L.dot((742,642),8.5,RED,0)
    # laughing mouth: outer lips and teeth from landmarks
    outer=lm(61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146).copy()
    inner=lm(78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95).copy()
    ym=(lm(61)[0][1]+lm(291)[0][1])/2
    for P in (outer,inner): P[:,1]=np.where(P[:,1]>ym+6,P[:,1]+mouth_open*(P[:,1]-ym)*0.45,P[:,1])
    L.shape(outer,LIP,4)
    L.shape(inner,(96,14,26),2.5)
    top=inner[:11]; teeth=np.vstack([top,(top[::-1]+(0,21))[1:-1]])
    L.shape(teeth,(255,251,242),2)
    for k in (3,4,5,6,7): L.line([top[k],top[k]+(0,17)],(214,200,196),1.8,False,False)
    low=inner[11:]; c=low.mean(0)
    L.shape(np.vstack([(low[2:8]-c)*(0.9,0.8)+c+(0,1),c+(0,-4)]),(214,86,96),0)
    L.taper(outer[13:18]+(0,-9),(232,130,130),3,3)
    L.line([lm(61)[0]+(-9,-7),lm(61)[0]+(1,0),lm(61)[0]+(-4,9)],(140,70,50),3.5)
    # octagonal rose glasses
    le=[(596,681),(603,654),(637,635),(672,636),(705,653),(719,688),(708,726),(670,752),(621,740),(599,706)]
    re=[(768,712),(777,683),(806,665),(836,664),(863,681),(880,713),(873,755),(840,782),(801,778),(779,749)]
    for P in (le,re):
        L.tint(P,(214,62,96,92),smooth=False)
        L.tint([P[0],(P[1][0],P[1][1]+4),(P[2][0]+10,P[2][1]+6),(P[0][0]+30,P[0][1]+28)],(255,226,236,85),2,False)
        L.line(P+P[:2],INK,8.5,False); L.line(P+P[:2],(255,240,214),4.5,False,False)
        L.taper([(P[1][0]+14,P[1][1]+16),(P[2][0]+2,P[2][1]+8),(P[3][0]-8,P[3][1]+7)],(255,255,255),7,3)
    for pts in ([(719,688),(742,679),(768,690)],[(596,672),(555,667)],[(880,720),(894,726)]):
        L.line(pts,INK,8); L.line(pts,(255,240,214),4,True,False)
    # hair over the forehead, with haldi streaks
    L.shape([(712,440),(668,434),(620,455),(575,490),(535,545),(505,610),(478,700),(470,790),(505,760),(528,690),(550,668),(566,650),(592,603),(636,562),(682,528),(722,500)],HAIR,4.5)
    L.shape([(712,440),(762,440),(820,470),(866,522),(890,606),(900,682),(918,755),(902,800),(880,720),(866,668),(857,622),(835,574),(798,532),(748,512),(722,498)],HAIR,4.5)
    L.shape([(704,448),(650,452),(600,488),(562,540),(538,600),(528,670),(560,630),(592,590),(636,548),(690,510),(712,486)],HAIR_H,0)
    for st,col,w in ((((700,455),(625,500),(565,580),(540,650)),(226,166,22),15),(((692,478),(638,515),(595,565)),(252,196,40),11),(((690,445),(600,480),(540,560),(505,660)),HAIR_M,9),(((735,462),(815,500),(866,590),(882,690)),HAIR_M,10),(((760,450),(830,490),(878,570)),(98,66,56),5)):
        L.taper(st,col,w,3)
    L.line([(722,498),(728,470),(731,446)],INK,11); L.line([(722,498),(728,470),(731,446)],GOLD,6,True,False); L.dot((731,472),6,CREAM)
    L.flower((735,535),52,1)
    for k in range(13): a=np.pi*(0.05+0.9*k/12); L.dot((735+np.cos(a)*50,535+np.sin(a)*50),7,MARI_H,2)
    for i,(c,r) in enumerate((((698,436),15),((722,430),12),((862,508),19),((876,548),15),((520,548),17),((498,578),12))): L.flower(c,r,40+i)
    return L.done()

def lock():
    L=Layer()
    L.shape([(478,690),(522,700),(540,770),(560,860),(590,930),(570,1010),(540,1100),(512,1250),(500,1450),(520,1620),(548,1745),(470,1820),(380,1790),(318,1680),(308,1520),(345,1330),(335,1180),(370,1020),(420,900),(440,780)],HAIR,4.5)
    for st,c,w in ((((500,740),(495,920),(430,1150),(420,1400),(455,1760)),HAIR_M,15),(((535,850),(505,1100),(455,1350),(505,1700)),(118,80,30),11),(((455,880),(385,1150),(370,1420),(375,1700)),HAIR_M,13),(((505,900),(450,1050),(410,1250)),HAIR_H,7),(((400,1500),(380,1620),(420,1770)),(92,64,52),8)):
        L.taper(st,c,w,2)
    for i,c in enumerate(((418,1232),(452,1420),(348,1590),(372,1680),(322,1520))): L.flower(c,11,60+i)
    return L.done()
def earring(c,r,hook,small,seed):
    L=Layer(); L.line([hook,(c[0],c[1]-r*0.7)],INK,9); L.line([hook,(c[0],c[1]-r*0.7)],CREAM,5,False,False)
    L.dot(hook,7,CREAM); L.flower(c,r,seed); L.flower(small,r*0.5,seed+1); return L.done()

def sleeve():
    L=Layer()
    P=[(18,1166),(66,1172),(132,1158),(212,1090),(262,1048),(322,1062),(345,1150),(330,1230),(300,1280),(222,1292),(124,1262),(44,1212)]
    L.shape(P,(198,146,66),5)
    for k in range(6):
        q=np.array(((250-k*36,1062+k*19),(285-k*34,1125+k*15),(268-k*37,1185+k*10),(290-k*44,1270-k*4)))
        L.tint(np.vstack([q,q[::-1]+(15,4)]),(248,216,140,235)); L.line(q+(15,4),(120,76,28),2.5,True,False)
    rng=np.random.default_rng(2)
    for _ in range(46):
        x,y=rng.uniform(60,310),rng.uniform(1080,1270)
        if y>1185-(x-60)*0.45: L.dot((x,y),3.4,CREAM,0)
    L.line([(20,1166),(70,1180),(135,1166),(214,1098),(262,1056)],CREAM,9,True,False)
    return L.done()

HAND=[(255,603),(258,574),(272,544),(290,515),(304,486),(322,452),(343,438),(364,442),(370,460),(358,486),(343,515),(340,540),(362,502),(386,458),(406,440),(426,443),(431,462),(415,492),(394,528),(392,550),(414,512),(437,462),(460,444),(479,452),(479,478),(462,506),(440,540),(434,562),(451,520),(474,482),(491,477),(500,495),(492,520),(478,545),(470,578),(459,614),(438,646),(404,672),(378,688),(344,702)]
def finger(pts,radii):
    """outline of one finger: tapered, rounded tip"""
    C=spline(pts,8,closed=False); r=np.interp(np.linspace(0,1,len(C)),np.linspace(0,1,len(radii)),radii)
    d=np.gradient(C,axis=0); d/=np.linalg.norm(d,axis=1)[:,None]; n=np.stack([-d[:,1],d[:,0]],1)
    a0=np.arctan2(n[-1,1],n[-1,0])
    cap=np.array([C[-1]+r[-1]*np.array((np.cos(a0-t),np.sin(a0-t))) for t in np.linspace(0,np.pi,9)])
    if np.dot(cap[4]-C[-1],d[-1])<0: cap=np.array([C[-1]+r[-1]*np.array((np.cos(a0+t),np.sin(a0+t))) for t in np.linspace(0,np.pi,9)])
    return np.vstack([C+n*r[:,None],cap[1:-1],(C-n*r[:,None])[::-1]])
def hand_cel(L):
    col=(236,166,44); shade=(206,128,32); crease=(160,88,28)
    # four fingers, back to front, each fully outlined so none share a contour
    for base,mid,tip,r in (((440,590),(468,535),(486,488),(24,20,15)),((400,570),(432,512),(462,455),(25,21,16)),((362,558),(386,502),(413,449),(25,21,16)),((316,556),(330,500),(352,447),(27,22,17))):
        F=finger([base,mid,tip],r); L.shape(F,col,4,False)
        b,m,t=(np.array(q,float) for q in (base,mid,tip))
        for k,q in ((0.02,m),(0.62,m+(t-m)*0.45)):
            v=t-b; v/=np.linalg.norm(v); n=np.array((-v[1],v[0])); L.line([q-n*13,q+v*3,q+n*13],crease,2.6)
    palm=[(255,603),(266,570),(290,546),(322,540),(356,548),(394,560),(428,577),(452,598),(458,620),(438,648),(404,672),(372,690),(344,702),(300,660)]
    P=spline(palm); L.d.polygon(tup(P),fill=col); L.dl.polygon(tup(P),fill=(0,0,0,0))
    L.line([(255,603),(266,570),(290,546),(304,536)],INK,4.5); L.line([(458,585),(459,620),(438,650),(404,673),(372,690),(344,702)],INK,4.5)
    for q in ((316,556),(362,560),(400,570),(440,592)): L.line([(q[0]-15,q[1]-2),(q[0],q[1]+7),(q[0]+16,q[1]+1)],crease,2.8)
    L.tint([(268,600),(300,560),(345,590),(350,650),(310,660),(280,630)],(255,200,84,215),8)
    L.tint([(455,580),(460,620),(430,660),(380,688),(400,650),(440,610)],shade+(215,),4)
    L.line([(300,590),(348,606),(396,602),(438,592)],crease,3.4); L.line([(428,606),(398,630),(370,668)],crease,3.4)
    # thumb, in front, rooted in the heel of the palm
    T=finger([(420,650),(456,604),(470,556),(466,514)],(30,26,21,15)); L.shape(T,col,4,False)
    q=spline([(432,662),(402,672),(398,640),(430,625)],closed=True); L.tint(q,col+(255,),4)
    L.line([(452,552),(468,560),(484,552)],crease,2.6); L.line([(440,610),(428,640),(404,668)],crease,3)

def arm():
    L=Layer()
    P=[(10,1142),(20,1075),(46,990),(100,900),(160,780),(204,712),(242,652),(266,612)]+[(330,640),(392,668)]+[(378,700),(345,772),(318,830),(286,880),(262,930),(232,1015),(196,1100),(142,1146),(66,1176)]
    L.shape(P,SKIN,5)
    L.tint([(196,1100),(232,1015),(262,930),(320,830),(380,700),(350,690),(290,810),(226,960),(165,1085),(90,1150),(66,1176)],SKIN_S+(235,),3)
    L.tint([(60,1010),(130,880),(190,770),(215,790),(150,900),(90,1010)],(240,190,150,150),8)
    hand_cel(L)
    L.flower((222,594),23,70)
    L.shape([(214,688),(168,676),(132,684),(142,700),(180,697),(158,716),(182,722),(222,706)],RED,3.5,False)
    for k,rim in enumerate((((216,636),(250,606),(300,609),(350,645),(377,692),(377,716)),((196,670),(240,664),(300,694),(348,742)),((176,716),(222,720),(278,750),(327,788)),((158,760),(200,773),(260,808),(312,850)))):
        P=spline(rim,12,closed=False); d=np.array((-7.0,13.0))
        for j,col in enumerate(((236,170,22),(255,198,36),(222,148,16))):
            Q=P+d*(j+1)*0.92; L.line(Q,INK,11,False); L.line(Q,col,6.5,False,False)
        L.line(P,INK,19,False); L.line(P,GOLD,13,False,False)
        step=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]
        for t in np.arange(4,step[-1],13.5): q=(np.interp(t,step,P[:,0]),np.interp(t,step,P[:,1])); L.dot(q,6.4,(255,248,232),1.6)
    return L.done()

# ---------------- warping ----------------
GX,GY=np.meshgrid(np.arange(0,W,4,dtype=np.float32),np.arange(0,H,4,dtype=np.float32))
ss=lambda a,b,x: np.clip((x-a)/(b-a),0,1)**2*(3-2*np.clip((x-a)/(b-a),0,1))
def warp(cel,fn):
    """fn(x,y) -> source coordinates for every destination pixel (inverse map)"""
    mx,my=fn(GX,GY)
    mx=cv2.resize(mx.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR); my=cv2.resize(my.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
    # grid coordinates are pixel/4 aligned at 0
    return cv2.remap(cel,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
def unrot(x,y,c,deg):
    a=-np.radians(deg); dx,dy=x-c[0],y-c[1]
    return c[0]+dx*np.cos(a)-dy*np.sin(a), c[1]+dx*np.sin(a)+dy*np.cos(a)

def keys(u,pts):
    x=np.array([p[0] for p in pts]); y=np.array([p[1] for p in pts],float)
    i=max(min(np.searchsorted(x,u,'right')-1,len(x)-2),0); t=np.clip((u-x[i])/(x[i+1]-x[i]),0,1); t=t*t*(3-2*t)
    return float(y[i]+(y[i+1]-y[i])*t)
T=(0,.22,.5,1.0,1.2,1.5,2.0,2.22,2.6,3.0)
K={'wrist':(0,-11,6,-19,8,-12,7,-13,4,0),'elbow':(0,-5,3,-8,2,-5,1.5,-5,1,0),'tilt':(0,-2.5,3,7.5,6,-1,-6.5,-4,-1,0),
   'turn':(0,-.15,.3,1,1,.45,-.8,-.55,-.1,0),'bx':(0,-6,8,22,18,0,-22,-14,-3,0),'by':(0,16,-18,8,-12,6,-20,10,-3,0)}
def val(n,u): return keys(u,list(zip(T,K[n])))
def motion(u): return {n:val(n,u) for n in K}
def _spring():
    fps=50; n=int(3*fps)+1; x=v=0.0; out=[]
    for i in range(n):
        u=i/fps; target=val('bx',u)+val('tilt',u)*3.2
        v+=((target-x)*150-v*9)/fps; x+=v/fps
        lagv=(x-target)*ss(3.0,2.6,u)
        out.append(lagv)
    return np.array(out)
SPRING=_spring()
def lag(u,delay=0.0): return float(np.interp(max(u-delay,0),np.arange(len(SPRING))/50,SPRING))

_C={}
def cels():
    if not _C:
        _C.update(back=hair_back(),body=body(),drape=drape(),neck=necklace(),lock=lock(),sleeve=sleeve(),arm=arm(),
                  earL=earring((509,876),36,(517,818),(531,916),80),earR=earring((887,884),31,(874,846),(893,922),84))
        for mo in (0,1):
            for eo in (0,1): _C[('head',mo,eo)]=head(mo*1.0,bool(eo))
    return _C

NECK=(705.,975.)
def character(u,idx=0):
    """RGBA character at time u; idx 0 = colour, 1 = line art"""
    C=cels(); m=motion(u); env=np.sin(np.pi*np.clip(u/3,0,1))**0.5
    l1,l2,l3=lag(u),lag(u,.08),lag(u,.16)
    bx,by,tilt,turn=m['bx'],m['by'],m['tilt'],m['turn']
    out=Image.new('RGBA',(W,H),(0,0,0,0))
    def put(cel,fn):
        if idx==1:                                                  # front shapes hide the lines behind them
            cover=warp(cel[0],fn)[...,3]; o=np.array(out); o[...,3]=(o[...,3].astype(np.uint16)*(255-cover)//255).astype(np.uint8)
            out.paste(Image.fromarray(o))
        out.alpha_composite(Image.fromarray(warp(cel[idx],fn)))
    def trunk(x,y):                                   # hips stay, chest and shoulders sway
        w=ss(1900,900,y); return x-bx*0.55*w, y-by*0.6*w
    def headT(x,y,follow=1.0):
        px,py=x-bx*follow, y-by*0.8*follow
        return unrot(px,py,NECK,tilt*follow)
    put(C['back'],lambda x,y: (lambda hx,hy,k: (hx+(l2*1.6)*k+np.sin(y/190-u*8)*16*env*k, hy))(*headT(x,y,1.0),ss(800,1700,y)))
    put(C['body'],trunk)
    def cloth(x,y):
        sx,sy=trunk(x,y); k=ss(1050,1800,y)+0.6*ss(900,1180,x)
        return sx+(np.sin(y/165-u*8.5)*34*k+l2*1.1*k)*env, sy+np.sin(x/140-u*8.5)*18*k*env
    put(C['drape'],cloth)
    put(C['neck'],lambda x,y: (lambda sx,sy: (sx+l1*0.45*ss(1040,1200,y), sy-np.sin(u*2*np.pi*2)*6*env*ss(1040,1200,y)))(*trunk(x,y)))
    eo=0; mo=1 if (0.96<=u<1.36 or 1.96<=u<2.36) else 0
    def headW(x,y):
        hx,hy=headT(x,y)
        w=np.exp(-(((hx-715)/125.)**2+((hy-745)/150.)**2)**1.5)          # features slide across the skull = head turn
        return hx+34*turn*w, hy-5*turn*w
    put(C[('head',mo,eo)],headW)
    put(C['earL'],lambda x,y: (lambda hx,hy: unrot(hx,hy,(517,818),np.clip(l1*0.75,-28,28)))(*headT(x,y)))
    put(C['earR'],lambda x,y: (lambda hx,hy: unrot(hx,hy,(874,846),np.clip(l2*0.75,-28,28)))(*headT(x,y)))
    def lockW(x,y):
        hx,hy=headT(x,y); tx,ty=trunk(x,y); k=ss(760,1150,y)
        sx=hx*(1-k)+tx*k; sy=hy*(1-k)+ty*k; s=ss(800,1750,y)
        return sx+l3*1.9*s+np.sin(y/170-u*8)*20*env*s, sy
    put(C['lock'],lockW)
    elbow=(100.+bx*0.3,1125.+by*0.3)
    put(C['sleeve'],lambda x,y: unrot(x-bx*0.3,y-by*0.45*ss(60,330,x),(100,1150),m['elbow']*0.25))
    def armW(x,y):
        ex,ey=unrot(x-bx*0.3,y-by*0.3,(100,1125),m['elbow'])             # undo elbow
        hx,hy=unrot(ex,ey,(318,668),m['wrist'])                         # undo wrist
        axis=(hx-318)*0.47+(hy-668)*(-0.88)                              # distance beyond the wrist along the arm
        w=ss(-75,45,axis)
        return ex*(1-w)+hx*w, ey*(1-w)+hy*w
    put(C['arm'],armW)
    return out

def hand_tip(u):
    m=motion(u); a=np.radians(m['wrist']); c=np.array((318.,668.)); p=np.array((420.,480.))-c
    p=np.array((p[0]*np.cos(a)-p[1]*np.sin(a),p[0]*np.sin(a)+p[1]*np.cos(a)))+c
    a=np.radians(m['elbow']); c=np.array((100.,1125.)); p=p-c
    return np.array((p[0]*np.cos(a)-p[1]*np.sin(a),p[0]*np.sin(a)+p[1]*np.cos(a)))+c+(m['bx']*0.3,m['by']*0.3)

# ---------------- background and effects ----------------
def mandala():
    s=2400; im=Image.new('RGBA',(s,s),(0,0,0,0)); d=ImageDraw.Draw(im); c=s/2
    def petal(a,r0,r1,w,col,width):
        u=np.array((np.cos(a),np.sin(a))); n=np.array((-u[1],u[0])); P=[]
        for t in np.linspace(0,1,16): P.append(u*(r0+(r1-r0)*t)+n*w*np.sin(np.pi*t)**0.8*(1-t*0.35))
        for t in np.linspace(1,0,16): P.append(u*(r0+(r1-r0)*t)-n*w*np.sin(np.pi*t)**0.8*(1-t*0.35))
        P=[tuple(p+c) for p in P]; d.line(P+P[:1],fill=col,width=width,joint='curve')
    for n,r0,r1,w in ((24,620,860,62),(16,420,600,62),(32,880,1040,40),(48,1070,1160,24)):
        for k in range(n): petal(k*2*np.pi/n,r0,r1,w,(255,190,60,120),7)
    for r in (400,610,870,1055,1175):
        d.ellipse([c-r,c-r,c+r,c+r],outline=(255,190,60,110),width=6)
        for k in range(int(r/9)): a=k*9/r*2*np.pi/1.0; x,y=c+np.cos(a)*(r+18),c+np.sin(a)*(r+18); d.ellipse([x-5,y-5,x+5,y+5],fill=(255,214,120,120))
    return im.resize((1800,1800),Image.LANCZOS)
_BG={}
def background(u):
    if not _BG:
        y=np.linspace(0,1,H)[:,None]; x=np.linspace(0,1,W)[None,:]
        top=np.array([104,8,30.]); mid=np.array([206,44,14.]); bot=np.array([246,128,16.])
        g=np.where((y<0.45)[...,None],top+(mid-top)*(y/0.45)[...,None],mid+(bot-mid)*((y-0.45)/0.55)[...,None])
        glow=np.exp(-(((x-0.66)*1.25)**2+((y-0.38)*2.0)**2)*5)[...,None]
        g=g+(np.array([255,176,40.])-g)*glow*0.75
        _BG['g']=Image.fromarray(np.broadcast_to(g,(H,W,3)).astype(np.uint8)).convert('RGBA'); _BG['m']=mandala()
    im=_BG['g'].copy()
    m=_BG['m'].rotate(u*9,resample=Image.BICUBIC); im.alpha_composite(m,(-190+int(val('bx',u)*-0.5),-170))
    far=Image.new('RGBA',(W//4,H//4),(0,0,0,0)); d=ImageDraw.Draw(far); rng=np.random.default_rng(3)
    for k in range(46):
        x,y,r=rng.uniform(0,W),rng.uniform(0,H),rng.uniform(14,54); y=(y-u*60*rng.uniform(.4,1.4))%H; x+=np.sin(u*1.5+k)*30
        col=[(255,170,40,90),(255,90,40,80),(255,222,120,70)][k%3]; d.ellipse([(x-r)/4,(y-r)/4,(x+r)/4,(y+r)/4],fill=col)
    im.alpha_composite(far.filter(ImageFilter.GaussianBlur(2)).resize((W,H),Image.BICUBIC))
    tor=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(tor)
    for gx,ln,ph in ((40,19,0),(140,8,1.3),(240,5,.4)):
        for i in range(ln):
            x=gx+np.sin(u*2.4+ph+i*0.22)*i*1.8-val('bx',u)*0.35; yy=12+i*56; col=(250,142,8) if i%3 else (255,198,30)
            d.ellipse([x-27,yy-27,x+27,yy+27],fill=(150,54,0,255))
            for k in range(9):
                a=k*0.698+i; d.ellipse([x+np.cos(a)*17-11,yy+np.sin(a)*17-11,x+np.cos(a)*17+11,yy+np.sin(a)*17+11],fill=col+(255,))
            d.ellipse([x-10,yy-10,x+10,yy+10],fill=(255,214,60,255))
    im.alpha_composite(tor.filter(ImageFilter.GaussianBlur(2.2)))
    return im

def speed_lines(u,strength,col=(255,240,206)):
    o=Image.new('RGBA',(W,H),(0,0,0,0))
    if strength<=0.02: return o
    d=ImageDraw.Draw(o); rng=np.random.default_rng(int(u*12.5)+100); c=np.array((640.,780.))
    for k in range(int(80*strength)):
        a=rng.uniform(0,2*np.pi); v=np.array((np.cos(a),np.sin(a))); n=np.array((-v[1],v[0]))
        r0=rng.uniform(760,1000); w=rng.uniform(3,13)*strength
        d.polygon([tuple(c+v*r0),tuple(c+v*1700+n*w),tuple(c+v*1700-n*w)],fill=col+(int(120+110*strength),))
    return o
def smears(u):
    o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o)
    vel=val('wrist',u+0.04)-val('wrist',u-0.08)
    if abs(vel)<5: return o
    tip=hand_tip(u); c=np.array((318.,668.)); v=tip-c; R=np.linalg.norm(v); a0=np.degrees(np.arctan2(v[1],v[0])); s=-np.sign(vel)
    for dr,span,w in ((28,42,9),(66,30,6),(-12,24,5)):
        r=R+dr; ang=np.radians(np.linspace(a0+s*6,a0+s*(6+span*min(abs(vel)/18,1)),14))
        for i in range(len(ang)-1):
            P=[(c[0]+np.cos(t)*r,c[1]+np.sin(t)*r) for t in ang[i:i+2]]
            d.line(P,fill=(255,244,214,int(235*(1-i/13))),width=max(int(w*(1-i/15)),1))
    return o
def petals(u):
    o=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(o); rng=np.random.default_rng(21)
    for i in range(48):
        x0,y0,sp,ph=rng.uniform(0,W),rng.uniform(0,H),rng.uniform(0.4,1),rng.uniform(0,6.3)
        x=x0+np.sin(u*3+ph)*55+lag(u,0.1)*1.6*sp; y=(y0+u*340*sp)%H
        if ((x-715)/250)**2+((y-720)/330)**2<1 or ((x-360)/150)**2+((y-530)/150)**2<1: continue   # never over face or hand
        r=11+17*sp; a=ph+u*5*sp; ca,sa=np.cos(a),np.sin(a); flip=0.25+0.75*abs(np.cos(u*6*sp+ph))
        P=[(x+ca*dx-sa*dy*flip,y+sa*dx+ca*dy*flip) for dx,dy in ((r,0),(r*.3,r*.55),(-r*.7,r*.4),(-r,0),(-r*.7,-r*.4),(r*.3,-r*.55))]
        d.polygon(P,fill=(MARI if i%3 else MARI_H)+(255,),outline=(150,60,0,255))
    return o

def frame(u,impact=0):
    """finished animation frame; impact 1/2 = the two hand-drawn hit frames"""
    ch=character(u)
    if impact:
        bg=Image.new('RGBA',(W,H),(255,236,196,255) if impact==1 else (112,10,28,255))
        bg.alpha_composite(speed_lines(u+impact*0.08,1.0,(214,60,10) if impact==1 else (255,206,60)))
        a=ch.getchannel('A')
        for size,col in ((31,(255,128,8) if impact==1 else (255,240,206)),(15,INK)):
            o=Image.new('RGBA',(W,H),col+(0,)); o.putalpha(a.filter(ImageFilter.MaxFilter(size))); bg.alpha_composite(o)
        bg.alpha_composite(ch); z=1.09 if impact==1 else 1.05
        bg=bg.resize((int(W*z),int(H*z)),Image.BICUBIC); x=int(715*(z-1)); y=int(740*(z-1))
        return bg.crop((x,y,x+W,y+H)).convert('RGB')
    im=background(u)
    k=max(np.exp(-((u-1.06)/0.16)**2),np.exp(-((u-2.06)/0.16)**2),0.55*np.exp(-((u-0.5)/0.1)**2))
    pass
    env=np.sin(np.pi*np.clip(u/3,0,1))**0.5
    sh=Image.new('RGBA',(W,H),(70,0,10,0)); sh.putalpha(ch.getchannel('A').point(lambda v:int(v*0.35))); im.alpha_composite(sh,(int(26*env),int(20*env)))
    rim=Image.new('RGBA',(W,H),(255,232,170,0)); rim.putalpha(ch.getchannel('A').filter(ImageFilter.MaxFilter(9))); im.alpha_composite(rim)
    im.alpha_composite(ch); im.alpha_composite(smears(u))
    p=petals(u)
    if env<0.98: p.putalpha(p.getchannel('A').point(lambda v:int(v*env)))
    im.alpha_composite(p)
    return im.convert('RGB')
