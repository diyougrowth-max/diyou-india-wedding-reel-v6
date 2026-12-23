"""Painted-illustration look derived pixel for pixel from the real frame (no generative model)."""
import numpy as np, cv2
def style(bgr, face=None):
    """bgr: 1080x1920 frame crop. face: (cx,cy,r) keeps finer detail there."""
    h,w=bgr.shape[:2]
    den=cv2.bilateralFilter(bgr,7,30,7)
    # flat painted colour
    flat=cv2.edgePreservingFilter(den,flags=cv2.RECURS_FILTER,sigma_s=28,sigma_r=0.32)
    flat=cv2.bilateralFilter(flat,9,45,9)
    if face is not None:
        m=np.zeros((h,w),np.float32); cx,cy,r=face
        cv2.ellipse(m,(int(cx),int(cy)),(int(r*1.05),int(r*1.3)),0,0,360,1,-1); m=cv2.GaussianBlur(m,(0,0),r*.22)[...,None]
        flat=(flat*(1-m*.7)+den*m*.7).astype(np.uint8)
    lab=cv2.cvtColor(flat,cv2.COLOR_BGR2LAB).astype(np.float32)
    L=lab[...,0]; L=np.clip((L-12)*1.10+18,0,255)
    step=34.0; q=np.floor(L/step); f=L/step-q; soft=np.clip((f-.5)*3.2+.5,0,1)          # soft cel steps
    lab[...,0]=L*.35+((q+soft)*step)*.65
    lab[...,1]=(lab[...,1]-128)*1.10+128; lab[...,2]=(lab[...,2]-128)*1.14+128
    col=cv2.cvtColor(np.clip(lab,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR)
    # bring back embroidery, beads and hair strands from the real frame
    Y=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp=Y-cv2.GaussianBlur(Y,(0,0),3.0); hp=np.sign(hp)*np.clip(np.abs(hp)-3,0,60)
    col=np.clip(col.astype(np.float32)+(np.where(hp>0,hp*.95,hp*.60))[...,None],0,255).astype(np.uint8)
    # ink: extended difference of gaussians, specks removed
    g=cv2.cvtColor(cv2.bilateralFilter(den,9,40,6),cv2.COLOR_BGR2GRAY).astype(np.float32)/255
    a=cv2.GaussianBlur(g,(0,0),1.3); b=cv2.GaussianBlur(g,(0,0),2.1); d=a-0.980*b
    ink=np.where(d>0.0008,0,np.clip(-(d-0.0008)*120,0,1)).astype(np.float32)
    n,lbl,st,_=cv2.connectedComponentsWithStats((ink>.35).astype(np.uint8),8)
    keep=(st[:,cv2.CC_STAT_AREA]>90); keep[0]=False
    ink*=cv2.dilate(keep[lbl].astype(np.uint8),np.ones((3,3),np.uint8))
    ink=cv2.GaussianBlur(ink,(0,0),.7)[...,None]*.88
    line=np.array([20,14,62],np.float32)
    return np.clip(col*(1-ink)+line*ink,0,255).astype(np.uint8)
