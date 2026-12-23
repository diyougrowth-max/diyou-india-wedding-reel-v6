import subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
SRC='../diyou_v5/footage/wedding.mp4'; W,H,FPS=1080,1920,25
F=9.48                      # freeze / illustration pose (source seconds)
POSE=(815,600,960)          # centre x, centre y, crop height in source pixels
# one grade for every "DIYOU edit" frame: gentle contrast, calmer reds so skin and yellow stay separate
GRADE=("eq=contrast=1.04:gamma=1.04:saturation=0.95,curves=all='0/0 0.2/0.175 0.5/0.51 0.8/0.835 1/0.985',"
       "colorbalance=rs=-0.035:bs=0.045:rm=-0.02:bm=0.018:rh=-0.01:bh=0.012,unsharp=5:5:0.45")
def read(t,n,graded=True):
    vf = GRADE if graded else 'null'
    raw=subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',SRC,'-vf',vf,'-frames:v',str(n),'-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
    assert len(raw)==n*1920*1080*3
    return [Image.frombuffer('RGB',(1920,1080),raw[i*6220800:(i+1)*6220800]) for i in range(n)]
def crop(im,box,size=(W,H)):
    cx,cy,h=box; w=h*size[0]/size[1]
    x=min(max(cx-w/2,0),1920-w); y=min(max(cy-h/2,0),1080-h)
    return im.resize(size,Image.LANCZOS,box=(x,y,x+w,y+h))
