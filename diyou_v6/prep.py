from common import *
from rembg import remove, new_session
fr=crop(read(F,1)[0],POSE); fr.save('work/pose.png')
m=remove(fr,session=new_session('u2net_human_seg'),only_mask=True,post_process_mask=True); m.save('work/mask.png')
g=fr.copy(); d=ImageDraw.Draw(g); f=ImageFont.load_default(size=18)
for x in range(0,1080,100): d.line([(x,0),(x,1920)],fill=(255,255,255),width=1); d.text((x+3,4),str(x),fill='white',font=f)
for y in range(0,1920,100): d.line([(0,y),(1080,y)],fill=(255,255,255),width=1); d.text((3,y+3),str(y),fill='white',font=f)
g.save('work/grid.png')
cut=Image.composite(fr,Image.new('RGB',fr.size,(0,60,200)),m); cut.resize((540,960)).save('work/cutcheck.png')
