from PIL import Image, ImageFont, features
import numpy as np
im=Image.open('hi.png').convert('RGB'); s=im.width/4167
box=tuple(int(v*s) for v in (760,480,3260,1300))
a=np.asarray(im.crop(box)).astype(float)
bg=np.median(a[:20,:20].reshape(-1,3),axis=0)
# alpha from distance to the ivory background; colour taken from the source pixels
d=np.clip((bg-a).max(axis=2),0,255)
alpha=np.clip((d-25)/90,0,1)
rgba=np.dstack([a,alpha*255]).astype(np.uint8)
L=Image.fromarray(rgba,'RGBA'); L=L.crop(L.getchannel('A').point(lambda v:255 if v>40 else 0).getbbox())
L.save('logo_colour.png')
w=Image.new('RGBA',L.size,(255,255,255,255)); w.putalpha(L.getchannel('A')); w.save('logo_white.png')
print(L.size, 'raqm', features.check('raqm'))
f=ImageFont.truetype('Raleway.ttf',60)
print(f.get_variation_names()[:9])
print('rupee', f.getmask('₹').getbbox(), f.getmask('\ue000').getbbox())
