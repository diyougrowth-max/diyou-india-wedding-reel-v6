from illo import *
ims=[Image.open('work/pose.png'),frame(0),frame(1.04),frame(1.6),frame(2.04),frame(1.0,1)]
s=Image.new('RGB',(3*720,2*1280))
for i,im in enumerate(ims): s.paste(im.resize((720,1280),Image.LANCZOS),((i%3)*720,(i//3)*1280))
s.save('work/illo_check.png')
a=Image.new('RGB',(1440,1280)); a.paste(Image.open('work/pose.png').crop((0,300,1080,1260)).resize((720,640),Image.LANCZOS),(0,0)); a.paste(ims[1].crop((0,300,1080,1260)).resize((720,640),Image.LANCZOS),(720,0))
a.crop((0,0,1440,640)).resize((2000,889),Image.LANCZOS).save('work/illo_face.png')
