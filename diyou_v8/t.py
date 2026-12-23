from illo import *
s=Image.new('RGB',(2400,620))
for i,u in enumerate((0,0.6,1.0,1.4)):
    s.paste(frame(u).crop((0,330,640,1000)).resize((592,620),Image.LANCZOS),(i*600,0))
s.save('work/hand.png')
