"""Run from yas root with Pillow and NumPy. Fit mean glyph templates."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import re,numpy as np
root=Path('yas-genshin/src')
out=root/'scanner/artifact_scanner/models'
names='恩典之华 承命之翎 含信之晷 坚贞之盏 公义之冕 尘露一捻 清溪拾羽 玉漏眠迟 韶景倾杯 晴云选冠'.split()
old=sorted(set(re.findall(r'"([^"]{3,6})" => Some\(ArtifactSlot::',(root/'artifact/artifact.rs').read_text('utf8')))-set(names))
def samples(words,sizes,thresholds):
    for size in sizes:
        font=ImageFont.truetype('../yas-train/assets/genshin.ttf',size)
        for i,w in enumerate(words):
            im=Image.new('L',(size*8,size*2))
            ImageDraw.Draw(im).text((0,0),w,font=font,fill=255)
            for t in thresholds:
                b=im.point(lambda p:255 if p>t else 0)
                x=np.asarray(b.crop(b.getbbox()).resize((80,20),Image.Resampling.NEAREST)).flatten()/255.
                yield i,x
weights=np.zeros((len(names+old),1600))
for i,x in samples(names+old,range(14,49,2),[72,112,152,192]):
    weights[i]+=x
weights=np.rint(weights*255/72).astype('uint8')
weights.tofile(out/'titles73.bin')
for words in [names,old]:
    scores=[]
    for i,x in samples(words,range(15,48,2),[90,130,170]):
        sim=weights@x/np.linalg.norm(weights.astype(float),axis=1)/np.linalg.norm(x)
        scores.append((sim.max() if sim.argmax()<10 else 0,sim.argmax()==i))
    print(len(scores),min(scores),max(scores),sum(s>.76 and ok for s,ok in scores),sum(s>.76 for s,ok in scores))

