"""Deterministic synthetic imagery for offline image-processing demonstrations."""
from PIL import Image, ImageDraw, ImageEnhance
import random

LIBRARY = ["Suburban neighborhood", "Rural fields", "Urban blocks", "Open field"]
VIEWS = ["Wide overview", "Neighborhood", "Local area", "Close view"]

def sample_sequence(environment):
    rng=random.Random(42+LIBRARY.index(environment))
    im=Image.new("RGB",(1600,1600),"#81966a")
    d=ImageDraw.Draw(im)
    if environment=="Open field":
        d.rectangle((0,0,1600,1600),fill="#8c9c70")
    elif environment=="Rural fields":
        for x in range(0,1600,320):
            for y in range(0,1600,400):
                d.rectangle((x,y,x+315,y+395),fill=rng.choice(["#a6a56a","#778c51","#b4a77c"]))
                for j in range(x,x+310,12):
                    d.line((j,y,j,y+395),fill="#92945f",width=2)
    else:
        spacing=200 if environment=="Suburban neighborhood" else 125
        for x in range(0,1600,spacing):
            d.rectangle((x,0,x+24,1600),fill="#777a7c")
        for y in range(0,1600,spacing):
            d.rectangle((0,y,1600,y+24),fill="#777a7c")
        for x in range(0,1500,spacing):
            for y in range(0,1500,spacing):
                a,b=x+42,y+40
                w,h=rng.randint(35,65),rng.randint(35,65)
                d.rectangle((a+8,b+8,a+w+8,b+h+8),fill="#55594f")
                d.rectangle((a,b,a+w,b+h),fill=rng.choice(["#9b8174","#777b80","#b3a49a"]))
                d.line((a+w//2,b,a+w//2,b+h),fill="#d0c4b5",width=2)
    for _ in range(0 if environment=="Open field" else (180 if environment!="Rural fields" else 55)):
        x,y=rng.randrange(20,1580),rng.randrange(20,1580)
        r=rng.randrange(8,23)
        d.ellipse((x-r+6,y-r+6,x+r+6,y+r+6),fill="#52664c")
        d.ellipse((x-r,y-r,x+r,y+r),fill=rng.choice(["#426b45","#557a49","#68874e"]))
    return [im.crop((800-r,800-r,800+r,800+r)).resize((800,800),Image.Resampling.LANCZOS) for r in (800,500,280,140)]
