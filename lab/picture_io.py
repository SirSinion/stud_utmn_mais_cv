from PIL import Image

from .imgmath import Picture

MAX_SIDE = 480

def load(path):
    img = Image.open(path).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    data = img.tobytes()
    return Picture(img.width, img.height, [list(data[k::3]) for k in range(3)])

def to_pil(pic):
    r, g, b = pic.ch
    return Image.frombytes("RGB", (pic.w, pic.h), bytes(v for i in range(len(r)) for v in (r[i], g[i], b[i])))

def save(pic, path):
    to_pil(pic).save(path)
