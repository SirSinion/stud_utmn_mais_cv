import math

class Picture:
    def __init__(self, w, h, channels):
        self.w, self.h = w, h
        self.ch = channels

    def copy(self):
        return Picture(self.w, self.h, [c[:] for c in self.ch])

    def pixel(self, x, y):
        i = y * self.w + x
        return tuple(c[i] for c in self.ch)

def clamp(v):
    return 0 if v < 0 else 255 if v > 255 else int(round(v))

def intensity(pic):
    r, g, b = pic.ch
    return [(r[i] + g[i] + b[i]) / 3 for i in range(len(r))]

def histogram(values):
    h = [0] * 256
    for v in values:
        h[clamp(v)] += 1
    return h

def mean_std(values):
    n = len(values)
    m = sum(values) / n
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / n)

def window(values, w, h, x, y, size=11):
    r = size // 2
    return [values[j * w + i] for j in range(max(0, y - r), min(h, y + r + 1))
            for i in range(max(0, x - r), min(w, x + r + 1))]

def per_channel(pic, channels, f):
    out = pic.copy()
    for k in channels:
        out.ch[k] = [clamp(f(v)) for v in pic.ch[k]]
    return out

def brightness(pic, delta, channels=(0, 1, 2)):
    return per_channel(pic, channels, lambda v: v + delta)

def contrast(pic, k):
    m = sum(intensity(pic)) / (pic.w * pic.h)
    return per_channel(pic, (0, 1, 2), lambda v: m + (v - m) * k)

def negative(pic, channels=(0, 1, 2)):
    return per_channel(pic, channels, lambda v: 255 - v)

def swap(pic, a, b):
    out = pic.copy()
    out.ch[a], out.ch[b] = pic.ch[b][:], pic.ch[a][:]
    return out

def flip(pic, horizontal):
    w, h = pic.w, pic.h
    if horizontal:
        idx = [y * w + (w - 1 - x) for y in range(h) for x in range(w)]
    else:
        idx = [(h - 1 - y) * w + x for y in range(h) for x in range(w)]
    return Picture(w, h, [[c[i] for i in idx] for c in pic.ch])

NEIGHBORS = {
    4: [(1, 0), (-1, 0), (0, 1), (0, -1)],
    8: [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy],
}

def blur(pic, connectivity):
    w, h, offs = pic.w, pic.h, NEIGHBORS[connectivity]
    out = []
    for c in pic.ch:
        res = [0] * (w * h)
        for y in range(h):
            for x in range(w):
                s, n = c[y * w + x], 1
                for dx, dy in offs:
                    i, j = x + dx, y + dy
                    if 0 <= i < w and 0 <= j < h:
                        s += c[j * w + i]
                        n += 1
                res[y * w + x] = int(round(s / n))
        out.append(res)
    return Picture(w, h, out)

def sepia(pic):
    r, g, b = pic.ch
    rows = ((0.393, 0.769, 0.189), (0.349, 0.686, 0.168), (0.272, 0.534, 0.131))
    return Picture(pic.w, pic.h, [[clamp(k[0] * r[i] + k[1] * g[i] + k[2] * b[i]) for i in range(len(r))]
                                  for k in rows])

def row_profile(pic, y):
    a = y * pic.w
    rows = [c[a:a + pic.w] for c in pic.ch]
    return rows + [[(rows[0][i] + rows[1][i] + rows[2][i]) / 3 for i in range(pic.w)]]

def contrast_map(pic, method, size=5):
    w, h, v = pic.w, pic.h, intensity(pic)
    if method in NEIGHBORS:
        offs, res = NEIGHBORS[method], []
        for y in range(h):
            for x in range(w):
                d = [abs(v[y * w + x] - v[(y + dy) * w + x + dx])
                     for dx, dy in offs if 0 <= x + dx < w and 0 <= y + dy < h]
                res.append(sum(d) / len(d))
        return res
    s = [[0.0] * (w + 1) for _ in range(h + 1)]
    q = [[0.0] * (w + 1) for _ in range(h + 1)]
    for y in range(h):
        for x in range(w):
            t = v[y * w + x]
            s[y + 1][x + 1] = t + s[y][x + 1] + s[y + 1][x] - s[y][x]
            q[y + 1][x + 1] = t * t + q[y][x + 1] + q[y + 1][x] - q[y][x]
    r, res = size // 2, []
    for y in range(h):
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        for x in range(w):
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            n = (y1 - y0) * (x1 - x0)
            m = (s[y1][x1] - s[y0][x1] - s[y1][x0] + s[y0][x0]) / n
            m2 = (q[y1][x1] - q[y0][x1] - q[y1][x0] + q[y0][x0]) / n
            res.append(math.sqrt(max(0.0, m2 - m * m)))
    return res
