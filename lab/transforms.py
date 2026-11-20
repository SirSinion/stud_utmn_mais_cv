import math

import numpy as np

def eye(n):
    return [[float(i == j) for j in range(n)] for i in range(n)]

def translate(*d):
    m = eye(len(d) + 1)
    for i, v in enumerate(d):
        m[i][-1] = v
    return m

def scale(*s):
    m = eye(len(s) + 1)
    for i, v in enumerate(s):
        m[i][i] = v
    return m

def rotate(deg, n, i=0, j=1):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = eye(n)
    m[i][i], m[i][j], m[j][i], m[j][j] = c, -s, s, c
    return m

def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]

def apply_ops(ops, points, use_numpy):
    n = len(points[0]) + 1
    if use_numpy:
        m = np.eye(n)
        for op in ops:
            m = np.array(op) @ m
        h = np.hstack([np.array(points, float), np.ones((len(points), 1))])
        return m.tolist(), (h @ m.T)[:, :-1].tolist()
    m = eye(n)
    for op in ops:
        m = matmul(op, m)
    return m, [[sum(m[i][k] * (list(p) + [1])[k] for k in range(n)) for i in range(n - 1)] for p in points]
