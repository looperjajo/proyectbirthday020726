"""Ajuste robusto de los 8 bordes del cartón en un fotograma rectificado.
Para cada muestra a lo largo del borde: nivel papel (dentro) vs nivel fondo (fuera); se toma el
cruce al 50 % solo si hay contraste suficiente; RANSAC para la recta."""
import cv2, numpy as np, sys
def fit_edges(img, OX0, OX1, OY0, OY1, IX0, IX1, IY0, IY1, exclude=None, verbose=True):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    g = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.2)
    res = {}
    # (name, orientation, nominal coord, along-range, paper side sign: +1 paper at larger coord)
    edges = [('top', 'h', OY0, (OX0 + 40, OX1 - 40), +1), ('bottom', 'h', OY1, (OX0 + 40, OX1 - 40), -1),
             ('left', 'v', OX0, (OY0 + 40, OY1 - 40), +1), ('right', 'v', OX1, (OY0 + 40, OY1 - 40), -1),
             ('itop', 'h', IY0, (IX0 + 30, IX1 - 30), -1), ('ibottom', 'h', IY1, (IX0 + 30, IX1 - 30), +1),
             ('ileft', 'v', IX0, (IY0 + 30, IY1 - 30), -1), ('iright', 'v', IX1, (IY0 + 30, IY1 - 30), +1)]
    for name, o, c0, (a0, a1), s in edges:
        pts = []
        for a in range(a0, a1, 6):
            if o == 'h': prof = g[c0 - 45:c0 + 46, a - 2:a + 3].mean(1)
            else: prof = g[a - 2:a + 3, c0 - 45:c0 + 46].mean(0)
            if exclude is not None:
                x, y = (a, c0) if o == 'h' else (c0, a)
                if exclude[y, x]: continue
            P = np.median(prof[45 + s * 30: 45 + s * 44: s]) if s > 0 else np.median(prof[45 - 44:45 - 30])
            B = np.median(prof[45 - s * 44: 45 - s * 30: s]) if s > 0 else np.median(prof[45 + 30:45 + 44])
            if abs(P - B) < 18: continue
            mid = (P + B) / 2
            q = prof - mid
            cand = np.where(np.sign(q[:-1]) != np.sign(q[1:]))[0]
            if len(cand) == 0: continue
            i = cand[np.argmin(np.abs(cand - 45))]
            frac = q[i] / (q[i] - q[i + 1])
            pos = c0 - 45 + i + frac
            pts.append((a, pos))
        pts = np.array(pts)
        # RANSAC line pos = m*a + b
        best = None; rng = np.random.default_rng(1)
        for _ in range(500):
            i, j = rng.choice(len(pts), 2, replace=False)
            if pts[i, 0] == pts[j, 0]: continue
            m = (pts[j, 1] - pts[i, 1]) / (pts[j, 0] - pts[i, 0]); b = pts[i, 1] - m * pts[i, 0]
            inl = np.abs(pts[:, 1] - (m * pts[:, 0] + b)) < 2.0
            if best is None or inl.sum() > best.sum(): best = inl
        m, b = np.polyfit(pts[best, 0], pts[best, 1], 1)
        r = pts[best, 1] - (m * pts[best, 0] + b)
        res[name] = (o, m, b)
        if verbose:
            print(f'{name:8s} n={len(pts):4d} inl={best.mean():.2f} pos@start={m*a0+b:8.2f} pos@end={m*a1+b:8.2f} rms={r.std():.2f}')
    return res

def corners_from(res):
    def inter(h, v):
        _, mh, bh = res[h]; _, mv, bv = res[v]
        # y = mh*x + bh ; x = mv*y + bv
        y = (mh * bv + bh) / (1 - mh * mv); x = mv * y + bv
        return np.array([x, y])
    out = [inter('top', 'left'), inter('top', 'right'), inter('bottom', 'right'), inter('bottom', 'left'),
           inter('itop', 'ileft'), inter('itop', 'iright'), inter('ibottom', 'iright'), inter('ibottom', 'ileft')]
    return np.array(out)
