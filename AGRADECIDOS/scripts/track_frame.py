"""Sigue los 8 bordes rectos del cartón (4 exteriores + 4 de la ventana) en IMG_2434.
Salida: corners.npy  (n_frames, 8, 2)  -> outer TL,TR,BR,BL, inner TL,TR,BR,BL (px a resolución completa)."""
import cv2, numpy as np, glob, sys, json
FR = sorted(glob.glob(sys.argv[1] + '/f*.png'))
OUT = sys.argv[2]

def inter(l1, l2):
    # lines as (point, dir)
    p, d = l1; q, e = l2
    A = np.array([d, -e]).T
    t = np.linalg.solve(A, q - p)
    return p + t[0] * d

def refine_edge(gx, gy, a, b, R=40, n=120, tmin=0.08, tmax=0.92, sign=None):
    """busca el máximo de gradiente normal alrededor del segmento a-b; ajusta recta con RANSAC."""
    d = (b - a) / np.linalg.norm(b - a); nrm = np.array([-d[1], d[0]])
    pts = []; w = []
    H, W = gx.shape
    offs = np.arange(-R, R + 1, 0.5)
    for t in np.linspace(tmin, tmax, n):
        c = a + t * (b - a)
        xs = c[0] + offs * nrm[0]; ys = c[1] + offs * nrm[1]
        if xs.min() < 1 or ys.min() < 1 or xs.max() > W - 2 or ys.max() > H - 2: continue
        gxs = cv2.remap(gx, xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR)[0]
        gys = cv2.remap(gy, xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR)[0]
        g = gxs * nrm[0] + gys * nrm[1]
        if sign is not None: g = g * sign
        else: g = np.abs(g)
        i = int(np.argmax(g))
        if g[i] < 3: continue
        # subpixel parabola
        if 0 < i < len(g) - 1:
            den = g[i - 1] - 2 * g[i] + g[i + 1]
            sub = 0.5 * (g[i - 1] - g[i + 1]) / den if den != 0 else 0
        else: sub = 0
        pts.append(c + (offs[i] + sub * 0.5) * nrm); w.append(g[i])
    pts = np.array(pts)
    best = None
    rng = np.random.default_rng(0)
    for _ in range(300):
        i, j = rng.choice(len(pts), 2, replace=False)
        p, q = pts[i], pts[j]
        dd = q - p; L = np.linalg.norm(dd)
        if L < 50: continue
        dd /= L; nn = np.array([-dd[1], dd[0]])
        res = np.abs((pts - p) @ nn)
        inl = res < 1.5
        if best is None or inl.sum() > best.sum(): best = inl
    P = pts[best]
    m = P.mean(0); _, _, vt = np.linalg.svd(P - m)
    return (m, vt[0]), best.mean(), P

def track(init, frames):
    # init: 8 corners approx in frame 0
    C = np.array(init, float)
    allc = []; stats = []
    for k, f in enumerate(frames):
        im = cv2.imread(f, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        im = cv2.GaussianBlur(im, (0, 0), 2.0)
        gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3) / 8
        lines = []; fr = []
        for base in (0, 4):
            q = C[base:base + 4]
            for e in range(4):
                a, b = q[e], q[(e + 1) % 4]
                # exterior: left (BL->TL, e=3) and bottom (BR->BL, e=2) partly hidden by the thumb
                tmin, tmax = 0.08, 0.92
                if base == 0 and e == 3: tmin, tmax = 0.45, 0.95   # left edge: upper half only (BL->TL)
                if base == 0 and e == 2: tmin, tmax = 0.05, 0.55   # bottom edge: right half only (BR->BL)
                l, frac, _ = refine_edge(gx, gy, a, b, R=30 if k else 60, tmin=tmin, tmax=tmax)
                lines.append(l); fr.append(frac)
        newC = []
        for base in (0, 4):
            L = lines[base:base + 4]
            for c in range(4):
                newC.append(inter(L[(c - 1) % 4], L[c]))
        C = np.array(newC); allc.append(C.copy()); stats.append(fr)
        print(k + 1, np.round(fr, 2).tolist(), flush=True)
    return np.array(allc), np.array(stats)

if __name__ == '__main__':
    init = json.loads(sys.argv[3])
    allc, st = track(init, FR)
    np.save(OUT, allc); np.save(OUT.replace('.npy', '_inl.npy'), st)
