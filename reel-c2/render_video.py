#!/usr/bin/env python3
"""
THIS IS C2 — reel de 15 s. 67 cortes de 0,2 s + plano final en slow motion.

  SC=2 (por defecto) -> 2160x3840 (4K vertical)   |   SC=1 -> 1080x1920

  python3 render_video.py --frames 6,30,100        # PNGs de revisión
  python3 render_video.py --sheet hoja.jpg          # hoja de contactos
  python3 render_video.py --out master.mp4 --audio c2_audio.wav --out1080 reel_1080.mp4
"""
import os, sys, math, random, argparse, subprocess, glob
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import multiprocessing as mp

SC = int(os.environ.get('SC', '2'))
W, H, FPS = 1080 * SC, 1920 * SC, 30
CUT = 6
NMONT = 67                       # 67 x 0,2 s = 13,4 s de montaje
NF = 450                         # 15 s
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get('WORK', '/tmp/claude-0/s/674240842771/scratchpad')
UP = '/root/.claude/uploads/4cb72eee-e01c-5755-9fcd-f665325851b8'
FR = f'{WORK}/frames4k'

def P(x): return int(round(x * SC))

T_LET = {0: 0.8, 1: 1.0, 2: 1.2, 3: 1.4, 4: 2.0, 5: 2.2}
T_DRAW0, T_IGNITE, T_GHOST = 3.0, 5.4, 2.6
BEAT = 0.4
T_OUT = 13.4

def sstep(x, a=0.0, b=1.0):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
def lerp(a, b, t): return a + (b - a) * t

# ------------------------------------------------------------------ secuencia
VIDS = {
    '8014': [1, 25, 49, 57, 89, 105, 121, 137, 153, 169, 177, 185, 201, 225, 233, 241, 257],
    '8011': [9, 41, 73, 89, 105, 129, 153, 161, 185, 201],
    '8004': [1, 17, 49, 57, 65, 73, 81, 97, 113],
    '8009': [1, 25, 49, 73, 97, 113],
    '8012': [17, 41, 57, 81, 97, 105],
    '8013': [1, 33, 57, 65, 97, 113],
    '8015': [1, 33, 57, 89, 105, 121, 137],
}
STILLS = {
    'S1': ('a5146d42-image.jpg', 0.65), 'S2': ('3baab398-image.jpg', 0.36),
    'S4': ('f160d3e4-image.jpg', 0.52), 'S5': ('afae8662-image.jpg', 0.70),
    'S6': ('fd142b58-image.jpg', 0.52), 'S7': ('d7d5bf33-image.jpg', 0.55),
}
SLOW = {3, 8, 12, 17, 21, 23, 28, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65}   # cortes en speed-ramp / slow-mo
SLOWPOS = [0.0, 0.62, 1.1, 1.45, 1.72, 1.9]                                  # frenada dentro del corte (30 fps)
HERO = ('8004hf', 281)                                                      # plano final: batería a 120 fps
LEAK_CUTS = {5, 9, 13, 19, 24, 29, 35, 43, 51, 59}

def build_sequence():
    rnd = random.Random(11)
    seq = [None] * NMONT
    manual = {
        0: ('8004', 1), 1: ('8013', 33), 3: ('8014', 1),
        4: ('8011', 9), 5: ('8015', 33), 6: ('8012', 41), 7: ('8004', 57),
        8: ('8014', 49), 9: ('8009', 97), 10: ('8011', 41), 11: ('8013', 65),
        12: ('8014', 137), 13: ('8015', 89), 14: ('8004', 73),
        16: ('8012', 17), 17: ('8014', 177), 18: ('8011', 89), 19: ('8009', 113),
        20: ('8015', 121), 21: ('8004', 81), 23: ('8014', 233), 24: ('8012', 81),
        25: ('8013', 105), 26: ('8011', 129),
    }
    stills = {2: 'S7', 15: 'S5', 22: 'S2', 27: 'S1', 31: 'S6', 35: 'S4', 39: 'S5', 43: 'S1',
              47: 'S2', 51: 'S6', 55: 'S4', 63: 'S5'}
    for i, v in manual.items(): seq[i] = ['v', v[0], v[1]]
    for i, s in stills.items(): seq[i] = ['s', s, i]
    recent = []
    names = list(VIDS)
    weights = {'8014': 4, '8011': 2, '8004': 2, '8009': 2, '8012': 2, '8013': 1, '8015': 2}
    for i in range(NMONT):
        if seq[i] is None:
            for _ in range(200):
                v = rnd.choices(names, [weights[n] for n in names])[0]
                st = rnd.choice(VIDS[v])
                prev = seq[i - 1][1] if i and seq[i - 1] else None
                nxt = seq[i + 1][1] if i + 1 < NMONT and seq[i + 1] else None
                if v != prev and v != nxt and (v, st) not in recent[-9:]:
                    break
            seq[i] = ['v', v, st]
            recent.append((v, st))
        elif seq[i][0] == 'v':
            recent.append((seq[i][1], seq[i][2]))
    for i in range(NMONT):
        if seq[i][0] == 'v': seq[i].append('s' if i in SLOW else 'n')
    return seq

# ------------------------------------------------------------------ carga de imágenes
_cache, _nfr = {}, {}
def nframes(vid):
    if vid not in _nfr: _nfr[vid] = len(glob.glob(f'{FR}/{vid}/*.jpg'))
    return _nfr[vid]

def load_vf(vid, idx):
    idx = int(np.clip(idx, 1, nframes(vid)))
    key = (vid, idx)
    if key not in _cache:
        if len(_cache) > 16: _cache.clear()
        im = cv2.imread(f'{FR}/{vid}/{idx:04d}.jpg')
        if im.shape[1] != W: im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        _cache[key] = im
    return _cache[key]

_flow = {}
_dis = None
def get_flow_small(vid, i):
    global _dis
    key = (vid, i)
    if key not in _flow:
        if len(_flow) > 12: _flow.clear()
        if _dis is None: _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        a = cv2.cvtColor(cv2.resize(load_vf(vid, i), (540, 960), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        b = cv2.cvtColor(cv2.resize(load_vf(vid, i + 1), (540, 960), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        _flow[key] = _dis.calc(a, b, None)
    return _flow[key]

def interp_frame(vid, pos):
    """fotograma en posición fraccionaria `pos` (1-based), interpolado por flujo óptico."""
    i = int(math.floor(pos)); a = pos - i
    A = load_vf(vid, i)
    if a < 0.04 or i >= nframes(vid): return A
    B = load_vf(vid, i + 1)
    F = cv2.resize(get_flow_small(vid, i), (W, H), interpolation=cv2.INTER_LINEAR) * (W / 540.0)
    fx, fy = F[..., 0], F[..., 1]
    Aw = cv2.remap(A, XX - a * fx, YY - a * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    Bw = cv2.remap(B, XX + (1 - a) * fx, YY + (1 - a) * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.addWeighted(Aw, 1 - a, Bw, a, 0)

def blend_frame(vid, pos):
    i = int(math.floor(pos)); a = pos - i
    A = load_vf(vid, i)
    if a < 0.04: return A
    return cv2.addWeighted(A, 1 - a, load_vf(vid, i + 1), a, 0)

_still = {}
def load_still(sid):
    if sid not in _still:
        fn, cx = STILLS[sid]
        im = cv2.imread(f'{UP}/{fn}')
        h, w = im.shape[:2]
        cw = int(round(h * 9 / 16))
        x0 = int(np.clip(cx * w - cw / 2, 0, w - cw))
        im = cv2.resize(im[:, x0:x0 + cw], (W, H), interpolation=cv2.INTER_CUBIC)
        bl = cv2.GaussianBlur(im, (0, 0), 2.0 * SC)
        _still[sid] = cv2.addWeighted(im, 1.55, bl, -0.55, 0)     # un poco de nitidez al ampliar
    return _still[sid]

# ------------------------------------------------------------------ geometría global
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.55 * np.clip(((XX - W / 2) / (W * 0.78)) ** 2 + ((YY - H / 2) / (H * 0.70)) ** 2, 0, 1))[..., None]

def blur_small(img, sigma, down=4):
    h, w = img.shape[:2]
    s = cv2.resize(img, (max(1, w // down), max(1, h // down)), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), max(0.5, sigma / down))
    o = cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    if img.ndim == 3 and o.ndim == 2: o = o[..., None]
    return o

def screen(base, add):
    return 1 - (1 - base) * (1 - np.clip(add, 0, 1))

def warp(img, s, dx, dy):
    M = np.float32([[s, 0, (1 - s) * W / 2 + dx], [0, s, (1 - s) * H / 2 + dy]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

# ------------------------------------------------------------------ gradación de color
XS = np.linspace(0, 1, 256).astype(np.float32)
def build_lut(contrast, lift, gamma, sh_b, sh_g, sh_r, hi_r, hi_g, hi_b, expo):
    y = XS ** gamma
    s = XS * XS * (3 - 2 * XS)
    y = y * (1 - contrast) + s * contrast
    y = np.where(y > 0.78, 0.78 + (y - 0.78) * 0.72, y)       # hombro suave
    y = lift + y * (1 - lift)
    sh = (1 - XS) ** 2.2; hi = XS ** 2.6
    b = y + sh_b * sh + hi_b * hi
    g = y + sh_g * sh + hi_g * hi
    r = y + sh_r * sh + hi_r * hi
    lut = np.stack([b, g, r], 1) * expo
    return (np.clip(lut, 0, 1) * 255 + 0.5).astype(np.uint8).reshape(256, 1, 3)

def look(t):
    """parámetros de gradación según el momento del montaje."""
    a = sstep(t, 0.4, 5.2)                       # construcción
    b = sstep(t, T_IGNITE - 0.05, T_IGNITE + 0.3)  # ignición
    P_ = dict(
        contrast=lerp(0.55, 0.50, a), lift=lerp(0.030, 0.020, b), gamma=lerp(1.10, 1.0, a),
        sh_b=lerp(0.075, 0.055, b), sh_g=lerp(0.018, 0.010, b), sh_r=lerp(-0.020, 0.006, b),
        hi_r=lerp(0.010, 0.055, b), hi_g=lerp(0.018, -0.004, b), hi_b=lerp(0.040, 0.050, b),
        expo=lerp(0.70, 0.90, a) * lerp(1.0, 1.06, b),
    )
    sat = lerp(0.40, 0.85, a); sat = lerp(sat, 1.25, b)
    return P_, sat

def sat_matrix(sat):
    lw = np.array([0.114, 0.587, 0.299], np.float32)   # BGR
    return np.eye(3, dtype=np.float32) * sat + (1 - sat) * np.ones((3, 1), np.float32) * lw[None, :]

# ------------------------------------------------------------------ logo C2. (neón real)
class Logo:
    HL = P(820); CY = P(1100); PAD = P(130)

    def __init__(self):
        sk = np.load(f'{WORK}/work/skel.npy').astype(np.uint8)
        kern = np.ones((3, 3), np.float32); kern[1, 1] = 0
        nb = cv2.filter2D(sk, -1, kern, borderType=cv2.BORDER_CONSTANT) * sk
        ys, xs = np.where((nb <= 1) & (sk > 0))
        pts = list(zip(xs, ys))
        if len(pts) == 2: cv2.line(sk, tuple(int(v) for v in pts[0]), tuple(int(v) for v in pts[1]), 1, 1)
        sh, sw = sk.shape
        ys, xs = np.nonzero(sk); n = len(xs)
        idx = -np.ones(sk.shape, np.int64); idx[ys, xs] = np.arange(n)
        rows, cols, wts = [], [], []
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            y2, x2 = ys + dy, xs + dx
            ok = (y2 >= 0) & (x2 >= 0) & (x2 < sw) & (y2 < sh)
            j = np.full(n, -1); j[ok] = idx[y2[ok], x2[ok]]
            m = j >= 0
            w_ = 1.0 if dy == 0 or dx == 0 else 1.414
            rows += [np.arange(n)[m], j[m]]; cols += [j[m], np.arange(n)[m]]; wts += [np.full(m.sum(), w_)] * 2
        g = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 1, n + 1)).tolil()
        def nearest(px, py): return int(np.argmin((xs - px) ** 2 + (ys - py) ** 2))
        top = np.where(xs < 1000)[0]
        for s_, dly in ((int(top[np.argmin(ys[top])]), 0.0), (nearest(1040, 380), 900.0), (nearest(1660, 1540), 3300.0)):
            g[n, s_] = dly or 1e-3
        dist = dijkstra(g.tocsr(), directed=False, indices=n)[:n]
        dist[~np.isfinite(dist)] = np.nanmax(dist[np.isfinite(dist)])
        dist = dist / dist.max()
        sc = self.HL / sk.shape[0]
        tw, th = int(round(sk.shape[1] * sc)), self.HL
        def tube(width_px):
            k = max(3, int(round(width_px / sc)) | 1)
            t = cv2.dilate(sk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
            t = cv2.GaussianBlur(t, (0, 0), 1.2)
            return cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA)
        self.body = tube(13 * SC); self.core = tube(5 * SC)
        _, (iy, ix) = ndi.distance_transform_edt(sk == 0, return_indices=True)
        dist_img = np.full(sk.shape, 1.0, np.float32); dist_img[ys, xs] = dist
        self.T = cv2.resize(dist_img[iy, ix], (tw, th), interpolation=cv2.INTER_LINEAR)
        fill = ndi.binary_fill_holes(self.body > 0.35).astype(np.float32)
        self.fill = cv2.GaussianBlur(fill, (0, 0), 5 * SC)
        self.tw, self.th = tw, th
        self.x0 = W // 2 - tw // 2; self.y0 = self.CY - th // 2
        self.rx0, self.ry0 = self.x0 - self.PAD, self.y0 - self.PAD
        self.rw, self.rh = tw + 2 * self.PAD, th + 2 * self.PAD
        pad = lambda a: np.pad(a, self.PAD)
        self.body, self.core, self.fill = pad(self.body), pad(self.core), pad(self.fill)
        self.T = np.pad(self.T, self.PAD, constant_values=2.0)

    def region(self):
        x0, y0, x1, y1 = self.rx0, self.ry0, self.rx0 + self.rw, self.ry0 + self.rh
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        return (cx0, cy0, cx1, cy1), (cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0)

# ------------------------------------------------------------------ rótulo THIS IS
class Title:
    SIZE = P(300); TRACK = P(16); GAP = P(150); CYT = P(430)
    Y0, Y1 = P(220), P(660)

    def __init__(self):
        font = ImageFont.truetype(f'{HERE}/Anton.ttf', self.SIZE)
        words = ['THIS', 'IS']
        wl = [sum(font.getlength(c) for c in wd) + self.TRACK * (len(wd) - 1) for wd in words]
        x = W / 2 - (wl[0] + self.GAP + wl[1]) / 2
        asc, desc = font.getmetrics()
        self.letters = []
        for wd in words:
            for ch in wd:
                adv = font.getlength(ch); pad = P(30)
                im = Image.new('L', (int(adv) + 2 * pad, asc + desc + 2 * pad), 0)
                ImageDraw.Draw(im).text((pad, pad), ch, font=font, fill=255)
                a = np.asarray(im, np.float32) / 255
                ys, xs = np.nonzero(a > 0.01)
                a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                self.letters.append((a, x + adv / 2, self.CYT, a.shape[1], a.shape[0]))
                x += adv + self.TRACK
            x += self.GAP - self.TRACK

    def canvas(self, ages):
        y0, y1 = self.Y0, self.Y1
        cv_a = np.zeros((y1 - y0, W), np.float32); cv_g = np.zeros_like(cv_a)
        for i, (a, cx, cy, ww, hh) in enumerate(self.letters):
            age = ages[i]
            if age < 0: continue
            k = min(age, 12)
            sc = 1 + 0.65 * (1 - sstep(k, 0, 4)) ** 2
            al = min(1.0, (k + 1) / 2.0)
            w2, h2 = max(2, int(ww * sc)), max(2, int(hh * sc))
            sp = cv2.resize(a, (w2, h2), interpolation=cv2.INTER_LINEAR) * al
            px, py = int(cx - w2 / 2), int(cy - h2 / 2) - y0
            sx0, sy0 = max(0, -px), max(0, -py)
            ex, ey = min(w2, W - px), min(h2, (y1 - y0) - py)
            if ex <= sx0 or ey <= sy0: continue
            np.maximum(cv_a[py + sy0:py + ey, px + sx0:px + ex], sp[sy0:ey, sx0:ex], out=cv_a[py + sy0:py + ey, px + sx0:px + ex])
            gl = 1.0 + 2.2 * (1 - sstep(k, 0, 8))
            np.maximum(cv_g[py + sy0:py + ey, px + sx0:px + ex], sp[sy0:ey, sx0:ex] * gl, out=cv_g[py + sy0:py + ey, px + sx0:px + ex])
        return cv_a, cv_g

# ------------------------------------------------------------------ HUD de "corto" (visor de cámara)
def mono_font(size):
    for p in glob.glob('/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf') + \
             glob.glob('/usr/share/fonts/**/DejaVuSansMono.ttf', recursive=True):
        return ImageFont.truetype(p, size)
    return ImageFont.load_default()

class Hud:
    def __init__(self):
        self.font = mono_font(P(30)); self.small = mono_font(P(24))
        m, L_, th = P(78), P(70), max(2, P(3))
        self.corners = []
        for cx, cy, sx, sy in ((m, P(262), 1, 1), (W - m, P(262), -1, 1), (m, H - P(300), 1, -1), (W - m, H - P(300), -1, -1)):
            a = np.zeros((L_ + th, L_ + th), np.float32)
            a[:th, :] = 1; a[:, :th] = 1
            if sx < 0: a = a[:, ::-1]
            if sy < 0: a = a[::-1, :]
            x0 = cx if sx > 0 else cx - a.shape[1]
            y0 = cy if sy > 0 else cy - a.shape[0]
            self.corners.append((x0, y0, np.ascontiguousarray(a)))
        self.m = m

    def text_patch(self, txt, font, w, h):
        im = Image.new('L', (w, h), 0)
        ImageDraw.Draw(im).text((0, 0), txt, font=font, fill=255)
        return np.asarray(im, np.float32) / 255

    def put(self, img, a, x0, y0, gain):
        reg = img[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
        reg += (1 - reg) * a[..., None] * gain

    def draw(self, img, t, vis):
        if vis <= 0.01: return img
        for x0, y0, a in self.corners: self.put(img, a, x0, y0, 0.55 * vis)
        yb = H - P(300) - P(86)                       # fila inferior (debajo del logo, dentro de la zona segura)
        tc = f'00:00:{int(t):02d}:{int((t % 1) * FPS):02d}'
        pa = self.text_patch(tc, self.font, P(330), P(44))
        self.put(img, pa, W - self.m - pa.shape[1] - P(8), yb, 0.80 * vis)
        pb = self.text_patch('REC', self.font, P(110), P(44))
        self.put(img, pb, self.m + P(40), yb, 0.80 * vis)
        if int(t * 2) % 2 == 0:
            cy = yb + P(21); cx = self.m + P(18)
            roi = img[cy - P(14):cy + P(14), cx - P(14):cx + P(14)]
            ov = roi.copy(); cv2.circle(ov, (P(14), P(14)), P(11), (0.15, 0.10, 0.95), -1, cv2.LINE_AA)
            roi[:] = cv2.addWeighted(roi, 1 - 0.9 * vis, ov, 0.9 * vis, 0)
        return img

# ------------------------------------------------------------------ renderizador
class Reel:
    def __init__(self):
        self.seq = build_sequence()
        self.logo = Logo(); self.title = Title(); self.hud = Hud()
        r = np.random.default_rng(5)
        self.grain = [r.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
        b = np.zeros((H // 8, W // 8), np.float32); b[P(262) // 8:P(604) // 8, P(70) // 8:P(1010) // 8] = 1
        b = cv2.GaussianBlur(b, (0, 0), P(70) / 8)
        self.band = cv2.resize(b, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        self.mottle = cv2.resize(r.normal(0, 1, (H // 64, W // 64)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
        self.cWHITE = np.array([1.0, 1.0, 1.0], np.float32); self.cMINT = np.array([0.94, 1.0, 0.90], np.float32)
        self.cCYAN = np.array([1.0, 0.72, 0.25], np.float32); self.cBLUE = np.array([1.0, 0.35, 0.12], np.float32)
        self.cPURP = np.array([1.0, 0.18, 0.62], np.float32)

    def source(self, f):
        t = f / FPS
        if t >= T_OUT - 1e-6:                       # plano final: slow motion real 120 fps
            i = min(f - int(round(T_OUT * FPS)), 47)
            pos = HERO[1] + float(np.sum([lerp(1.15, 0.45, j / 47.0) for j in range(i)]))
            return blend_frame(HERO[0], pos), ['h']
        c, k = divmod(f, CUT)
        kind = self.seq[c]
        if kind[0] == 's': return load_still(kind[1]), kind
        vid, st, mode = kind[1], kind[2], kind[3]
        if vid == '8004':                           # 120 fps nativos: normal = salto de 4, slow = real 4x
            base = (st - 1) * 4 + 1
            return blend_frame('8004hf', base + (k * 4 if mode == 'n' else k * 1.0)), kind
        if mode == 'n': return load_vf(vid, st + k), kind
        return interp_frame(vid, st + SLOWPOS[k]), kind

    def motion(self, f, kind):
        c, k = divmod(f, CUT); u = (k + 0.5) / CUT
        if kind[0] == 'h':
            i = f - int(round(T_OUT * FPS))
            return lerp(1.04, 1.16, min(i, 47) / 47.0), 0.0, 0.0
        style = (c * 7 + (3 if kind[0] == 's' else 0)) % 5
        s, dx, dy = 1.0, 0.0, 0.0
        if style == 0: s = lerp(1.04, 1.16, u)
        elif style == 1: s = lerp(1.18, 1.04, u)
        elif style == 2: s, dx = 1.10, lerp(-34, 34, u)
        elif style == 3: s, dx = 1.10, lerp(34, -34, u)
        else: s, dy = 1.08, lerp(30, -30, u)
        if kind[0] == 's': s *= 1.03
        if k == 0:
            r = np.random.default_rng(c * 31 + 1)
            dx += r.uniform(-24, 24); dy += r.uniform(-18, 18)
        r2 = np.random.default_rng(f * 7 + 3)       # vibración de cámara en mano, muy ligera
        dx += r2.normal(0, 1.2); dy += r2.normal(0, 1.2)
        return s, dx * SC, dy * SC

    def leak(self, c, k):
        if c not in LEAK_CUTS or k > 2: return None
        a = [0.60, 0.38, 0.16][k]
        r = np.random.default_rng(c * 17)
        h, w = H // 16, W // 16
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = r.choice([0.0, 1.0]) * w; cy = r.uniform(0.15, 0.7) * h
        g = np.exp(-(((xx - cx) / (w * 0.55)) ** 2 + ((yy - cy) / (h * 0.40)) ** 2))
        col = np.array([0.15, 0.45, 1.0], np.float32) if c % 2 else np.array([0.85, 0.25, 0.95], np.float32)
        return cv2.resize((g[..., None] * col) * a, (W, H), interpolation=cv2.INTER_LINEAR)

    def render(self, f):
        t = f / FPS
        c, k = divmod(f, CUT)
        hero = t >= T_OUT - 1e-6
        src, kind = self.source(f)
        s, dx, dy = self.motion(f, kind)
        img8 = warp(src, s, dx, dy)

        # ===== gradación: LUT por canal (S-curve, negros levantados, split-toning) + saturación
        pr, sat = look(t)
        img8 = cv2.LUT(img8, build_lut(**pr))
        img = cv2.transform(img8.astype(np.float32) * (1 / 255.0), sat_matrix(sat))
        post = t >= T_IGNITE
        bph = (t - T_IGNITE) / BEAT
        pulse = float(np.exp(-4.0 * (bph - math.floor(bph)))) if (post and t < T_OUT) else 0.0
        accent = (math.floor(bph) % 4 == 0) if post else False
        img *= (1 + 0.012 * math.sin(f * 1.9) + 0.10 * pulse)
        if hero: img *= 1 - 0.40 * sstep(t, 13.9, 14.8)
        fl = [0.30, 0.10, 0.0, 0.0, 0.0, 0.0][k] * (0.3 if t < 0.4 else 1.0)
        if hero: fl = max(0.0, 0.75 * (1 - (t - T_OUT) * FPS / 7.0))
        img += fl * (1 - img)

        # ===== bloom, halación y destellos anamórficos
        br = cv2.max(img - 0.62, 0) * 2.6
        b8 = cv2.resize(br, (270, 480), interpolation=cv2.INTER_AREA)
        bloom = cv2.GaussianBlur(b8, (0, 0), 3.0) * 0.8 + cv2.GaussianBlur(b8, (0, 0), 10.0) * 0.9
        halo = cv2.GaussianBlur(b8, (0, 0), 7.0)
        streak = cv2.GaussianBlur(cv2.max(b8 - 0.35, 0), (0, 0), sigmaX=34, sigmaY=1.1) * 2.6
        gain = lerp(0.55, 1.0, sstep(t, 0, 5.4)) * (1 + 0.25 * pulse)
        add = bloom * np.array([1.0, 0.82, 0.78], np.float32) + halo * np.array([0.0, 0.10, 0.34], np.float32) \
              + streak * np.array([1.0, 0.55, 0.28], np.float32)
        add = cv2.resize(add * gain, (W, H), interpolation=cv2.INTER_LINEAR)
        img = screen(img, add * 0.55)

        lk = self.leak(c, k) if not hero else None
        if lk is not None: img = screen(img, lk)

        # ===== RGB split en golpes
        ev = 0.0
        for i, tl in T_LET.items():
            a = (t - tl) * FPS
            if 0 <= a < 5: ev = max(ev, 1 - a / 5)
        a = (t - T_IGNITE) * FPS
        if 0 <= a < 14: ev = max(ev, 1.4 * (1 - a / 14))
        if k == 0 and not hero: ev = max(ev, 0.18)
        if hero and 0 <= (t - T_OUT) * FPS < 8: ev = max(ev, 0.9 * (1 - (t - T_OUT) * FPS / 8))
        d = int(round(P(26) * ev)) + P(2)
        img[..., 2] = np.roll(img[..., 2], d, axis=1)
        img[..., 0] = np.roll(img[..., 0], -d, axis=1)

        # ===== fondo atenuado tras el título / cristal ahumado en el logo
        vis_text = sstep(t, 0.7, 1.4); vis_logo = sstep(t, T_GHOST, T_GHOST + 0.8)
        img *= (1 - 0.46 * vis_text * self.band)
        (cx0, cy0, cx1, cy1), (lx0, ly0, lx1, ly1) = self.logo.region()
        fill = self.logo.fill[ly0:ly1, lx0:lx1]
        halo_d = blur_small(np.clip(self.logo.body[ly0:ly1, lx0:lx1], 0, 1), P(40), down=4 * SC)
        reg = img[cy0:cy1, cx0:cx1]
        blurred = blur_small(reg, P(14), down=4 * SC)
        fa = (fill * vis_logo)[..., None]
        reg = reg * (1 - fa) + (blurred * 0.38) * fa
        reg = reg * (1 - 0.35 * np.clip(halo_d * 3, 0, 1)[..., None] * vis_logo)
        img[cy0:cy1, cx0:cx1] = reg
        img *= VIG

        hv = sstep(t, 0.25, 0.6) * (1 - sstep(t, T_IGNITE - 0.35, T_IGNITE + 0.05))
        if hv > 0: img = self.hud.draw(img, t, hv)

        # ===== título THIS  IS
        ages = [(f - round(T_LET[i] * FPS)) if t >= T_LET[i] else -1 for i in range(6)]
        if max(ages) >= 0:
            ca, cg = self.title.canvas(ages)
            ty0, ty1 = self.title.Y0, self.title.Y1
            gl1 = blur_small(cg, P(14), down=2 * SC); gl2 = blur_small(cg, P(46), down=4 * SC)
            add = (gl1[..., None] * 0.9 + gl2[..., None] * 0.8) * np.array([1.0, 0.55, 0.22], np.float32)
            ys = np.linspace(0, 1, ca.shape[0])[:, None, None]
            lcol = (1 - 0.25 * ys) * np.array([1, 1, 1], np.float32) + 0.25 * ys * np.array([1.0, 0.86, 0.72], np.float32)
            reg = img[ty0:ty1]
            reg = screen(reg, add * (0.85 + 0.15 * pulse))
            reg = reg * (1 - 0.35 * blur_small(ca, P(10), 2 * SC)[..., None])
            reg = reg * (1 - ca[..., None]) + lcol * ca[..., None]
            img[ty0:ty1] = reg
            if post:
                a = (t - T_IGNITE) * FPS
                if 0 <= a < 6: img[ty0:ty1] = screen(img[ty0:ty1], ca[..., None] * (1 - a / 6) * 0.9)

        if t >= T_GHOST: img = self.draw_logo(img, t, f, pulse, post)

        # ===== destello / onda de ignición
        a = (t - T_IGNITE) * FPS
        if 0 <= a < 18:
            img = img + max(0, 1 - a / 3.0) * 0.85 * (1 - img)
            dist = np.sqrt((XX - W / 2) ** 2 + (YY - self.logo.CY) ** 2)
            ring = np.exp(-((dist - P(120 + a * 95)) / P(26 + a * 2)) ** 2) * (1 - a / 18) * 0.9
            img = screen(img, ring[..., None] * np.array([1.0, 0.75, 0.55], np.float32))
        if post and accent and pulse > 0.2 and t < T_OUT:
            tint = np.array([1.0, 0.25, 0.55], np.float32) if (math.floor(bph) // 4) % 2 == 0 else np.array([1.0, 0.45, 0.2], np.float32)
            img = screen(img, tint * (0.10 * pulse) * (VIG ** 2))

        # ===== textura de película
        g = cv2.resize(self.grain[f % 6], (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        lum = img[..., 0:1] * 0.114 + img[..., 1:2] * 0.587 + img[..., 2:3] * 0.299
        img += g * (0.040 - 0.022 * lum) + self.mottle * 0.006
        fade = sstep(t, 0, 0.08) * (1 - sstep(t, 14.78, 15.0))
        out = (np.clip(img * fade, 0, 1) * 255 + 0.5).astype(np.uint8)
        r = np.random.default_rng(f * 101 + 9)
        for _ in range(int(r.integers(0, 4))):
            x, y = int(r.uniform(8, W - 8)), int(r.uniform(8, H - 8)); rad = max(1, int(r.uniform(1, 3) * SC / 1.4))
            roi = out[y - rad - 2:y + rad + 3, x - rad - 2:x + rad + 3]
            ov = roi.copy(); cv2.circle(ov, (rad + 2, rad + 2), rad, (225, 225, 225), -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.45, roi, 0.55, 0, roi)
        if r.random() < 0.06 and not hero:
            x = int(r.uniform(0.05, 0.95) * W); ov = out.copy()
            cv2.line(ov, (x, 0), (x + int(r.uniform(-6, 6)) * SC, H), (230, 230, 230), max(1, SC // 2), cv2.LINE_AA)
            cv2.addWeighted(ov, 0.22, out, 0.78, 0, out)
        return out

    def draw_logo(self, img, t, f, pulse, post):
        lg = self.logo
        (cx0, cy0, cx1, cy1), (lx0, ly0, lx1, ly1) = lg.region()
        body = lg.body[ly0:ly1, lx0:lx1]; core = lg.core[ly0:ly1, lx0:lx1]; T = lg.T[ly0:ly1, lx0:lx1]
        rng = np.random.default_rng(f * 13 + 7)
        u = np.clip((t - T_DRAW0) / (T_IGNITE - T_DRAW0), 0, 1)
        p = (u ** 1.5) * 1.02 if t < T_IGNITE else 1.2
        lit = sstep(p - T, 0.0, 0.018)
        front = np.exp(-(((p - T) / 0.022) ** 2)) * (T <= p + 0.03) * (1 if p < 1.0 else 0)
        if t < T_IGNITE:
            flick = 0.78 + 0.22 * rng.random()
            if rng.random() < 0.10: flick *= 0.25
        else:
            a = (t - T_IGNITE) * FPS
            flick = 1.0
            if 4 <= a < 7 and int(a) % 2 == 0: flick = 0.55
            flick *= 1 + 0.35 * max(0.0, 1 - a / 10) + 0.10 * pulse
        ghost_on = sstep(t, T_GHOST, T_GHOST + 0.5)
        ghost = body * (1 - lit) * 0.16 * ghost_on * (0.6 + 0.4 * rng.random())
        bodyL = body * lit * flick; coreL = core * lit * flick
        mix = 0.5 + 0.5 * math.sin(2 * math.pi * (t - T_IGNITE) / 3.2) if post else 0.35
        cOuter = self.cBLUE * (1 - mix) + self.cPURP * mix
        src_glow = (bodyL + 0.9 * front * body)[..., None]
        g1 = blur_small(src_glow, P(7), down=2 * SC); g2 = blur_small(src_glow, P(22), down=4 * SC); g3 = blur_small(src_glow, P(60), down=8 * SC)
        gs = 1.0 if post else (0.55 + 0.45 * u)
        if post: gs *= 1.0 + 0.5 * pulse + 0.7 * max(0, 1 - (t - T_IGNITE) * FPS / 12)
        add = (g1 * self.cCYAN * 1.05 + g2 * cOuter * 1.15 + g3 * cOuter * 1.1) * gs
        reg = img[cy0:cy1, cx0:cx1]
        reg = screen(reg, add)
        reg = screen(reg, ghost[..., None] * np.array([1.0, 0.8, 0.7], np.float32))
        reg = screen(reg, bodyL[..., None] * self.cMINT * 0.95)
        reg = screen(reg, (coreL ** 0.8)[..., None] * self.cWHITE * 1.2)
        if t < T_IGNITE:
            reg = screen(reg, blur_small((front * body)[..., None], P(5), down=2 * SC) * 2.2)
        img[cy0:cy1, cx0:cx1] = reg
        return img

# ------------------------------------------------------------------ main
_reel = None
def _init():
    global _reel
    cv2.setNumThreads(1)
    _reel = Reel()
def _work(f): return _reel.render(f).tobytes()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default=''); ap.add_argument('--sheet', default='')
    ap.add_argument('--out', default=''); ap.add_argument('--out1080', default='')
    ap.add_argument('--audio', default=''); ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--dump', default=f'{WORK}/work/dump')
    a = ap.parse_args()
    if a.frames:
        reel = Reel(); os.makedirs(a.dump, exist_ok=True)
        for fr in [int(x) for x in a.frames.split(',')]:
            cv2.imwrite(f'{a.dump}/f{fr:03d}.png', reel.render(fr)); print('ok', fr, flush=True)
        return
    if a.sheet:
        reel = Reel(); tiles = []
        for c in range(NMONT):
            im = cv2.resize(reel.render(c * CUT + 3), (162, 288), interpolation=cv2.INTER_AREA)
            cv2.putText(im, str(c), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2); tiles.append(im)
        cols = 17
        tiles.append(cv2.resize(reel.render(440), (162, 288), interpolation=cv2.INTER_AREA))
        while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(a.sheet, np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)]))
        return
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-']
    if a.audio: cmd += ['-i', a.audio]
    af = ['-af', 'volume=-4.7dB,alimiter=limit=0.84,afade=t=out:st=14.55:d=0.45', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000']
    both = SC > 1 and a.out and a.out1080
    if both:
        cmd += ['-filter_complex', '[0:v]split=2[a][b];[b]scale=1080:1920:flags=lanczos[c]']
    if a.out:
        cmd += ['-map', '[a]' if both else '0:v'] + (['-map', '1:a'] if a.audio else []) + \
               ['-c:v', 'libx265', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1',
                '-x265-params', 'log-level=error:aq-mode=3'] + (af if a.audio else []) + ['-t', '15', '-movflags', '+faststart', a.out]
    if a.out1080:
        cmd += ['-map', '[c]' if both else '0:v'] + (['-map', '1:a'] if a.audio else []) + \
               ['-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p', '-profile:v', 'high'] + \
               (af if a.audio else []) + ['-t', '15', '-movflags', '+faststart', a.out1080]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    from collections import deque
    with mp.Pool(a.jobs, initializer=_init) as pool:
        pend, done = deque(), 0
        def drain():
            nonlocal done
            pr.stdin.write(pend.popleft().get()); done += 1
            if done % 30 == 0: print('frame', done, flush=True)
        for f in range(NF):                      # ventana acotada: evita acumular fotogramas 4K en RAM
            pend.append(pool.apply_async(_work, (f,)))
            if len(pend) >= a.jobs + 2: drain()
        while pend: drain()
    pr.stdin.close(); pr.wait()

if __name__ == '__main__':
    main()
