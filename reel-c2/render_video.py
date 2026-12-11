#!/usr/bin/env python3
"""
THIS IS C2 — reel de 15 s (1080x1920 @ 30 fps), 75 cortes de 0,2 s exactos.

Uso:
  python3 render_video.py --frames 6,30,100     # vuelca fotogramas PNG para revisar
  python3 render_video.py --out video_only.mp4  # render completo

Necesita WORK (carpeta con frames/<id>/NNNN.jpg, work/skel.npy, fotos) -> ver build_all.sh
"""
import os, sys, math, random, argparse, subprocess, glob
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

W, H, FPS = 1080, 1920, 30
CUT = 6                       # fotogramas por corte (0,2 s)
NCUTS = 75                    # 75 x 0,2 s = 15 s
NF = NCUTS * CUT              # 450 fotogramas
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get('WORK', '/tmp/claude-0/s/674240842771/scratchpad')
UP = '/root/.claude/uploads/4cb72eee-e01c-5755-9fcd-f665325851b8'

# ------------------------------------------------------------------ tiempos clave
T_LET = {0: 0.8, 1: 1.0, 2: 1.2, 3: 1.4,     # T H I S
         4: 2.0, 5: 2.2}                     # I S
T_DRAW0, T_IGNITE = 3.0, 5.4                 # el tubo C2 se enciende 3.0 -> 5.4 s
T_GHOST = 2.6                                # el tubo apagado se insinúa
BEAT = 0.4                                   # 150 bpm
T_OUT = 13.4                                 # empieza el cierre

def sstep(x, a=0.0, b=1.0):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def lerp(a, b, t): return a + (b - a) * t

# ------------------------------------------------------------------ secuencia de 75 cortes
VIDS = {  # inicios válidos (1-based) por vídeo; cada corte usa 6 fotogramas seguidos
    '8014': [1, 25, 49, 57, 89, 105, 121, 137, 153, 169, 177, 185, 201, 225, 233, 241, 257],
    '8011': [9, 41, 73, 89, 105, 129, 153, 161, 185, 201],
    '8004': [1, 17, 49, 57, 65, 73, 81, 97, 113],
    '8009': [1, 25, 49, 73, 97, 113],
    '8012': [17, 41, 57, 81, 97, 105],
    '8013': [1, 33, 57, 65, 97, 113],
    '8015': [1, 33, 57, 89, 105, 121, 137],
}
STILLS = {  # id -> (archivo, centro-x de la cara 0..1, centro-y)
    'S1': ('a5146d42-image.jpg', 0.65, 0.5),   # señalando
    'S2': ('3baab398-image.jpg', 0.36, 0.5),   # perfil
    'S4': ('f160d3e4-image.jpg', 0.52, 0.5),
    'S5': ('afae8662-image.jpg', 0.70, 0.5),
    'S6': ('fd142b58-image.jpg', 0.52, 0.5),
    'S7': ('d7d5bf33-image.jpg', 0.55, 0.5),   # banda + neón C2.
}

def build_sequence():
    rnd = random.Random(11)
    seq = [None] * NCUTS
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
              47: 'S2', 51: 'S6', 55: 'S4', 63: 'S5', 67: 'S1', 71: 'S6'}
    for i, v in manual.items(): seq[i] = ('v',) + v
    for i, s in stills.items(): seq[i] = ('s', s, i)
    last_src, recent = None, []
    names = list(VIDS)
    weights = {'8014': 4, '8011': 2, '8004': 2, '8009': 2, '8012': 2, '8013': 1, '8015': 2}
    for i in range(NCUTS):
        if seq[i] is None:
            for _ in range(200):
                v = rnd.choices(names, [weights[n] for n in names])[0]
                st = rnd.choice(VIDS[v])
                prev = seq[i - 1][1] if i and seq[i - 1] else None
                nxt = seq[i + 1][1] if i + 1 < NCUTS and seq[i + 1] else None
                if v != prev and v != nxt and (v, st) not in recent[-9:]:
                    break
            seq[i] = ('v', v, st)
            recent.append((v, st))
        elif seq[i][0] == 'v':
            recent.append((seq[i][1], seq[i][2]))
    return seq

# ------------------------------------------------------------------ carga de imágenes
_cache = {}
def load_video_frame(vid, idx):
    key = (vid, idx)
    if key not in _cache:
        if len(_cache) > 60: _cache.clear()
        _cache[key] = cv2.imread(f'{WORK}/frames/{vid}/{idx:04d}.jpg')
    return _cache[key]

_still = {}
def load_still(sid):
    if sid not in _still:
        fn, cx, cy = STILLS[sid]
        im = cv2.imread(f'{UP}/{fn}')
        h, w = im.shape[:2]
        cw = int(round(h * 9 / 16))
        x0 = int(np.clip(cx * w - cw / 2, 0, w - cw))
        im = im[:, x0:x0 + cw]
        _still[sid] = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
    return _still[sid]

# ------------------------------------------------------------------ logo C2. (tubo de neón real)
class Logo:
    HL = 820            # alto del logo en pantalla
    CY = 1100           # centro y
    PAD = 130

    def __init__(self):
        sk = np.load(f'{WORK}/work/skel.npy').astype(np.uint8)
        # cerrar el microcorte del tubo exterior de la C
        kern = np.ones((3, 3), np.float32); kern[1, 1] = 0
        nb = cv2.filter2D(sk, -1, kern, borderType=cv2.BORDER_CONSTANT) * sk
        ys, xs = np.where((nb <= 1) & (sk > 0))
        pts = list(zip(xs, ys))
        if len(pts) == 2: cv2.line(sk, tuple(int(v) for v in pts[0]), tuple(int(v) for v in pts[1]), 1, 1)
        sh, sw = sk.shape
        # ---- distancia geodésica a lo largo del tubo (cómo "corre la corriente")
        ys, xs = np.nonzero(sk)
        n = len(xs)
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
        def nearest(px, py):
            d = (xs - px) ** 2 + (ys - py) ** 2
            return int(np.argmin(d))
        top = np.where(xs < 1000)[0]
        seedC = int(top[np.argmin(ys[top])])
        seed2 = nearest(1040, 380)
        seedD = nearest(1660, 1540)
        for s, dly in ((seedC, 0.0), (seed2, 900.0), (seedD, 3300.0)):
            g[n, s] = dly or 1e-3
        dist = dijkstra(g.tocsr(), directed=False, indices=n)[:n]
        dist[~np.isfinite(dist)] = np.nanmax(dist[np.isfinite(dist)])
        dist = dist / dist.max()
        # ---- tubo a escala de pantalla
        sc = self.HL / sk.shape[0]
        tw, th = int(round(sk.shape[1] * sc)), self.HL
        def tube(width_px):
            k = max(3, int(round(width_px / sc)) | 1)
            t = cv2.dilate(sk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
            t = cv2.GaussianBlur(t, (0, 0), 1.2)
            return cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA)
        self.body = tube(13)
        self.core = tube(5)
        # ---- mapa de tiempos de encendido por píxel
        _, (iy, ix) = ndi.distance_transform_edt(sk == 0, return_indices=True)
        tmap = np.zeros(sk.shape, np.float32)
        tmap = dist_img = np.full(sk.shape, 1.0, np.float32)
        dist_img[ys, xs] = dist
        tmap = dist_img[iy, ix]
        self.T = cv2.resize(tmap, (tw, th), interpolation=cv2.INTER_LINEAR)
        # ---- relleno (cristal ahumado dentro de las letras)
        fill = ndi.binary_fill_holes(cv2.resize(self.body, (tw, th)) > 0.35).astype(np.float32)
        self.fill = cv2.GaussianBlur(fill, (0, 0), 5)
        self.tw, self.th = tw, th
        self.x0 = W // 2 - tw // 2
        self.y0 = self.CY - th // 2
        # canvas con margen
        self.rx0, self.ry0 = self.x0 - self.PAD, self.y0 - self.PAD
        self.rw, self.rh = tw + 2 * self.PAD, th + 2 * self.PAD
        def pad(a): return np.pad(a, self.PAD)
        self.body, self.core, self.T, self.fill = pad(self.body), pad(self.core), np.pad(self.T, self.PAD, constant_values=2.0), pad(self.fill)
        self.ncl = (self.rx0 < 0)  # por si el margen se sale
        print('logo', tw, th, 'region', self.rw, self.rh, 'x0', self.rx0)

    def region(self, frame_h=H, frame_w=W):
        x0, y0, x1, y1 = self.rx0, self.ry0, self.rx0 + self.rw, self.ry0 + self.rh
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(frame_w, x1), min(frame_h, y1)
        return (cx0, cy0, cx1, cy1), (cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0)

# ------------------------------------------------------------------ rótulo THIS IS
class Title:
    SIZE = 300
    TRACK = 16
    GAP = 150
    CYT = 430          # centro vertical de la línea

    def __init__(self):
        font = ImageFont.truetype(f'{HERE}/Anton.ttf', self.SIZE)
        words = ['THIS', 'IS']
        wl = []
        for wd in words:
            ws = [font.getlength(c) for c in wd]
            wl.append(sum(ws) + self.TRACK * (len(wd) - 1))
        total = wl[0] + self.GAP + wl[1]
        x = W / 2 - total / 2
        self.letters = []   # (sprite RGBA float, cx, cy)
        asc, desc = font.getmetrics()
        bb = font.getbbox('H')
        capH = bb[3] - bb[1]
        for wi, wd in enumerate(words):
            for ch in wd:
                adv = font.getlength(ch)
                pad = 30
                im = Image.new('L', (int(adv) + 2 * pad, asc + desc + 2 * pad), 0)
                ImageDraw.Draw(im).text((pad, pad), ch, font=font, fill=255)
                a = np.asarray(im, np.float32) / 255
                ys, xs = np.nonzero(a > 0.01)
                a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                hh, ww = a.shape
                cx = x + adv / 2
                cy = self.CYT
                self.letters.append((a, cx, cy, ww, hh))
                x += adv + self.TRACK
            x += self.GAP - self.TRACK
        self.capH = capH
        print('title cap', capH, 'width', total)

    def sprite_canvas(self, ages, t, hit):
        """devuelve (alpha, glow_src) en la región de la banda de título (y 200..700)."""
        y0, y1 = 220, 660
        cv_a = np.zeros((y1 - y0, W), np.float32)
        cv_g = np.zeros_like(cv_a)
        rgb_shift = 0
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
            reg = cv_a[py + sy0:py + ey, px + sx0:px + ex]
            np.maximum(reg, sp[sy0:ey, sx0:ex], out=reg)
            gl = 1.0 + 2.2 * (1 - sstep(k, 0, 8))
            reg2 = cv_g[py + sy0:py + ey, px + sx0:px + ex]
            np.maximum(reg2, sp[sy0:ey, sx0:ex] * gl, out=reg2)
        return cv_a, cv_g, (y0, y1)

# ------------------------------------------------------------------ utilidades de imagen
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = 1 - 0.55 * np.clip(((xx - W / 2) / (W * 0.78)) ** 2 + ((yy - H / 2) / (H * 0.70)) ** 2, 0, 1)
VIG = VIG[..., None]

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

def lum(x): return (x[..., 0] * 0.114 + x[..., 1] * 0.587 + x[..., 2] * 0.299)[..., None]

# ------------------------------------------------------------------ renderizador
class Reel:
    def __init__(self):
        self.seq = build_sequence()
        self.logo = Logo()
        self.title = Title()
        self.rng = np.random.default_rng(5)
        b = np.zeros((H, W), np.float32); b[262:604, 70:1010] = 1
        self.band = cv2.GaussianBlur(b, (0, 0), 70)[..., None]
        # ruido de grano precalculado (varias láminas)
        self.grain = [self.rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(8)]
        # colores (BGR 0..1)
        self.cWHITE = np.array([1.0, 1.0, 1.0], np.float32)
        self.cMINT = np.array([0.94, 1.0, 0.90], np.float32)
        self.cCYAN = np.array([1.0, 0.72, 0.25], np.float32)    # (b,g,r) cian-azul
        self.cBLUE = np.array([1.0, 0.35, 0.12], np.float32)
        self.cPURP = np.array([1.0, 0.18, 0.62], np.float32)

    # ---- fuente de un fotograma
    def source(self, f):
        c, k = divmod(f, CUT)
        kind = self.seq[c]
        if kind[0] == 'v':
            vid, st = kind[1], kind[2]
            n = len(glob.glob(f'{WORK}/frames/{vid}/*.jpg'))
            fi = min(st + k, n)
            return load_video_frame(vid, fi), kind
        return load_still(kind[1]), kind

    def motion(self, f, kind):
        c, k = divmod(f, CUT)
        u = (k + 0.5) / CUT
        style = (c * 7 + (3 if kind[0] == 's' else 0)) % 5
        s, dx, dy = 1.0, 0.0, 0.0
        if style == 0: s = lerp(1.04, 1.16, u)
        elif style == 1: s = lerp(1.18, 1.04, u)
        elif style == 2: s, dx = 1.10, lerp(-34, 34, u)
        elif style == 3: s, dx = 1.10, lerp(34, -34, u)
        else: s, dy = 1.08, lerp(30, -30, u)
        if kind[0] == 's': s *= 1.03
        # sacudida al inicio del corte
        if k == 0:
            r = np.random.default_rng(c * 31 + 1)
            dx += r.uniform(-24, 24); dy += r.uniform(-18, 18)
        elif k == 1:
            dx *= 1.0
        return s, dx, dy

    def render(self, f):
        t = f / FPS
        c, k = divmod(f, CUT)
        src, kind = self.source(f)
        s, dx, dy = self.motion(f, kind)
        img = warp(src, s, dx, dy).astype(np.float32) / 255.0

        # ===== fases de color / luz
        post = t >= T_IGNITE
        sat = lerp(0.30, 0.70, sstep(t, 0.5, 5.2)); sat = lerp(sat, 1.20, sstep(t, T_IGNITE - 0.05, T_IGNITE + 0.35))
        bright = lerp(0.62, 0.90, sstep(t, 0.0, 5.0)); bright = lerp(bright, 1.0, sstep(t, T_IGNITE, T_IGNITE + 0.3))
        contr = lerp(1.25, 1.12, sstep(t, 0, 5.4))
        L = lum(img)
        img = L + (img - L) * sat
        img = (img - 0.5) * contr + 0.5
        # tintes azul en sombras / magenta en luces
        sh = (1 - np.clip(L * 1.4, 0, 1)) ** 2
        img[..., 0] += 0.10 * sh[..., 0] * (1 - 0.4 * sstep(t, 4, 6))     # azul
        img[..., 2] += 0.03 * sh[..., 0]
        img = np.clip(img, 0, 1) * bright

        # pulso de beat tras la ignición
        bph = (t - T_IGNITE) / BEAT
        pulse = float(np.exp(-4.0 * (bph - math.floor(bph)))) if post and t < T_OUT + 1.2 else 0.0
        accent = (math.floor(bph) % 4 == 0) if post else False
        if post: img = img * (1 + 0.14 * pulse)
        # fundido final del fondo
        bgf = 1 - 0.78 * sstep(t, T_OUT, 14.7)
        img *= bgf

        # flash al inicio de cada corte (el "paso" visual)
        fl = [0.30, 0.10, 0.0, 0, 0, 0][k]
        if t < 0.4: fl = fl * 0.3
        img = img + fl * (1 - img)

        # RGB split en golpes de título / ignición
        ev = 0.0
        for i, tl in T_LET.items():
            a = (t - tl) * FPS
            if 0 <= a < 5: ev = max(ev, 1 - a / 5)
        a = (t - T_IGNITE) * FPS
        if 0 <= a < 14: ev = max(ev, 1.4 * (1 - a / 14))
        if k == 0: ev = max(ev, 0.18)
        if ev > 0.02:
            d = int(round(26 * ev))
            img[..., 2] = np.roll(img[..., 2], d, axis=1)
            img[..., 0] = np.roll(img[..., 0], -d, axis=1)

        # ===== atenuar el fondo detrás del título (legibilidad)
        vis_text = sstep(t, 0.7, 1.4)
        vis_logo = sstep(t, T_GHOST, T_GHOST + 0.8)
        # banda del título (rectángulo difuminado)
        band = self.band
        img *= (1 - 0.46 * vis_text * band)
        # cristal ahumado dentro del logo + halo oscuro
        (cx0, cy0, cx1, cy1), (lx0, ly0, lx1, ly1) = self.logo.region()
        fill = self.logo.fill[ly0:ly1, lx0:lx1]
        halo = blur_small(np.clip(self.logo.body[ly0:ly1, lx0:lx1] * 1.0, 0, 1), 40)
        reg = img[cy0:cy1, cx0:cx1]
        blurred = blur_small(reg, 14, down=4)
        fa = (fill * vis_logo)[..., None]
        reg = reg * (1 - fa) + (blurred * 0.38) * fa
        reg = reg * (1 - 0.35 * np.clip(halo * 3, 0, 1)[..., None] * vis_logo)
        img[cy0:cy1, cx0:cx1] = reg
        img *= VIG

        # ===== TÍTULO "THIS  IS"
        ages = [(f - round(T_LET[i] * FPS)) if t >= T_LET[i] else -1 for i in range(6)]
        if max(ages) >= 0:
            ca, cg, (ty0, ty1) = self.title.sprite_canvas(ages, t, ev)
            gl1 = blur_small(cg, 14, down=2); gl2 = blur_small(cg, 46, down=4)
            tint = np.array([1.0, 0.55, 0.22], np.float32)  # azul eléctrico
            add = (gl1[..., None] * 0.9 + gl2[..., None] * 0.8) * tint
            # los letras ligeramente azuladas abajo
            ys = np.linspace(0, 1, ca.shape[0])[:, None, None]
            lcol = (1 - 0.25 * ys) * np.array([1, 1, 1], np.float32) + 0.25 * ys * np.array([1.0, 0.86, 0.72], np.float32)
            reg = img[ty0:ty1]
            reg = screen(reg, add * (0.85 + 0.15 * pulse))
            # sombra suave para separar del fondo
            reg = reg * (1 - 0.35 * blur_small(ca, 10, 2)[..., None])
            reg = reg * (1 - ca[..., None]) + lcol * ca[..., None]
            # destello blanco en el golpe de cada letra
            img[ty0:ty1] = reg
            if post:
                a = (t - T_IGNITE) * FPS
                if 0 <= a < 6:   # las letras se "recargan" con la ignición
                    img[ty0:ty1] = screen(img[ty0:ty1], ca[..., None] * (1 - a / 6) * 0.9)

        # ===== LOGO C2. (tubo de neón)
        if t >= T_GHOST:
            img = self.draw_logo(img, t, f, pulse, accent, post)

        # ===== destello / onda de ignición
        a = (t - T_IGNITE) * FPS
        if 0 <= a < 18:
            fx = max(0, 1 - a / 3.0) * 0.85
            img = img + fx * (1 - img)
            # onda expansiva
            cx, cy = W / 2, self.logo.CY
            r = 120 + a * 95
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            ring = np.exp(-((dist - r) / (26 + a * 2)) ** 2) * (1 - a / 18) * 0.9
            col = np.array([1.0, 0.75, 0.55], np.float32)
            img = screen(img, ring[..., None] * col)
        # golpes de beat en acento: tinte
        if post and accent and pulse > 0.2 and t < T_OUT:
            tint = np.array([1.0, 0.25, 0.55], np.float32) if (math.floor(bph) // 4) % 2 == 0 else np.array([1.0, 0.45, 0.2], np.float32)
            img = screen(img, tint * (0.10 * pulse) * (VIG ** 2))

        # ===== grano y salida
        g = cv2.resize(self.grain[f % 8], (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        img = img + g * 0.028
        # entrada y salida a negro
        fade = sstep(t, 0, 0.08) * (1 - sstep(t, 14.8, 15.0))
        img = np.clip(img * fade, 0, 1)
        return (img * 255 + 0.5).astype(np.uint8)

    # ---- logo con encendido progresivo
    def draw_logo(self, img, t, f, pulse, accent, post):
        lg = self.logo
        (cx0, cy0, cx1, cy1), (lx0, ly0, lx1, ly1) = lg.region()
        body = lg.body[ly0:ly1, lx0:lx1]; core = lg.core[ly0:ly1, lx0:lx1]; T = lg.T[ly0:ly1, lx0:lx1]
        rng = np.random.default_rng(f * 13 + 7)
        # progreso del encendido (acelera: tensión creciente)
        u = np.clip((t - T_DRAW0) / (T_IGNITE - T_DRAW0), 0, 1)
        p = (u ** 1.5) * 1.02 if t < T_IGNITE else 1.2
        lit = sstep(p - T, 0.0, 0.018)
        front = np.exp(-(((p - T) / 0.022) ** 2)) * (T <= p + 0.03) * (1 if p < 1.0 else 0)
        # parpadeo de neón
        if t < T_IGNITE:
            flick = 0.78 + 0.22 * rng.random()
            if rng.random() < 0.10: flick *= 0.25
        else:
            a = (t - T_IGNITE) * FPS
            flick = 1.0
            if 4 <= a < 7 and int(a) % 2 == 0: flick = 0.55   # pequeña vacilación tras encender
            flick *= 1 + 0.35 * max(0.0, 1 - a / 10) + 0.10 * pulse
        ghost_on = sstep(t, T_GHOST, T_GHOST + 0.5)
        ghost = body * (1 - lit) * 0.16 * ghost_on * (0.6 + 0.4 * rng.random())
        bodyL = body * lit * flick
        coreL = core * lit * flick
        # color del resplandor: oscila azul <-> violeta con el tiempo
        mix = 0.5 + 0.5 * math.sin(2 * math.pi * (t - T_IGNITE) / 3.2) if post else 0.35
        cOuter = self.cBLUE * (1 - mix) + self.cPURP * mix
        src_glow = (bodyL + 0.9 * front * body)[..., None]
        g1 = blur_small(src_glow, 7, down=2)
        g2 = blur_small(src_glow, 22, down=4)
        g3 = blur_small(src_glow, 60, down=8)
        gs = 1.0 if post else (0.55 + 0.45 * u)
        if post: gs *= 1.0 + 0.5 * pulse + 0.7 * max(0, 1 - (t - T_IGNITE) * FPS / 12)
        add = g1 * self.cCYAN * 1.05 + g2 * cOuter * 1.15 + g3 * cOuter * 1.1
        add = add * gs
        reg = img[cy0:cy1, cx0:cx1]
        reg = screen(reg, add)
        # tubo apagado (vidrio) + tubo encendido
        reg = screen(reg, ghost[..., None] * np.array([1.0, 0.8, 0.7], np.float32))
        body_c = (bodyL)[..., None] * self.cMINT * 0.95
        reg = screen(reg, body_c)
        reg = screen(reg, (coreL ** 0.8)[..., None] * self.cWHITE * 1.2)
        # chispa blanca en el frente de la corriente
        if t < T_IGNITE:
            sp = blur_small((front * body)[..., None], 5, down=2)
            reg = screen(reg, sp * 2.2)
        img[cy0:cy1, cx0:cx1] = reg
        return img

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--sheet', default='')
    ap.add_argument('--dump', default=f'{WORK}/work/dump')
    a = ap.parse_args()
    reel = Reel()
    if a.sheet:   # hoja de contactos de los 75 cortes (fotograma central)
        tiles = []
        for c in range(NCUTS):
            fr = reel.render(c * CUT + 3)
            im = cv2.resize(fr, (162, 288))
            cv2.putText(im, str(c), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(im)
        cols = 15
        rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(NCUTS // cols)]
        cv2.imwrite(a.sheet, np.vstack(rows))
        return
    if a.frames:
        os.makedirs(a.dump, exist_ok=True)
        for fr in [int(x) for x in a.frames.split(',')]:
            cv2.imwrite(f'{a.dump}/f{fr:03d}.png', reel.render(fr))
            print('ok', fr)
        return
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
           '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
           '-profile:v', 'high', '-movflags', '+faststart', a.out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(NF):
        pr.stdin.write(reel.render(f).tobytes())
        if f % 30 == 0: print('frame', f, flush=True)
    pr.stdin.close(); pr.wait()

if __name__ == '__main__':
    main()
