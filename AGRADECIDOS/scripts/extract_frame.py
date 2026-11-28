"""
Extracción del cartón «Agradecidos» de IMG_2434 como PNG RGBA (fondo y ventana transparentes).

Fuente: UN único fotograma real (n.º 9) decodificado en 16 bits con matriz BT.709 exacta.
Pasos:
  1. Homografía (8 esquinas ajustadas: contorno exterior + ventana) -> vista frontal, remuestreo
     Lanczos una sola vez desde el fotograma original.
  2. Alfa geométrico: rectángulo exterior menos ventana, con borde antialias de ~4 px.
  3. Descontaminación del borde: el desenfoque del vídeo mezcla el fondo ~14 px hacia dentro del papel;
     esa franja se sustituye por el tono del papel contiguo (interpolación armónica).
  4. Pulgar: la zona inferior izquierda está tapada en los 71 fotogramas (la mano sujeta el cartón).
     Es papel liso sin escritura: se rellena con el tono del papel circundante + grano real de papel.
     La escritura está protegida y no se toca.
Uso: python3 extract_frame.py <frame16.png> <H_rect.npy> <c9_rect.npy> <model.npy> <out.png> [debug_dir]
"""
import sys, os
import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SRC, HREC, CREC, MODEL, OUT = sys.argv[1:6]
DBG = sys.argv[6] if len(sys.argv) > 6 else None
FRAME = 9

# ---------------------------------------------------------------- 1. geometría
ow, oh, iw, ih, ml, mt = np.load(MODEL)
PAD = 16
W = int(np.ceil(ow + 2 * PAD)); H = int(np.ceil(oh + 2 * PAD))
OX0, OY0, OX1, OY1 = PAD, PAD, PAD + ow, PAD + oh
IX0, IY0 = PAD + ml, PAD + mt
IX1, IY1 = IX0 + iw, IY0 + ih
model = np.float32([[OX0, OY0], [OX1, OY0], [OX1, OY1], [OX0, OY1],
                    [IX0, IY0], [IX1, IY0], [IX1, IY1], [IX0, IY1]])
Hr = np.load(HREC)[FRAME - 1]                       # canónico-rect -> fotograma
c = np.load(CREC)                                   # 8 esquinas ajustadas en canónico-rect
src_pts = cv2.perspectiveTransform(c.reshape(-1, 1, 2).astype(np.float64), Hr).reshape(-1, 2)
Hm, _ = cv2.findHomography(model.astype(np.float64), src_pts, 0)   # asset -> fotograma (mín. cuadrados)
reproj = cv2.perspectiveTransform(model.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 2)
print('reproyección esquinas (px):', np.round(np.linalg.norm(reproj - src_pts, axis=1), 2))

src = cv2.imread(SRC, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0   # BGR float 0..1
img = cv2.warpPerspective(src, Hm, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
img = np.clip(img, 0, 1)

# ---------------------------------------------------------------- 2. alfa geométrico
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
d_out = np.minimum.reduce([xx - OX0, OX1 - xx, yy - OY0, OY1 - yy])          # >0 dentro del contorno
d_in = np.maximum.reduce([IX0 - xx, xx - IX1, IY0 - yy, yy - IY1])           # >0 fuera de la ventana
# distancia (con signo) al borde del papel: >0 sobre el papel
dx = np.maximum(np.maximum(IX0 - xx, xx - IX1), 0); dy = np.maximum(np.maximum(IY0 - yy, yy - IY1), 0)
d_in_eu = np.where((dx > 0) | (dy > 0), np.hypot(dx, dy), d_in)             # euclídea fuera de la ventana
d = np.minimum(d_out, d_in_eu)
RAMP = 4.0
alpha = np.clip(d / RAMP + 0.5, 0, 1)

# ---------------------------------------------------------------- 3/4. máscaras
img8 = (img * 255).astype(np.uint8)
lab = cv2.cvtColor(img8, cv2.COLOR_BGR2LAB).astype(np.float32)
L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
bottom_margin = (yy > IY1 + 4) & (d > 0)
# pulgar primero (L bajo, tono piel) — así no se confunde con la tinta roja
lowerleft = (xx < OX0 + 520) & (yy > IY1 - 120)
thumb_core = lowerleft & (L < 140) & (A > 136) & (B > 145)
ncomp, lbl, st, _ = cv2.connectedComponentsWithStats(thumb_core.astype(np.uint8), 8)
if ncomp > 1:
    thumb_core = lbl == (1 + np.argmax(st[1:, 4]))
thumb_near = cv2.dilate(thumb_core.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
# tinta: componentes rojas del margen inferior que NO tocan el pulgar
text = bottom_margin & (A > 137) & (d >= 16)      # junto a los bordes solo hay mezcla con el fondo, no tinta
ncomp, lbl, st, _ = cv2.connectedComponentsWithStats(text.astype(np.uint8), 8)
bad = np.unique(lbl[thumb_near & text])
keep = np.zeros(ncomp, bool); keep[1:] = st[1:, 4] > 40; keep[bad] = False
text = keep[lbl]
text_protect = cv2.dilate(text.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0
text_protect &= (d >= 16)
HOLE_R = int(os.environ.get('HOLE_R', 95))
hole = cv2.dilate(thumb_core.astype(np.uint8),
                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * HOLE_R + 1, 2 * HOLE_R + 1))) > 0
hole &= ~text_protect

BAND = float(os.environ.get('BAND', 24))
band = (d < BAND)
# destellos del fondo (focos) que penetran más allá de la franja: más claros que el papel 80 px hacia dentro
REF = 80
dists = np.stack([xx - OX0, OX1 - xx, yy - OY0, OY1 - yy])      # izq, der, arriba, abajo
k = np.argmin(dists, 0); dmin = dists.min(0)
rx = np.where(k == 0, OX0 + REF, np.where(k == 1, OX1 - REF, xx)); ry = np.where(k == 2, OY0 + REF, np.where(k == 3, OY1 - REF, yy))
Lb = cv2.medianBlur(L.astype(np.uint8), 9).astype(np.float32)
ref = Lb[np.clip(ry.astype(int), 0, H - 1), np.clip(rx.astype(int), 0, W - 1)]
flare = (d > 0) & (dmin < REF) & (L - ref > float(os.environ.get('FLARE_T', 7))) & ~text_protect
flare = cv2.dilate(flare.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
print('píxeles destello:', int(flare.sum()))
unknown = (hole | band | flare) & ~text_protect
known = (~unknown & (d >= BAND)) | (text_protect & (d > 0))   # la escritura es frontera fija
# solo resolvemos donde el color importa (alfa > 0 o casi)
domain = unknown & (d > -3)
print('píxeles hueco pulgar:', int((hole & (d > 0)).sum()), ' núcleo pulgar:', int(thumb_core.sum()), ' franja borde:', int((band & (d > 0) & ~hole).sum()),
      ' papel total:', int((d > 0).sum()))

# ---------------------------------------------------------------- relleno armónico (Laplace)
def harmonic_fill(img, domain, known):
    idx = -np.ones(domain.shape, np.int64)
    ys, xs = np.nonzero(domain); n = len(ys); idx[ys, xs] = np.arange(n)
    rows, cols, vals = [], [], []
    rhs = np.zeros((n, img.shape[2]), np.float64)
    diag = np.zeros(n)
    for dy_, dx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy_, xs + dx_
        ok = (ny >= 0) & (ny < domain.shape[0]) & (nx >= 0) & (nx < domain.shape[1])
        nyc, nxc = np.clip(ny, 0, domain.shape[0] - 1), np.clip(nx, 0, domain.shape[1] - 1)
        nd = ok & domain[nyc, nxc]
        nk = ok & known[nyc, nxc]
        # vecino incógnita
        rows.append(np.nonzero(nd)[0]); cols.append(idx[nyc[nd], nxc[nd]]); vals.append(-np.ones(nd.sum()))
        diag += nd + nk
        rhs[nk] += img[nyc[nk], nxc[nk]]
        # otros vecinos (fuera de dominio y no conocidos): Neumann (se ignoran)
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag + 1e-9)
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    out = img.copy()
    solve = spla.factorized(M.tocsc())
    for ch in range(img.shape[2]):
        out[ys, xs, ch] = solve(rhs[:, ch])
    return out

filled = harmonic_fill(img.astype(np.float64), domain, known).astype(np.float32)

# grano real del papel para el hueco del pulgar: paso alto de una zona limpia del borde izquierdo
gy0 = int(IY0 + 500); gx0 = int(OX0 + 40)
patch = img[gy0:gy0 + 800, gx0:int(IX0 - 40)]          # papel limpio del margen izquierdo, lejos de bordes
grain = patch - cv2.GaussianBlur(patch, (0, 0), 6)
hole_d = hole & (d > -3)
ys, xs = np.nonzero(hole_d)
def refl(i, n):
    i = i % (2 * n); return np.where(i < n, i, 2 * n - 1 - i)
gy = refl(ys - ys.min(), grain.shape[0]); gx = refl(xs - xs.min(), grain.shape[1])
# fundido suave del grano en el interior del hueco
wgt = cv2.GaussianBlur(hole_d.astype(np.float32), (0, 0), 6)[ys, xs]
filled[ys, xs] += grain[gy, gx] * wgt[:, None]

# transición suave entre original y relleno (evita costuras)
um = cv2.GaussianBlur(unknown.astype(np.float32), (0, 0), 2.0)
um = np.maximum(um, unknown.astype(np.float32))
um[text_protect] = 0
color = img * (1 - um[..., None]) + filled * um[..., None]
color = np.clip(color, 0, 1)

# ---------------------------------------------------------------- salida RGBA
rgba = np.dstack([color, alpha[..., None]])
rgba8 = np.clip(np.round(rgba * 255), 0, 255).astype(np.uint8)
rgba8[..., :3][rgba8[..., 3] == 0] = 0
cv2.imwrite(OUT, rgba8)                              # BGRA -> PNG RGBA
print('guardado', OUT, rgba8.shape)

if DBG:
    os.makedirs(DBG, exist_ok=True)
    v = (img * 255).astype(np.uint8).copy()
    v[thumb_core] = (0, 0, 255); v[hole & ~thumb_core] = (v[hole & ~thumb_core] * 0.5 + np.array([0, 128, 0])).astype(np.uint8)
    v[text_protect & ~text] = (v[text_protect & ~text] * 0.6 + np.array([100, 0, 0])).astype(np.uint8)
    cv2.imwrite(f'{DBG}/masks.jpg', cv2.resize(v, (W // 2, H // 2)))
    cv2.imwrite(f'{DBG}/warp_raw.png', (img * 255).astype(np.uint8))
    np.save(f'{DBG}/Hm.npy', Hm)
