"""Funciones comunes de limpieza del cartón (espacio rectificado ~frontal).

clean_card(img, d, box, hole_core=None) -> (color, um, info)
  img : BGR float32 0..1 en espacio rectificado
  d   : distancia con signo al borde del papel (>0 sobre el papel), en px
  box : dict con OX0, OX1, OY0, OY1, IX0, IX1, IY0, IY1 (bordes aproximados, ejes casi alineados)
  hole_core : máscara opcional del pulgar (si None, se detecta)
  color : colores limpios (fondo eliminado de la franja del borde, destellos y pulgar rellenados)
  um    : peso 0..1 de la zona sustituida (0 = píxel original intacto)
"""
import os
import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

BAND = 24.0
FLARE_T = 7.0
HOLE_R = 110
REF = 80


def quad_signed_distance(xx, yy, quad):
    """Distancia con signo (positiva dentro) a un cuadrilátero convexo: mínimo de las distancias a sus 4 rectas."""
    q = np.asarray(quad, np.float64); c = q.mean(0)
    out = None
    for i in range(4):
        p, r = q[i], q[(i + 1) % 4]
        t = (r - p) / np.linalg.norm(r - p); n = np.array([-t[1], t[0]])
        if np.dot(c - p, n) < 0: n = -n
        sd = (xx - p[0]) * n[0] + (yy - p[1]) * n[1]
        out = sd if out is None else np.minimum(out, sd)
    return out


def paper_distance(xx, yy, corners8):
    """d > 0 sobre el papel: dentro del contorno exterior y fuera de la ventana."""
    d_out = quad_signed_distance(xx, yy, corners8[:4])
    d_win = quad_signed_distance(xx, yy, corners8[4:])
    return np.minimum(d_out, -d_win)


def harmonic_fill(img, domain, known):
    idx = -np.ones(domain.shape, np.int64)
    ys, xs = np.nonzero(domain); n = len(ys); idx[ys, xs] = np.arange(n)
    rows, cols, vals = [], [], []
    rhs = np.zeros((n, img.shape[2]), np.float64)
    diag = np.zeros(n)
    Hh, Ww = domain.shape
    for dy_, dx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy_, xs + dx_
        ok = (ny >= 0) & (ny < Hh) & (nx >= 0) & (nx < Ww)
        nyc, nxc = np.clip(ny, 0, Hh - 1), np.clip(nx, 0, Ww - 1)
        nd = ok & domain[nyc, nxc]
        nk = ok & known[nyc, nxc]
        rows.append(np.nonzero(nd)[0]); cols.append(idx[nyc[nd], nxc[nd]]); vals.append(-np.ones(nd.sum()))
        diag += nd + nk
        rhs[nk] += img[nyc[nk], nxc[nk]]
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag + 1e-9)
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    out = img.copy()
    solve = spla.factorized(M.tocsc())
    for ch in range(img.shape[2]):
        out[ys, xs, ch] = solve(rhs[:, ch])
    return out


def detect_thumb_core(img, d, box):
    H, W = d.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lab = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    lowerleft = (xx < box['OX0'] + 520) & (yy > box['IY1'] - 120)
    core = lowerleft & (L < 140) & (A > 136) & (B > 145)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), 8)
    if n > 1:
        core = lbl == (1 + np.argmax(st[1:, 4]))
    return core


def clean_card(img, d, box, hole_core=None):
    H, W = d.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    lab = cv2.cvtColor(img8, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    OX0, OX1, OY0, OY1 = box['OX0'], box['OX1'], box['OY0'], box['OY1']
    IX0, IY1 = box['IX0'], box['IY1']

    thumb_core = detect_thumb_core(img, d, box) if hole_core is None else hole_core
    thumb_near = cv2.dilate(thumb_core.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    # tinta «Agradecidos»: componentes rojas del margen inferior que no tocan el pulgar
    bottom_margin = (yy > IY1 + 4) & (d > 0)
    text = bottom_margin & (A > 137) & (d >= 16)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(text.astype(np.uint8), 8)
    bad = np.unique(lbl[thumb_near & text])
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] > 40; keep[bad] = False
    text = keep[lbl]
    text_protect = cv2.dilate(text.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 0
    text_protect &= (d >= 16)

    hole = cv2.dilate(thumb_core.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * HOLE_R + 1, 2 * HOLE_R + 1))) > 0
    hole &= ~text_protect

    band = d < BAND
    dists = np.stack([xx - OX0, OX1 - xx, yy - OY0, OY1 - yy])
    k = np.argmin(dists, 0); dmin = dists.min(0)
    rx = np.where(k == 0, OX0 + REF, np.where(k == 1, OX1 - REF, xx))
    ry = np.where(k == 2, OY0 + REF, np.where(k == 3, OY1 - REF, yy))
    Lb = cv2.medianBlur(L.astype(np.uint8), 9).astype(np.float32)
    ref = Lb[np.clip(ry.astype(int), 0, H - 1), np.clip(rx.astype(int), 0, W - 1)]
    flare = (d > 0) & (dmin < REF) & (L - ref > FLARE_T) & ~text_protect
    flare = cv2.dilate(flare.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0

    unknown = (hole | band | flare) & ~text_protect
    known = (~unknown & (d >= BAND)) | (text_protect & (d > 0))
    domain = unknown & (d > -3)
    filled = harmonic_fill(img.astype(np.float64), domain, known).astype(np.float32)

    # grano real del papel (paso alto de papel limpio del margen izquierdo) dentro del hueco del pulgar
    gy0 = int(box['IY0'] + 500); gx0 = int(OX0 + 40)
    patch = img[gy0:gy0 + 800, gx0:int(IX0 - 40)]
    grain = patch - cv2.GaussianBlur(patch, (0, 0), 6)
    hole_d = hole & (d > -3)
    if hole_d.any():
        ys, xs = np.nonzero(hole_d)
        def refl(i, n):
            i = i % (2 * n); return np.where(i < n, i, 2 * n - 1 - i)
        gy = refl(ys - ys.min(), grain.shape[0]); gx = refl(xs - xs.min(), grain.shape[1])
        wgt = cv2.GaussianBlur(hole_d.astype(np.float32), (0, 0), 6)[ys, xs]
        filled[ys, xs] += grain[gy, gx] * wgt[:, None]

    um = cv2.GaussianBlur(unknown.astype(np.float32), (0, 0), 2.0)
    um = np.maximum(um, unknown.astype(np.float32))
    um[text_protect] = 0
    color = np.clip(img * (1 - um[..., None]) + filled * um[..., None], 0, 1)
    info = dict(thumb=int(thumb_core.sum()), hole=int((hole & (d > 0)).sum()), flare=int(flare.sum()))
    return color, um, info
