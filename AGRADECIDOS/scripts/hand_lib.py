"""Capa de la mano que sujeta el cartón (pulgar delante + nudillo), en coordenadas del vídeo.

hand_layer(frame_bgr, cf) -> (F, alpha, roi)
  frame_bgr : fotograma BGR float 0..1 (resolución completa)
  cf        : 8 esquinas del cartón en el fotograma (exterior TL,TR,BR,BL; ventana TL,TR,BR,BL)
  F         : color de la mano (descontaminado del fondo en los bordes), recortado a la ROI
  alpha     : mate suave de la mano (0..1) en la ROI
  roi       : (x0, y0, x1, y1)
Método: puntuación de piel en Lab (la piel es a la vez roja y amarilla; el jersey morado es azulado,
el papel/pared no son rojos), mate suave + filtro guiado, solo la región conectada al borde izquierdo,
y color de borde extendido desde el interior de la mano (sin halo del fondo).
"""
import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


CONTOUR_SIGMA = 10.0   # suavizado del contorno (px)
EDGE_SIGMA = 5.0       # anchura del fundido del borde (px)


def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(I, p, r, eps):
    """Filtro guiado (He et al.) con guía en gris."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps); b = mp - a * mI
    return box(a, r) * I + box(b, r)


def extend_colors(img, solid, domain_mask, scale=0.25):
    """Extiende los colores de `solid` hacia `domain_mask` por interpolación armónica (a baja resolución)."""
    h, w = solid.shape
    sm = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ks = cv2.resize(solid.astype(np.uint8), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ds = cv2.resize(domain_mask.astype(np.uint8), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ds &= ~ks
    if not ks.any():
        return img
    idx = -np.ones(ds.shape, np.int64); ys, xs = np.nonzero(ds); n = len(ys); idx[ys, xs] = np.arange(n)
    rows, cols, vals = [], [], []; rhs = np.zeros((n, 3)); diag = np.zeros(n)
    H, W = ds.shape
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy, xs + dx
        ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        nyc, nxc = np.clip(ny, 0, H - 1), np.clip(nx, 0, W - 1)
        nd = ok & ds[nyc, nxc]; nk = ok & ks[nyc, nxc]
        rows.append(np.nonzero(nd)[0]); cols.append(idx[nyc[nd], nxc[nd]]); vals.append(-np.ones(nd.sum()))
        diag += nd + nk; rhs[nk] += sm[nyc[nk], nxc[nk]]
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag + 1e-9)
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    solve = spla.factorized(M.tocsc())
    out = sm.copy()
    for c in range(3):
        out[ys, xs, c] = solve(rhs[:, c])
    # pegar el resultado de baja resolución en los píxeles del dominio
    up = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    res = img.copy(); m = domain_mask & ~solid
    res[m] = up[m]
    return res


def hand_layer(frame, cf):
    FH, FW = frame.shape[:2]
    bl = cf[3]; wbl = cf[7]
    x0 = 0; x1 = int(min(FW, bl[0] + 650))
    y0 = int(max(0, wbl[1] - 900)); y1 = int(min(FH, bl[1] + 750))
    I = np.ascontiguousarray(frame[y0:y1, x0:x1])
    lab = cv2.cvtColor((I * 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    # puntuación de piel: roja Y amarilla a la vez
    s = np.minimum((A - 131.0) / 14.0, (B - 136.0) / 12.0)
    s = np.where(L > 205, s - (L - 205) / 15.0, s)                 # el papel muy claro no es piel
    p = np.clip((s - 0.15) / 0.55, 0, 1).astype(np.float32)
    # región conectada al borde izquierdo del encuadre (la mano entra desde fuera de plano)
    seed = (p > 0.6).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(seed, 8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_LEFT] == 0 and st[i, cv2.CC_STAT_AREA] > 5000:
            keep[i] = True
    core = keep[lbl]
    if not core.any():
        return np.zeros_like(I), np.zeros(I.shape[:2], np.float32), (x0, y0, x1, y1)
    # huecos encerrados por la mano (uña, brillos) -> mano
    inv = (~core).astype(np.uint8)
    n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
    hh, ww = core.shape
    for i in range(1, n2):
        xl, yt, bw, bh = st2[i, :4]
        touches = xl == 0 or yt == 0 or xl + bw >= ww or yt + bh >= hh
        if not touches:
            core |= lbl2 == i
    core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    # contorno suave (sin escalones) + fundido amplio que imita el desenfoque real de la mano
    smooth = cv2.GaussianBlur(core.astype(np.float32), (0, 0), CONTOUR_SIGMA, borderType=cv2.BORDER_REPLICATE) > 0.5
    alpha = cv2.GaussianBlur(smooth.astype(np.float32), (0, 0), EDGE_SIGMA, borderType=cv2.BORDER_REPLICATE)
    alpha[alpha < 0.01] = 0
    # solo lo conectado a la mano (sin motitas sueltas)
    n3, lbl3, st3, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), 8)
    if n3 > 1:
        big = 1 + np.argmax(st3[1:, 4]); alpha[lbl3 != big] = 0
    alpha[:, :3] = np.maximum(alpha[:, :3], alpha[:, 3:4])        # continuidad hasta el borde del encuadre
    # color descontaminado: interior sólido intacto, bordes con el tono de piel extendido
    solid = alpha > 0.92
    F = extend_colors(I.astype(np.float32), solid, alpha > 0)
    w = np.clip((alpha - 0.6) / 0.32, 0, 1)[..., None]             # transición suave hacia el píxel original
    F = w * I + (1 - w) * F
    return F.astype(np.float32), alpha.astype(np.float32), (x0, y0, x1, y1)
