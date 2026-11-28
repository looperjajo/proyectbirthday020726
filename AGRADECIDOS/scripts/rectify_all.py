"""Rectifica los 71 fotogramas de IMG_2434 al espacio canónico del cartón (vista frontal)
usando las 4 esquinas de la ventana + refinamiento ECC (homografía) contra el fotograma 1."""
import numpy as np, cv2, sys, os
REF, CORN, OUTD = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUTD, exist_ok=True)
C = np.load(CORN)
L, T, IW, IH = 350, 300, 1100, 1683; CW, CH = 1800, 2600
dst = np.float32([[L, T], [L + IW, T], [L + IW, T + IH], [L, T + IH]])
# máscara ECC: papel (aprox) sin ventana y sin la zona inferior izquierda (pulgar)
M = np.zeros((CH, CW), np.uint8)
M[150:2400, 160:1680] = 255
M[T - 15:T + IH + 15, L - 15:L + IW + 15] = 0
M[1700:2600, 0:450] = 0
small = 0.25
Ms = cv2.resize(M, None, fx=small, fy=small, interpolation=cv2.INTER_NEAREST)
def gray(w): return cv2.GaussianBlur(cv2.cvtColor(w, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
Hs = []
tmpl = None
for k in range(len(C)):
    H = cv2.getPerspectiveTransform(dst, C[k, 4:8].astype(np.float32))
    im = cv2.imread(f'{REF}/f{k+1:03d}.png')
    w = cv2.warpPerspective(im, H, (CW, CH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    if True:  # ECC desactivado: degradaba la alineación; las 4 esquinas interiores son precisas
        Hk = H; cc = 1
    elif tmpl is None:
        tmpl = gray(cv2.resize(w, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)); Hk = H; cc = 1
    else:
        g = gray(cv2.resize(w, None, fx=small, fy=small, interpolation=cv2.INTER_AREA))
        warp = np.eye(3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(tmpl, g, warp, cv2.MOTION_HOMOGRAPHY,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), Ms, 3)
        except cv2.error as e:
            cc = -1
        S = np.diag([small, small, 1]).astype(np.float64)
        Wf = np.linalg.inv(S) @ warp.astype(np.float64) @ S   # canonical(template) -> canonical(current)
        Hk = H @ Wf
        w = cv2.warpPerspective(im, Hk, (CW, CH), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        shift = np.abs(Wf @ np.array([900, 1300, 1.]))
    Hs.append(Hk)
    cv2.imwrite(f'{OUTD}/r{k+1:03d}.png', w)
    print(k + 1, round(float(cc), 4), flush=True)
np.save(f'{OUTD}/H.npy', np.array(Hs))
