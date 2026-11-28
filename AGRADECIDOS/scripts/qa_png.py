"""Control de calidad automático del PNG del marco (punto 10 del encargo)."""
import cv2, numpy as np, sys
a = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)
ow, oh, iw, ih, ml, mt = np.load(sys.argv[2]); PAD = 16
H, W = a.shape[:2]; al = a[..., 3]
lab = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2LAB).astype(int); L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
IX0, IY0 = PAD + ml, PAD + mt; IX1, IY1 = IX0 + iw, IY0 + ih
win = np.zeros_like(al, bool); win[int(IY0) + 3:int(IY1) - 2, int(IX0) + 3:int(IX1) - 2] = True
out = np.ones_like(al, bool); out[PAD - 2:int(np.ceil(PAD + oh)) + 2, PAD - 2:int(np.ceil(PAD + ow)) + 2] = False   # más allá del borde antialias
vis = al > 0
ink = vis & (A > 137) & ((B - 128) < 0.9 * (A - 128))          # tinta: más roja que amarilla
ink_zone = cv2.dilate((vis & (A > 137)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0   # trazos + su contorno difuso
res = {
  'formato': f'{W}x{H} RGBA, dtype {a.dtype}',
  'ventana central 100% transparente': bool((al[win] == 0).all()),
  'exterior 100% transparente': bool((al[out] == 0).all()),
  'papel opaco (alfa=255) %': round(100 * (al == 255).sum() / ((al > 0).sum()), 2),
  'píxeles tipo piel FUERA de la escritura (pulgar/mano)': int((vis & ~ink_zone & (L < 175) & (B > 140) & (A > 131) & ((B - 128) >= 0.95 * (A - 128))).sum()),
  'píxeles morados (manga)': int((vis & (A > 133) & (B < 126)).sum()),
  'píxeles oscuros de fondo (L<120) fuera de la tinta': int((vis & (al > 128) & (L < 120) & ~ink).sum()),
  'píxeles de tinta «Agradecidos»': int(ink.sum()),
}
for k, v in res.items(): print(f'  {k}: {v}')
