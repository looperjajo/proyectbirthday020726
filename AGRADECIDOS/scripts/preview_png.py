"""Vistas de control del PNG RGBA: damero, negro, blanco y detalles ampliados."""
import cv2, numpy as np, sys
P, OUT = sys.argv[1], sys.argv[2]
a = cv2.imread(P, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
H, W = a.shape[:2]
def over(bg):
    return (a[..., :3] * a[..., 3:] + bg * (1 - a[..., 3:]))
yy, xx = np.mgrid[0:H, 0:W]
chk = np.where(((yy // 40 + xx // 40) % 2)[..., None] == 0, 0.80, 0.55) * np.ones(3)
views = [over(chk), over(np.zeros(3)), over(np.array([0.2, 0.6, 0.2]))]
big = np.hstack([cv2.resize(v, (W // 3, H // 3), interpolation=cv2.INTER_AREA) for v in views])
cv2.imwrite(OUT + '_views.jpg', (big * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
c = over(chk)
crops = [c[0:260, 0:260], c[0:260, W - 260:W], c[H - 600:H, 0:420], c[H - 260:H, W - 260:W]]
crops = [cv2.resize(x, (300, int(300 * x.shape[0] / x.shape[1]))) for x in crops]
hh = max(x.shape[0] for x in crops)
crops = [np.vstack([x, np.zeros((hh - x.shape[0], 300, 3))]) for x in crops]
cv2.imwrite(OUT + '_corners.jpg', (np.hstack(crops) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
