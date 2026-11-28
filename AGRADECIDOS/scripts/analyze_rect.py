"""Analiza los fotogramas rectificados: alineación, nitidez del texto y oclusión (pulgar)."""
import numpy as np, cv2, glob, sys
D = sys.argv[1]
fs = sorted(glob.glob(D + '/r*.png'))
ref = cv2.imread(fs[0])
TXT = (slice(1980, 2420), slice(300, 1500))       # caja de «Agradecidos» (canónico)
rows = []
occ_count = None
for k, f in enumerate(fs):
    im = cv2.imread(f)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sharp = cv2.Laplacian(cv2.GaussianBlur(g[TXT], (0, 0), 1), cv2.CV_32F).var()
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.int16)
    # piel: amarillenta (b alto) y no tan clara como el papel
    skin = ((lab[..., 2] > 142) & (lab[..., 1] > 133)) | (lab[..., 0] < 120)
    region = np.zeros(skin.shape, bool); region[1500:2600, 0:700] = True
    s = skin & region
    occ_count = s.astype(np.int32) if occ_count is None else occ_count + s
    rows.append((k + 1, sharp, s.sum()))
    print(k + 1, round(sharp, 1), int(s.sum()), flush=True)
np.save(D + '/occ_count.npy', occ_count)
