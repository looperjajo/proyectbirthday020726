"""Homografía asset->fotograma para los 71 fotogramas de IMG_2434, a partir de los 8 bordes ajustados
en cada fotograma rectificado. Salida: Hm_all.npy (71,3,3) y diagnóstico de error/temblor."""
import sys, glob, numpy as np, cv2
sys.path.insert(0, '/home/user/proyectbirthday020726/AGRADECIDOS/scripts')
from fit_edges import fit_edges, corners_from
RECT, MODEL, OUT = sys.argv[1:4]
ow, oh, iw, ih, ml, mt = np.load(MODEL); PAD = 16
model = np.float64([[PAD, PAD], [PAD + ow, PAD], [PAD + ow, PAD + oh], [PAD, PAD + oh],
                    [PAD + ml, PAD + mt], [PAD + ml + iw, PAD + mt], [PAD + ml + iw, PAD + mt + ih], [PAD + ml, PAD + mt + ih]])
Hr = np.load(RECT + '/H.npy')
ex = np.zeros((2600, 1800), bool); ex[1850:, :560] = True
Hs, errs, cs = [], [], []
for k in range(len(Hr)):
    im = cv2.imread(f'{RECT}/r{k+1:03d}.png')
    c = corners_from(fit_edges(im, 121, 1696, 125, 2422, 350, 1449, 299, 1982, exclude=ex, verbose=False))
    src = cv2.perspectiveTransform(c.reshape(-1, 1, 2), Hr[k]).reshape(-1, 2)
    H, _ = cv2.findHomography(model, src, 0)
    rp = cv2.perspectiveTransform(model.reshape(-1, 1, 2), H).reshape(-1, 2)
    e = np.linalg.norm(rp - src, axis=1)
    Hs.append(H); errs.append(e.max()); cs.append(rp)
    print(k + 1, 'err max %.2f' % e.max(), flush=True)
np.save(OUT, np.array(Hs)); np.save(OUT.replace('.npy', '_pts.npy'), np.array(cs))
cs = np.array(cs)
acc = cs[2:] - 2 * cs[1:-1] + cs[:-2]                      # aceleración por esquina (px/frame²)
print('error máx global %.2f  mediana %.2f' % (max(errs), np.median(errs)))
print('aceleración esquinas: mediana %.2f  p95 %.2f  máx %.2f' % (np.median(np.linalg.norm(acc, axis=2)), np.percentile(np.linalg.norm(acc, axis=2), 95), np.linalg.norm(acc, axis=2).max()))
