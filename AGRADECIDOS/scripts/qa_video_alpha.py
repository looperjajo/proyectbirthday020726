"""Control de transparencia de un MOV con alfa, decodificando el propio archivo fotograma a fotograma.
Si se da render_log.json (cartón en movimiento), usa las esquinas de cada fotograma; si no, asume el
cartón fijo centrado del PNG.
Uso: python3 qa_video_alpha.py <video.mov> <render_log.json | marco.png> <modelo.npy>"""
import sys, json, subprocess, numpy as np, cv2
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from card_lib import paper_distance, quad_signed_distance
VID, REF, MODEL = sys.argv[1:4]
HAND = '--hand' in sys.argv
FW, FH = 2160, 3840
ow, oh, iw, ih, ml, mt = np.load(MODEL); PAD = 16
if REF.endswith('.json'):
    corners = [np.array(e['corners']) for e in json.load(open(REF))]
else:
    h, w = cv2.imread(REF, cv2.IMREAD_UNCHANGED).shape[:2]
    ox, oy = (FW - w) // 2, (FH - h) // 2
    m = np.array([[PAD, PAD], [PAD + ow, PAD], [PAD + ow, PAD + oh], [PAD, PAD + oh], [PAD + ml, PAD + mt],
                  [PAD + ml + iw, PAD + mt], [PAD + ml + iw, PAD + mt + ih], [PAD + ml, PAD + mt + ih]]) + [ox, oy]
    corners = None; fixed = m
dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', VID, '-vf',
                        'scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgba', '-f', 'rawvideo', '-'],
                       stdout=subprocess.PIPE)
fyy, fxx = np.mgrid[0:FH, 0:FW].astype(np.float32) + 0.5
worst = dict(ventana=0, exterior=0, papel_no_opaco=0, piel=0, morado=0)
n = 0
while True:
    raw = dec.stdout.read(FW * FH * 4)
    if len(raw) < FW * FH * 4: break
    f = np.frombuffer(raw, np.uint8).reshape(FH, FW, 4)
    c = corners[n] if corners is not None else fixed
    d = paper_distance(fxx, fyy, c)
    a = f[..., 3].astype(int)
    lab = cv2.cvtColor(np.ascontiguousarray(f[..., 2::-1]), cv2.COLOR_BGR2LAB).astype(int)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    vis = a > 0
    ink_zone = cv2.dilate((vis & (A > 137)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    win = d < -3                                         # fuera del papel (exterior o ventana), más allá del antialias
    if HAND:   # zona donde está la mano (borde izquierdo, junto a la esquina inferior izquierda)
        bl, wbl = c[3], c[7]
        hand_roi = np.zeros_like(win); hand_roi[int(max(0, wbl[1] - 900)):int(bl[1] + 750), :int(bl[0] + 650)] = True
        window = quad_signed_distance(fxx, fyy, c[4:]) > 3              # interior de la ventana
        worst['ventana_interior'] = max(worst.get('ventana_interior', 0), int((a[window] > 0).sum()))
        win = win & ~hand_roi
    worst['ventana'] = max(worst['ventana'], int((a[win] > 0).sum()))
    worst['papel_no_opaco'] = max(worst['papel_no_opaco'], int((a[d > 3] < 255).sum()))
    if not HAND: worst['piel'] = max(worst['piel'], int((vis & ~ink_zone & (L < 175) & (B > 140) & (A > 131) & ((B - 128) >= 0.95 * (A - 128))).sum()))
    worst['morado'] = max(worst['morado'], int((vis & (A > 133) & (B < 126)).sum()))
    n += 1
print(f'fotogramas comprobados: {n}')
if HAND: print('  píxeles NO transparentes en la ventana central:', worst.get('ventana_interior'))
print('peor fotograma —',
      f"píxeles NO transparentes fuera del papel (fondo+ventana): {worst['ventana']}",
      f"| píxeles de papel no opacos: {worst['papel_no_opaco']}",
      f"| píxeles tipo piel fuera de la tinta: {worst['piel']}",
      f"| píxeles morados: {worst['morado']}", sep='\n  ')
