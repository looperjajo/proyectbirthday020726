"""Validación del MOV final: canal alfa, fondo exterior y ventana transparentes, cartón visible, sin damero."""
import sys, json, subprocess, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from card_lib import paper_distance, quad_signed_distance
VID, LOG = sys.argv[1:3]; HAND = '--hand' in sys.argv
W, H = 2160, 3840
pf = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                     'stream=codec_name,profile,codec_tag_string,pix_fmt,width,height,r_frame_rate,nb_frames',
                     '-of', 'json', VID], capture_output=True, text=True)
st = json.loads(pf.stdout)['streams'][0]
print(f"códec: {st['codec_name']} {st['profile']} ({st['codec_tag_string']}) | {st['width']}x{st['height']} | {st['r_frame_rate']} fps | {st['nb_frames']} fotogramas | pix_fmt {st['pix_fmt']}")
print('✔ tiene canal alfa' if st['pix_fmt'].startswith('yuva') else '✘ SIN canal alfa')
corners = [np.array(e['corners']) for e in json.load(open(LOG))]
dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', VID, '-vf', 'scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgba',
                        '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
ext_bad = win_bad = paper_min = resid = checker = 0; n = 0; paper_min = 10**9
while True:
    raw = dec.stdout.read(W * H * 4)
    if len(raw) < W * H * 4: break
    f = np.frombuffer(raw, np.uint8).reshape(H, W, 4); a = f[..., 3]; rgb = f[..., :3].astype(int)
    c = corners[n] if len(corners) > 1 else corners[0]
    d = paper_distance(xx, yy, c)
    window = quad_signed_distance(xx, yy, c[4:]) > 3
    outside = (d < -3) & ~window
    if HAND:
        bl, wbl = c[3], c[7]
        roi = np.zeros_like(outside); roi[int(max(0, wbl[1] - 900)):int(bl[1] + 750), :int(bl[0] + 650)] = True
        outside &= ~roi
    ext_bad = max(ext_bad, int((a[outside] > 0).sum()))
    win_bad = max(win_bad, int((a[window] > 0).sum()))
    paper_min = min(paper_min, float((a[d > 3] == 255).mean() * 100))
    resid = max(resid, int(rgb[a == 0].max()) if (a == 0).any() else 0)
    grey = (a > 0) & (np.abs(rgb[..., 0] - rgb[..., 1]) < 4) & (np.abs(rgb[..., 1] - rgb[..., 2]) < 4) & \
           ((np.abs(rgb[..., 0] - 150) < 6) | (np.abs(rgb[..., 0] - 215) < 6)) & (d < -3)
    checker = max(checker, int(grey.sum()))
    n += 1
print(f'fotogramas comprobados: {n}')
print(('✔' if ext_bad == 0 else '✘'), f'fondo exterior transparente (píxeles visibles, peor fotograma): {ext_bad}')
print(('✔' if win_bad == 0 else '✘'), f'centro del marco transparente (píxeles visibles, peor fotograma): {win_bad}')
print(('✔' if paper_min > 99.9 else '✘'), f'cartón visible y opaco: {paper_min:.2f} % del papel con alfa 255 (peor fotograma)')
print(('✔' if checker == 0 else '✘'), f'sin cuadritos de damero fuera del cartón: {checker} píxeles')
print(f'  color residual bajo alfa 0 (máx, 0-255): {resid}')
