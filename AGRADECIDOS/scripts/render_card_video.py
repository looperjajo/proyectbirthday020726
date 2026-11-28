"""
Cartón «Agradecidos» aislado de IMG_2434, con su movimiento original, como:
  - ProRes 4444 con alfa real (yuva444p10le, alfa 16 bits), 2160x3840, 30 fps
  - secuencia PNG RGBA (8 bits) para retoque manual

Para cada fotograma:
  * silueta exterior y ventana a partir de SUS 8 bordes medidos (sigue la flexión real del papel);
    alfa calculado directamente en coordenadas del vídeo (sin remuestrear), borde antialias ~4 px;
  * colores = píxeles originales del fotograma; solo se sustituyen la franja del borde contaminada
    por el fondo, los destellos de focos y la zona del pulgar (rellenadas con el tono del papel).
Fondo y ventana: alfa 0 (RGB=0 bajo alfa 0, alfa no premultiplicado).

Uso: python3 render_card_video.py <IMG_2434.MOV> <rect_dir> <out_dir> [--frames N]
"""
import sys, os, subprocess, json
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_edges import fit_edges, corners_from
from card_lib import clean_card, paper_distance, detect_thumb_core
from hand_lib import hand_layer

VID, RECT, OUTD = sys.argv[1:4]
WITH_HAND = '--hand' in sys.argv
OUTNAME = 'marco_agradecidos_CON_MANO' if WITH_HAND else 'marco_agradecidos'
NMAX = int(sys.argv[sys.argv.index('--frames') + 1]) if '--frames' in sys.argv else None
FW, FH = 2160, 3840
RW, RH = 1800, 2600
RAMP = 4.0
Hr = np.load(f'{RECT}/H.npy')
N = len(Hr) if NMAX is None else NMAX
os.makedirs(f'{OUTD}/png', exist_ok=True)

# ------------------------------------------------ pasada 1: bordes por fotograma + pulgar (unión)
ex = np.zeros((RH, RW), bool); ex[1850:, :560] = True
ryy, rxx = np.mgrid[0:RH, 0:RW].astype(np.float32) + 0.5
corners_r, thumb_union = [], np.zeros((RH, RW), bool)
for k in range(N):
    im = cv2.imread(f'{RECT}/r{k+1:03d}.png')
    c = corners_from(fit_edges(im, 121, 1696, 125, 2422, 350, 1449, 299, 1982, exclude=ex, verbose=False))
    corners_r.append(c)
    d = paper_distance(rxx, ryy, c)
    box = dict(OX0=c[[0, 3], 0].mean(), OX1=c[[1, 2], 0].mean(), OY0=c[[0, 1], 1].mean(), OY1=c[[2, 3], 1].mean(),
               IX0=c[[4, 7], 0].mean(), IX1=c[[5, 6], 0].mean(), IY0=c[[4, 5], 1].mean(), IY1=c[[6, 7], 1].mean())
    thumb_union |= detect_thumb_core(im.astype(np.float32) / 255, d, box)
corners_r = np.array(corners_r)
print('pasada 1 lista. píxeles pulgar (unión):', int(thumb_union.sum()), flush=True)
np.save(f'{OUTD}/corners_rect.npy', corners_r)

# ------------------------------------------------ pasada 2: render
dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', VID, '-vf',
                        'scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le',
                        '-vsync', '0', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba64le', '-s', f'{FW}x{FH}',
                        '-framerate', '30', '-i', '-',
                        '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuva444p10le',
                        '-c:v', 'prores_ks', '-profile:v', '4444', '-alpha_bits', '16', '-vendor', 'apl0',
                        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
                        '-r', '30', f'{OUTD}/{OUTNAME}_ProRes4444_alpha.mov'], stdin=subprocess.PIPE)
fyy, fxx = np.mgrid[0:FH, 0:FW].astype(np.float32) + 0.5
log = []
for k in range(N):
    raw = dec.stdout.read(FW * FH * 6)
    if len(raw) < FW * FH * 6: break
    rgb = np.frombuffer(raw, np.uint16).reshape(FH, FW, 3).astype(np.float32) / 65535.0
    frame = rgb[..., ::-1].copy()                                    # BGR
    c = corners_r[k]
    rect = np.clip(cv2.warpPerspective(frame, Hr[k], (RW, RH), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                       borderMode=cv2.BORDER_REPLICATE), 0, 1)
    d = paper_distance(rxx, ryy, c)
    box = dict(OX0=c[[0, 3], 0].mean(), OX1=c[[1, 2], 0].mean(), OY0=c[[0, 1], 1].mean(), OY1=c[[2, 3], 1].mean(),
               IX0=c[[4, 7], 0].mean(), IX1=c[[5, 6], 0].mean(), IY0=c[[4, 5], 1].mean(), IY1=c[[6, 7], 1].mean())
    color_r, um_r, info = clean_card(rect, d, box, hole_core=thumb_union & (d > -40))
    # al espacio del vídeo
    um_f = cv2.warpPerspective(um_r, Hr[k], (FW, FH), flags=cv2.INTER_LINEAR)
    clean_f = cv2.warpPerspective(color_r, Hr[k], (FW, FH), flags=cv2.INTER_LANCZOS4)
    cf = cv2.perspectiveTransform(c.reshape(-1, 1, 2).astype(np.float64), Hr[k]).reshape(-1, 2)
    dF = paper_distance(fxx, fyy, cf)
    alpha = np.clip(dF / RAMP + 0.5, 0, 1).astype(np.float32)
    col = np.clip(frame * (1 - um_f[..., None]) + clean_f * um_f[..., None], 0, 1)
    if WITH_HAND:
        # la mano que lo sujeta, encima del cartón (como en la realidad)
        Fh, ah, (hx0, hy0, hx1, hy1) = hand_layer(frame, cf)
        ca = alpha[hy0:hy1, hx0:hx1, None]; cc = col[hy0:hy1, hx0:hx1]; ha = ah[..., None]
        A = ha + ca * (1 - ha)
        col[hy0:hy1, hx0:hx1] = (ha * Fh + ca * (1 - ha) * cc) / np.maximum(A, 1e-6)
        alpha[hy0:hy1, hx0:hx1] = A[..., 0]
        info['hand_px'] = int((ah > 0.5).sum())
    col[alpha <= 0] = 0
    rgba = np.dstack([col[..., ::-1], alpha])                        # RGBA
    enc.stdin.write(np.round(rgba * 65535).astype('<u2').tobytes())
    bgra8 = np.round(np.dstack([col, alpha]) * 255).astype(np.uint8)
    cv2.imwrite(f'{OUTD}/png/{OUTNAME}_{k+1:04d}.png', bgra8)
    if k + 1 == 9:   # fotograma de referencia para la versión fija (16 bits)
        cv2.imwrite(f'{OUTD}/fotograma09_16bit.png', np.round(np.dstack([col, alpha]) * 65535).astype(np.uint16))
    info.update(frame=k + 1, corners=np.round(cf, 1).tolist())
    log.append(info)
    print(k + 1, info['thumb'], info['hole'], info['flare'], flush=True)
dec.stdout.close(); dec.wait()
enc.stdin.close(); enc.wait()
json.dump(log, open(f'{OUTD}/render_log.json', 'w'), indent=1)
print('terminado', len(log), 'fotogramas')
