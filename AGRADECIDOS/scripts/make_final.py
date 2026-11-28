"""Genera marco_agradecidos_FINAL.mov (ProRes 4444 + alfa real) a partir de un MOV con alfa ya validado.
- Alfa cuantizado a 10 bits; donde el alfa es 0, el color se pone a 0 exacto (sin restos bajo la
  transparencia, válido tanto si la app interpreta alfa directo como premultiplicado).
- No se toca nada con alfa > 0: cartón, escritura y mano quedan idénticos.
Uso: python3 make_final.py <entrada.mov> <salida.mov>"""
import sys, subprocess, numpy as np
IN, OUT = sys.argv[1:3]
W, H = 2160, 3840
dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', IN, '-vf',
                        'scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgba64le',
                        '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba64le', '-s', f'{W}x{H}',
                        '-framerate', '30', '-i', '-',
                        '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuva444p10le',
                        '-c:v', 'prores_ks', '-profile:v', '4444', '-alpha_bits', '16', '-vendor', 'apl0',
                        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
                        '-r', '30', '-metadata', 'title=Marco Agradecidos (alfa real)', OUT], stdin=subprocess.PIPE)
n = 0
while True:
    raw = dec.stdout.read(W * H * 8)
    if len(raw) < W * H * 8: break
    f = np.frombuffer(raw, '<u2').reshape(H, W, 4).astype(np.float32) / 65535
    aq = np.round(f[..., 3] * 1023)
    aq[aq <= 2] = 0                                   # ≤0,2 % de opacidad: residuo del códec -> transparente
    f[..., 3] = aq / 1023
    f[..., :3][aq == 0] = 0
    enc.stdin.write(np.round(f * 65535).astype('<u2').tobytes())
    n += 1
dec.wait(); enc.stdin.close(); enc.wait()
print('fotogramas:', n)
