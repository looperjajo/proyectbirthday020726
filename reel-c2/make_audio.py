#!/usr/bin/env python3
"""
Diseño de sonido sintético para el reel THIS IS C2 (15 s).
No usa samples ni música con copyright: todo se genera con numpy.
Salida: wav estéreo 48 kHz.
"""
import sys, wave
import numpy as np
from scipy import signal

SR = 48000
DUR = 15.0
N = int(SR * DUR)
rng = np.random.default_rng(2026)

# --- tiempos (idénticos a render_video.py)
CUT = 0.2
T_LET = [0.8, 1.0, 1.2, 1.4, 2.0, 2.2]
T_DRAW0, T_IGN = 3.0, 5.4
BEAT = 0.4
T_OUT = 13.4

L = np.zeros(N, np.float32)
R = np.zeros(N, np.float32)
REV_L = np.zeros(N, np.float32)   # envío a reverb
REV_R = np.zeros(N, np.float32)

def tt(d): return np.arange(int(d * SR)) / SR

def place(sig, t0, gain=1.0, pan=0.0, rev=0.0, duck=True):
    i0 = int(round(t0 * SR))
    if i0 >= N or i0 + len(sig) <= 0: return
    a, b = max(0, -i0), min(len(sig), N - i0)
    s = sig[a:b].astype(np.float32) * gain
    gl, gr = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    L[i0 + a:i0 + b] += s * gl * 1.414
    R[i0 + a:i0 + b] += s * gr * 1.414
    if rev:
        REV_L[i0 + a:i0 + b] += s * rev
        REV_R[i0 + a:i0 + b] += s * rev

def bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], btype='band', fs=SR, output='sos')
    return signal.sosfilt(sos, x)
def hp(x, f, order=2): return signal.sosfilt(signal.butter(order, f, 'high', fs=SR, output='sos'), x)
def lp(x, f, order=2): return signal.sosfilt(signal.butter(order, f, 'low', fs=SR, output='sos'), x)
def noise(d): return rng.standard_normal(int(d * SR)).astype(np.float32)
def midi(n): return 440 * 2 ** ((n - 69) / 12)

def sine_sweep(d, f0, f1, curve='exp'):
    t = tt(d)
    if curve == 'exp':
        f = f0 * (f1 / f0) ** (t / d)
    else:
        f = f0 + (f1 - f0) * t / d
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph).astype(np.float32)

# ------------------------------------------------------------ instrumentos
def kick(vol=1.0):
    d = 0.42; t = tt(d)
    body = sine_sweep(d, 165, 46) * np.exp(-t * 9)
    click = hp(noise(0.012), 2500) * np.exp(-tt(0.012) * 600)
    out = body.copy(); out[:len(click)] += click * 0.35
    return np.tanh(out * 1.6) * vol

def snare_hit(vol=1.0, tone=190):
    d = 0.26; t = tt(d)
    n = hp(noise(d), 1500) * np.exp(-t * 22)
    tn = np.sin(2 * np.pi * tone * t) * np.exp(-t * 30) * 0.6
    return (n * 0.9 + tn) * vol

def clap(vol=1.0):
    d = 0.32; t = tt(d); out = np.zeros_like(t)
    for off, g in ((0, 1.0), (0.011, 0.8), (0.022, 0.7), (0.034, 1.0)):
        k = int(off * SR)
        seg = bp(noise(0.2), 900, 3800) * np.exp(-tt(0.2) * (55 if off < 0.034 else 18))
        out[k:k + len(seg)] += seg[:len(out) - k] * g
    return out * vol * 0.9

def hat(vol=1.0, open_=False):
    d = 0.22 if open_ else 0.06; t = tt(d)
    return hp(noise(d), 7500) * np.exp(-t * (14 if open_ else 70)) * vol

def tick_click(f=1500, vol=1.0):
    """chasquido de corte tipo obturador."""
    d = 0.04; t = tt(d)
    n = bp(noise(d), 2200, 7500) * np.exp(-t * 170)
    b = np.sin(2 * np.pi * f * t) * np.exp(-t * 110) * 0.7
    low = np.sin(2 * np.pi * 150 * t) * np.exp(-t * 90) * 0.5
    return (n * 0.8 + b + low) * vol

def swish(d=0.12, f0=900, f1=7000, vol=1.0):
    t = tt(d)
    n = noise(d)
    # barrido de filtro: mezcla de bandas
    out = np.zeros_like(n)
    nb = 8
    for i in range(nb):
        fc = f0 * (f1 / f0) ** (i / (nb - 1))
        band = bp(n, fc * 0.8, fc * 1.25)
        center = (i + 0.5) / nb
        env = np.exp(-(((t / d) - center) / 0.18) ** 2)
        out += band * env
    env = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 1.5
    return out * env * vol * 0.7

def pluck(f, d=0.28, vol=1.0, bright=3500):
    t = tt(d)
    s = np.zeros_like(t)
    for det in (-0.006, 0.0, 0.006):
        ph = 2 * np.pi * f * (1 + det) * t
        s += signal.sawtooth(ph) * 0.33
    env = np.exp(-t * 11)
    s = lp(s * env, bright, 2)
    s[:int(0.002 * SR)] *= np.linspace(0, 1, int(0.002 * SR))
    return s * vol

def bell(f, d=1.8, vol=1.0):
    t = tt(d)
    mod = np.sin(2 * np.pi * f * 3.5 * t) * 2.2 * np.exp(-t * 4)
    s = np.sin(2 * np.pi * f * t + mod) * np.exp(-t * 2.4)
    s += 0.35 * np.sin(2 * np.pi * f * 2.0 * t) * np.exp(-t * 3.5)
    return s * vol

def bassnote(f, d=0.34, vol=1.0):
    t = tt(d)
    s = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) + 0.18 * signal.sawtooth(2 * np.pi * f * t)
    env = np.minimum(1, t / 0.006) * np.exp(-t * 4.5)
    return np.tanh(s * env * 1.8) * vol * 0.7

def pad(freqs, d, vol=1.0, swell=0.5):
    t = tt(d); s = np.zeros_like(t)
    for f in freqs:
        for det in (-0.004, 0.003, 0.0):
            s += signal.sawtooth(2 * np.pi * f * (1 + det) * t + rng.uniform(0, 6)) * 0.12
    env = np.clip(t / swell, 0, 1) * np.clip((d - t) / 0.25, 0, 1)
    return lp(s, 1600, 2) * env * vol

def thud(vol=1.0, f=95):
    d = 0.2; t = tt(d)
    return np.sin(2 * np.pi * (f + 60 * np.exp(-t * 40)) * t) * np.exp(-t * 18) * vol

def zap(d=0.14, f0=5500, f1=140, vol=1.0):
    return sine_sweep(d, f0, f1) * np.exp(-tt(d) * 20) * vol

def crackle(vol=1.0):
    d = 0.03; t = tt(d)
    return hp(noise(d), 1800) * np.exp(-t * 230) * vol

def riser(d, vol=1.0):
    t = tt(d); n = noise(d)
    out = np.zeros_like(n); nb = 14
    for i in range(nb):
        fc = 260 * (9000 / 260) ** (i / (nb - 1))
        band = bp(n, fc * 0.85, fc * 1.18)
        center = (i + 0.3) / nb
        env = np.clip(1 - np.abs((t / d) - center) / 0.45, 0, 1)
        out += band * env
    amp = (t / d) ** 2.2
    tone = sine_sweep(d, 180, 2400) * 0.35 + sine_sweep(d, 360, 4800) * 0.18
    return (out * 1.4 + tone) * amp * vol

def reverse_cymbal(d, vol=1.0):
    t = tt(d)
    n = hp(noise(d), 4500) * (t / d) ** 3
    return n * vol

def crash(d=2.2, vol=1.0):
    t = tt(d)
    return hp(noise(d), 4800) * np.exp(-t * 2.2) * vol

def make_ir(d=2.0, decay=3.2):
    t = tt(d)
    ir = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t * decay)
    ir = lp(ir, 7000, 1)
    ir[:int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))
    return ir / np.sqrt(np.sum(ir ** 2)) * 0.35

# ============================================================ LA PIEZA
# --- 1) ticks de corte (75 cortes): "paso en paso"
for c in range(75):
    t0 = c * CUT
    u = min(1.0, t0 / T_IGN)
    f = 900 + 1700 * u
    vol = 0.30 + 0.35 * u
    post = t0 >= T_IGN - 1e-6
    if post: vol *= 0.62
    pan = -0.35 if c % 2 == 0 else 0.35
    place(tick_click(f, 1.0), t0, vol, pan, rev=0.015)
    sw_vol = (0.13 + 0.10 * u) * (0.45 if post else 1.0)
    place(swish(0.13, 700 + 900 * u, 6500, 1.0), t0 - 0.045 if t0 > 0.05 else t0, sw_vol, -pan * 0.6, rev=0.0)

# --- 2) letras T H I S / I S  (escala pentatónica ascendente)
notes = [76, 79, 81, 83, 86, 88]    # E5 G5 A5 B5 D6 E6
for i, t0 in enumerate(T_LET):
    place(thud(1.0, 85 + 6 * i), t0, 0.80, 0.0)
    place(hp(noise(0.03), 2500) * np.exp(-tt(0.03) * 220), t0, 0.6, 0.0)
    place(swish(0.10, 1500, 9000), t0 - 0.09, 0.28, 0.0)
    place(pluck(midi(notes[i]), 0.5, 1.0, 5200), t0, 0.30, -0.3 + 0.12 * i, rev=0.55)
    place(bell(midi(notes[i] + 12), 0.9, 1.0), t0, 0.08, 0.2, rev=0.6)

# --- 3) encendido del neón: zumbido, chisporroteo, riser, redoble
def hum(d, vol):
    t = tt(d)
    h = signal.sawtooth(2 * np.pi * 100 * t) * 0.5 + np.sin(2 * np.pi * 200 * t) * 0.25 + np.sin(2 * np.pi * 300 * t) * 0.12
    h = lp(h, 900, 2)
    return h * vol
dh = T_OUT + 1.6 - 2.6
place(hum(DUR - 2.6, 1.0) * np.concatenate([np.linspace(0, 1, int(1.5 * SR)), np.ones(int((DUR - 2.6) * SR) - int(1.5 * SR))])[:int((DUR - 2.6) * SR)], 2.6, 0.045, 0.0, rev=0.1)
place(riser(T_IGN - T_DRAW0 - 0.1, 1.0), T_DRAW0, 0.75, 0.0, rev=0.2)
# chisporroteo cada vez más denso
t = T_DRAW0
while t < T_IGN - 0.05:
    u = (t - T_DRAW0) / (T_IGN - T_DRAW0)
    place(crackle(1.0), t, 0.20 + 0.35 * u, rng.uniform(-0.8, 0.8), rev=0.12)
    if rng.random() < 0.35 + 0.4 * u:
        place(zap(0.08, rng.uniform(3000, 7000), rng.uniform(300, 900)), t + 0.012, 0.10 + 0.12 * u, rng.uniform(-0.6, 0.6), rev=0.2)
    t += rng.exponential(0.20 - 0.17 * u) + 0.015
# latido que se acelera hasta el drop
for i, tk in enumerate(np.arange(T_DRAW0, T_IGN - 0.01, BEAT)):
    u = (tk - T_DRAW0) / (T_IGN - T_DRAW0)
    place(kick(1.0), tk, 0.25 + 0.50 * u, 0.0)
# redoble de caja (16avos -> 32avos)
tk = 4.6
while tk < T_IGN - 0.04:
    u = (tk - 4.6) / (T_IGN - 4.6)
    place(snare_hit(1.0, 190 + 160 * u), tk, 0.18 + 0.38 * u, 0.0, rev=0.1)
    tk += 0.1 if tk < 5.0 else 0.05
# hueco de silencio justo antes del golpe
for arr in (L, R, REV_L, REV_R):
    a, b = int((T_IGN - 0.07) * SR), int(T_IGN * SR)
    arr[a:b] *= np.linspace(1, 0.0, b - a)

# --- 4) EL GOLPE (ignición)
place(sine_sweep(1.4, 78, 29) * np.exp(-tt(1.4) * 2.3), T_IGN, 1.0, 0.0)
place(np.tanh(sine_sweep(0.5, 120, 40) * np.exp(-tt(0.5) * 6) * 2.4), T_IGN, 0.9, 0.0)
place(lp(noise(0.9), 9000) * np.exp(-tt(0.9) * 5), T_IGN, 0.5, 0.0, rev=0.4)
place(crash(2.4, 1.0), T_IGN, 0.22, 0.0, rev=0.45)
place(zap(0.22, 7000, 90), T_IGN, 0.45, 0.0, rev=0.3)
place(bell(midi(57), 3.0, 1.0), T_IGN, 0.18, 0.0, rev=0.8)    # A3
place(bell(midi(69), 3.0, 1.0), T_IGN, 0.12, 0.0, rev=0.8)    # A4
place(bell(midi(76), 3.0, 1.0), T_IGN, 0.08, 0.0, rev=0.8)    # E5
# vacilación del tubo al encender (2 "bzzt")
for off, g in ((0.13, 0.5), (0.20, 0.4)):
    d = 0.05; tb = tt(d)
    bz = hp(signal.sawtooth(2 * np.pi * 150 * tb) + noise(d) * 0.4, 400) * np.exp(-tb * 25)
    place(bz, T_IGN + off, g * 0.4, 0.0, rev=0.1)

# --- 5) sección del beat: 5.4 -> 13.4 (20 pulsos, 5 compases de Am-F-C-G-Am)
chords = [(45, [57, 60, 64]), (41, [53, 57, 60]), (48, [55, 60, 64]), (43, [55, 59, 62]), (45, [57, 60, 64])]
BAR = BEAT * 4
duck_env = np.ones(N, np.float32)
n_beats = int(round((T_OUT - T_IGN) / BEAT))
for b in range(n_beats):
    tb = T_IGN + b * BEAT
    place(kick(1.0), tb, 0.95, 0.0)
    # sidechain: baja pad/arp en cada kick
    i0 = int(tb * SR); ln = int(0.22 * SR)
    duck_env[i0:i0 + ln] = np.minimum(duck_env[i0:i0 + ln], 0.35 + 0.65 * np.linspace(0, 1, ln) ** 1.5)
    if b % 2 == 1:
        place(clap(1.0), tb, 0.55, 0.0, rev=0.30)
        place(snare_hit(1.0, 200), tb, 0.22, 0.0, rev=0.15)
    place(hat(1.0), tb, 0.11, -0.25)
    place(hat(1.0, open_=(b % 4 == 3)), tb + 0.2, 0.19 if b % 4 != 3 else 0.17, 0.25)
    # un 16avo extra en el último pulso de cada compás
    if b % 4 == 3:
        place(hat(1.0), tb + 0.3, 0.09, 0.3)
# bajo
bass_pat = [0, 3, 5]                  # posiciones de 8avo dentro del compás (0..7)
for bar in range(5):
    root, tones = chords[bar]
    tb = T_IGN + bar * BAR
    for slot in range(8):
        if slot in (0, 3, 5, 6) or (slot == 7 and bar % 2 == 1):
            note = root + (12 if slot in (5,) else 0)
            place(bassnote(midi(note), 0.30 if slot else 0.42, 1.0), tb + slot * 0.2, 0.55, 0.0)
# arpegio (se reparte en estéreo + eco)
arp_L = np.zeros(N, np.float32); arp_R = np.zeros(N, np.float32)
for bar in range(5):
    root, tones = chords[bar]
    tb = T_IGN + bar * BAR
    seq = [tones[0] + 12, tones[1] + 12, tones[2] + 12, tones[1] + 12, tones[2] + 12, tones[1] + 24 - 12 + 12, tones[2] + 12, tones[1] + 12]
    for i in range(8):
        f = midi(seq[i] + (12 if i == 5 else 0))
        pl = pluck(f, 0.30, 1.0, 4200)
        t0 = tb + i * 0.2
        pan = -0.6 if i % 2 == 0 else 0.6
        i0 = int(t0 * SR)
        g = 0.20 * (1.15 if i % 4 == 0 else 1.0)
        gl, gr = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
        n = min(len(pl), N - i0)
        arp_L[i0:i0 + n] += pl[:n] * g * gl * 1.4
        arp_R[i0:i0 + n] += pl[:n] * g * gr * 1.4
# eco tipo ping-pong sobre el arpegio
def delay(x, t_d, fb, n=4):
    out = np.zeros_like(x); k = int(t_d * SR)
    for i in range(1, n + 1):
        out[k * i:] += x[:N - k * i] * (fb ** i)
    return out
arpL2 = arp_L + delay(arp_R, 0.3, 0.45)
arpR2 = arp_R + delay(arp_L, 0.3, 0.45)
L += arpL2 * duck_env; R += arpR2 * duck_env
REV_L += arp_L * 0.35; REV_R += arp_R * 0.35
# colchón armónico
for bar in range(5):
    root, tones = chords[bar]
    tb = T_IGN + bar * BAR
    p = pad([midi(x) for x in tones], BAR + 0.2, 1.0, 0.6)
    i0 = int(tb * SR); n = min(len(p), N - i0)
    L[i0:i0 + n] += p[:n] * 0.07 * duck_env[i0:i0 + n]; R[i0:i0 + n] += p[:n] * 0.07 * duck_env[i0:i0 + n]

# --- 6) cierre: riser inverso, golpe final con campana, cola
place(reverse_cymbal(0.9, 1.0), T_OUT - 0.9, 0.38, 0.0)
place(riser(0.7, 1.0), T_OUT - 0.7, 0.20, 0.0)
place(sine_sweep(1.6, 70, 33) * np.exp(-tt(1.6) * 2.4), T_OUT, 0.85, 0.0)
place(kick(1.0), T_OUT, 0.9, 0.0)
place(crash(1.8, 1.0), T_OUT, 0.22, 0.0, rev=0.5)
place(bell(midi(69), 3.0), T_OUT, 0.22, -0.2, rev=0.9)
place(bell(midi(72), 3.0), T_OUT + 0.06, 0.16, 0.2, rev=0.9)
place(bell(midi(76), 3.0), T_OUT + 0.12, 0.16, 0.0, rev=0.9)
place(bell(midi(81), 3.0), T_OUT + 0.18, 0.12, 0.3, rev=0.9)
pp = pad([midi(57), midi(64), midi(69)], 2.0, 1.0, 0.3)
place(pp, T_OUT, 0.10, 0.0)

# --- reverb
irL, irR = make_ir(2.2, 2.8), make_ir(2.2, 2.8)
wl = signal.fftconvolve(REV_L, irL)[:N]; wr = signal.fftconvolve(REV_R, irR)[:N]
L += wl * 0.75; R += wr * 0.75

# --- master: filtro de graves, saturación suave, fundido
out = np.stack([L, R], 1)
for ch in range(2):
    out[:, ch] = hp(out[:, ch], 28, 2)
out = np.tanh(out * 0.9)
out *= 1.0 / max(1e-6, np.abs(out).max()) * 0.92
fade = np.ones(N); fi = int(0.01 * SR); fo = int(0.45 * SR)
fade[:fi] = np.linspace(0, 1, fi); fade[-fo:] = np.linspace(1, 0, fo) ** 1.3
out *= fade[:, None]
pcm = (np.clip(out, -1, 1) * 32767).astype(np.int16)
path = sys.argv[1] if len(sys.argv) > 1 else 'c2_audio.wav'
with wave.open(path, 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
print('ok', path, 'peak', np.abs(out).max(), 'rms', np.sqrt((out ** 2).mean()))
