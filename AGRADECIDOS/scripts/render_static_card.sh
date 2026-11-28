#!/usr/bin/env bash
# Versión FIJA del cartón: PNG a tamaño nativo, centrado en lienzo 2160x3840 transparente, 30 fps.
# Uso: render_static_card.sh <marco.png> <salida.mov> [segundos]
set -euo pipefail
IN="$1"; OUT="$2"; DUR="${3:-5}"
ffmpeg -v error -y -loop 1 -framerate 30 -t "$DUR" -i "$IN" \
  -vf "format=rgba,pad=2160:3840:(ow-iw)/2:(oh-ih)/2:color=black@0,scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuva444p10le" \
  -c:v prores_ks -profile:v 4444 -alpha_bits 16 -vendor apl0 \
  -color_primaries bt709 -color_trc bt709 -colorspace bt709 -r 30 "$OUT"
