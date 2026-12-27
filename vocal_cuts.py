#!/usr/bin/env python3
"""Detecta frases vocales con Whisper y propone puntos de corte seguros.

Uso:
  .venv-app/bin/python vocal_cuts.py cancion.mp3 [--model small] [--lang es]

Imprime cada frase cantada con su inicio/fin y los huecos (respiros)
entre frases: esos huecos son los lugares donde un corte NO corta palabras.
La detección vive en piu_cutter.detect_vocal_phrases (la misma que usa
--vocal); esto es solo la vista de diagnóstico.
"""
import argparse
import sys

from piu_cutter import detect_vocal_phrases


def fmt(t):
    return f"{int(t)//60}:{int(t)%60:02d}.{int(t*10)%10}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("song")
    ap.add_argument("--model", default="small",
                    help="tiny/base/small/medium (small = buen balance)")
    ap.add_argument("--lang", default=None, help="idioma, ej. es/en/ko/ja")
    ap.add_argument("--min-gap", type=float, default=0.35,
                    help="hueco minimo entre frases para proponer corte (s)")
    args = ap.parse_args()

    phrases, log = detect_vocal_phrases(args.song, args.model, args.lang)
    print(log)
    if not phrases:
        print("No se detecto voz cantada (o falta faster-whisper).")
        return 1

    print(f"\nFrases vocales ({len(phrases)}):")
    for p in phrases:
        print(f"  {fmt(p.start)} - {fmt(p.end)}  {p.text[:70]}")

    print("\nHuecos seguros para cortar (respiros entre frases):")
    safe = []
    for prev, nxt in zip(phrases, phrases[1:]):
        gap = nxt.start - prev.end
        if gap >= args.min_gap:
            safe.append((prev.end, nxt.start))
            print(f"  {fmt(prev.end)} - {fmt(nxt.start)}  (hueco de {gap:.2f} s)")
    if not safe:
        print("  Ninguno: la voz casi no respira; usa crossfade largo "
              "o un solo empalme entre coros repetidos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
