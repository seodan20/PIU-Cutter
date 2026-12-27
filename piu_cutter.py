#!/usr/bin/env python3
"""
PIU Cutter - prototipo modular (núcleo sin GUI)
Crea ediciones estilo Pump It Up de 90-120 s a partir de un archivo de audio.

Dependencias del núcleo: numpy, scipy (opcional) y ffmpeg en el PATH.
No requiere librosa: el análisis (onset, BPM, energía, chroma básico)
se hace con STFT de numpy. Eso lo hace instalable en casi cualquier PC,
a cambio de menos precisión que un modelo MIR dedicado (ver README).

Uso:
    python piu_cutter.py cancion.mp3
    python piu_cutter.py cancion.flac --genre edm --target 105 --outdir ./salida
    python piu_cutter.py cancion.mp3 --analyze-only
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- género ---
# Mapeo género -> reglas de edición (paso 2 de la especificación de Daniel)
GENRE_RULES = {
    "kpop_pop": dict(
        label="K-Pop / Pop", bars_per_phrase=8, crossfade_ms=(250, 500),
        climax="coro / fraseo vocal", outro="resolución armónica, cola corta"),
    "edm": dict(
        label="EDM / Trance / House", bars_per_phrase=8, crossfade_ms=(40, 90),
        climax="drop y subidas energéticas", outro="golpe en downbeat, cola corta"),
    "hardcore": dict(
        label="Hardcore / Speedcore / Rhythm Game", bars_per_phrase=4,
        crossfade_ms=(15, 45), climax="clímax de alta densidad",
        outro="golpe seco en downbeat, cola mínima"),
    "rock_metal": dict(
        label="Rock / Metal", bars_per_phrase=4, crossfade_ms=(50, 100),
        climax="riff / hook y coro", outro="cola corta o fade controlado"),
    "hiphop_trap": dict(
        label="Hip-Hop / Trap", bars_per_phrase=4, crossfade_ms=(30, 70),
        climax="hook / coro", outro="cierre en downbeat, cola corta"),
}
GENRE_ALIASES = {"kpop": "kpop_pop", "pop": "kpop_pop", "trance": "edm",
                 "house": "edm", "speedcore": "hardcore", "rock": "rock_metal",
                 "metal": "rock_metal", "hiphop": "hiphop_trap", "trap": "hiphop_trap"}


def resolve_genre(name: str | None) -> str | None:
    if not name:
        return None
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = GENRE_ALIASES.get(key, key)
    if key not in GENRE_RULES:
        raise ValueError(f"Género no válido: {name}. Opciones: {', '.join(GENRE_RULES)}")
    return key


# ----------------------------------------------------------------- audio ---
def _ffmpeg_bin() -> str:
    """Localiza ffmpeg: $PIU_FFMPEG, el incluido en el ejecutable
    empaquetado (PyInstaller: sys._MEIPASS o junto al .exe) o el PATH."""
    env = os.environ.get("PIU_FFMPEG")
    if env:
        return env
    name = "ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg"
    roots = []
    if getattr(sys, "frozen", False):
        roots += [Path(getattr(sys, "_MEIPASS", "")), Path(sys.executable).parent]
    for root in roots:
        for cand in (root / name, root / "_internal" / name):
            if cand.is_file():
                return str(cand)
    return shutil.which(name) or name


def _ffmpeg_decode(path: Path, sr: int, channels: int) -> np.ndarray:
    """Decodifica cualquier formato que ffmpeg entienda a float32 PCM."""
    cmd = [_ffmpeg_bin(), "-v", "error", "-i", str(path),
           "-f", "f32le", "-acodec", "pcm_f32le",
           "-ar", str(sr), "-ac", str(channels), "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg no pudo leer {path.name}: "
                           f"{proc.stderr.decode(errors='replace')[-400:]}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return audio


def _stft_mag(x: np.ndarray, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    window = np.hanning(n_fft).astype(np.float32)
    frames = 1 + max(0, (len(x) - n_fft) // hop)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    spec = np.fft.rfft(x[idx] * window, axis=1)
    return np.abs(spec).T  # (freq, tiempo)


@dataclass
class VocalPhrase:
    """Frase cantada detectada por Whisper (inicio/fin en segundos)."""
    start: float
    end: float
    text: str = ""


def detect_vocal_phrases(path: str | Path, model: str = "small",
                         language: str | None = None
                         ) -> tuple[list[VocalPhrase], str]:
    """Transcribe con faster-whisper (opcional) y devuelve las frases
    vocales con tiempos por palabra. Si faster-whisper no está instalado
    devuelve ([], aviso) en vez de romper: el motor sigue funcionando
    solo con energía/armonía, como antes de existir --vocal."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return [], ("Voz: faster-whisper no está instalado "
                    "(pip install faster-whisper); se sigue sin detección vocal.")
    # Decodificar con ffmpeg a 16 kHz mono y pasar el arreglo numpy:
    # evita depender de PyAV, cuya versión rompía la lectura de archivos.
    audio = _ffmpeg_decode(Path(path), 16000, 1).astype(np.float32)
    whisper = WhisperModel(model, device="cpu", compute_type="int8")
    segments, info = whisper.transcribe(
        audio, language=language, word_timestamps=True,
        vad_filter=False, beam_size=1)  # el VAD filtra el canto como ruido
    phrases = []
    for seg in segments:
        words = seg.words or []
        if words:
            phrases.append(VocalPhrase(
                float(words[0].start), float(words[-1].end),
                "".join(w.word for w in words).strip()))
    log = (f"Voz: {len(phrases)} frases vocales detectadas "
           f"(Whisper {model}, idioma {info.language} "
           f"{info.language_probability:.0%})")
    return phrases, log


def vocal_border_status(phrases: list[VocalPhrase], t: float) -> str:
    """Clasifica un borde de bloque contra las frases vocales:
    'hueco' (respiro entre frases), 'frase' (corta voz) o 'libre'."""
    for p in phrases:
        if p.start + 0.15 < t < p.end - 0.15:
            return "frase"
    for prev, nxt in zip(phrases, phrases[1:]):
        if prev.end - 0.15 <= t <= nxt.start + 0.15 and nxt.start - prev.end >= 0.35:
            return "hueco"
    return "libre"


@dataclass
class Analysis:
    path: Path
    duration: float
    bpm: float
    bpm_range: tuple[int, int] | None
    beat_times: np.ndarray
    genre: str
    genre_confidence: float
    bar_energy: np.ndarray = field(repr=False, default=None)   # energía por compás
    bar_chroma: np.ndarray = field(repr=False, default=None)   # chroma medio por compás
    log: list[str] = field(default_factory=list)
    vocal_phrases: list[VocalPhrase] = field(default_factory=list)

    @property
    def bpm_label(self) -> str:
        if self.bpm_range:
            return f"{self.bpm_range[0]}-{self.bpm_range[1]}BPM"
        return f"{round(self.bpm)}BPM"


def analyze(path: str | Path, genre: str | None = None,
            bpm_override: float | None = None,
            vocal: bool = False, vocal_model: str = "small",
            vocal_lang: str | None = None) -> Analysis:
    path = Path(path)
    sr, hop = 22050, 512
    mono = _ffmpeg_decode(path, sr, 1)
    duration = len(mono) / sr
    # Recortar silencio final: si no, el bloque de cierre incluye varios
    # segundos muertos (en la canción real de prueba eran ~8 s).
    audible = np.where(np.abs(mono) > 0.01 * (np.abs(mono).max() + 1e-9))[0]
    if len(audible):
        duration = min(duration, audible[-1] / sr + 0.3)
    if duration < 30:
        raise ValueError("La canción es demasiado corta para una edición de 90-120 s.")
    mag = _stft_mag(mono, 2048, hop)
    fps = sr / hop

    # Envolvente de onsets: flujo espectral positivo
    flux = np.maximum(0, np.diff(mag, axis=1)).sum(axis=0)
    flux = np.concatenate([[0], flux])
    flux = flux / (flux.max() + 1e-9)

    bpm, beat_times, bpm_range = _estimate_bpm_and_beats(flux, fps, duration)
    if bpm_override:
        # BPM manual: en canciones complicadas el detector se pierde
        # (BERMUDA salió 96 variando a 129) y la rejilla sale corrida.
        # Se conserva la fase del primer beat detectado.
        period = 60.0 / bpm_override
        phase = float(beat_times[0]) % period if len(beat_times) else 0.0
        beat_times = np.arange(phase, duration, period)
        bpm, bpm_range = float(bpm_override), None

    # Energía y chroma por compás (4 beats)
    bar_starts = beat_times[::4]
    if len(bar_starts) < 8:
        raise ValueError("No se detectaron suficientes compases; prueba con --bpm manual.")
    energy = (mag ** 2).sum(axis=0)
    chroma = _chroma(mag, sr)
    bar_energy, bar_chroma = [], []
    for i, start in enumerate(bar_starts):
        end = bar_starts[i + 1] if i + 1 < len(bar_starts) else duration
        # Recortar a los frames existentes: el último compás puede empezar
        # más allá del final del STFT y un slice vacío mete NaN que luego
        # contamina toda la energía al normalizar por el máximo.
        a = min(int(start * fps), energy.shape[0] - 1)
        b = min(max(int(end * fps), a + 1), energy.shape[0])
        bar_energy.append(float(np.sqrt(energy[a:b].mean())))
        c = chroma[:, a:b].mean(axis=1)
        bar_chroma.append(c / (np.linalg.norm(c) + 1e-9))
    bar_energy = np.nan_to_num(np.array(bar_energy))
    bar_energy /= (bar_energy.max() + 1e-9)

    suggested, confidence = _suggest_genre(mono, mag, sr, bpm)
    chosen = resolve_genre(genre) or suggested
    log = [f"Duración original: {duration:.1f} s",
           f"BPM estimado: {bpm:.1f}" + (f" (varía aprox. {bpm_range[0]}-{bpm_range[1]})"
                                         if bpm_range else ""),
           f"Género sugerido: {GENRE_RULES[suggested]['label']} "
           f"(confianza aprox. {confidence:.0%}; heurística, corrígela si falla)",
           f"Compases detectados: {len(bar_starts)}"]
    phrases: list[VocalPhrase] = []
    if vocal:
        phrases, vocal_log = detect_vocal_phrases(path, vocal_model, vocal_lang)
        log.append(vocal_log)
    return Analysis(path, duration, bpm, bpm_range, beat_times, chosen,
                    confidence, bar_energy, np.array(bar_chroma), log, phrases)


def _estimate_bpm_and_beats(flux, fps, duration):
    """Autocorrelación de la envolvente de onsets en 70-220 BPM."""
    x = flux - flux.mean()
    corr = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo, hi = int(np.ceil(60 * fps / 220)), int(60 * fps / 70)
    window = corr[lo:hi].copy()
    # Preferencia suave por el rango típico 90-190 BPM: sin ella, las
    # subdivisiones (doble corchea en metal/EDM) ganan y el BPM sale
    # inflado (p. ej. 235 en vez de ~172 en una canción real de prueba).
    bpms = 60 * fps / np.arange(lo, hi)
    window *= np.exp(-0.5 * ((np.log2(bpms / 135.0)) / 0.85) ** 2)
    lag = lo + int(np.argmax(window))
    # Interpolación parabólica: el lag es entero y a BPM alto cada frame
    # vale varios BPM, así que se refina con los vecinos del pico.
    if 0 < lag < len(corr) - 1:
        y0, y1, y2 = corr[lag - 1], corr[lag], corr[lag + 1]
        denom = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / denom if denom else 0.0
        shift = float(np.clip(shift, -0.5, 0.5))
    else:
        shift = 0.0
    bpm = 60 * fps / (lag + shift)

    # Fase: desplazamiento que maximiza onsets sobre los beats
    best_phase, best_score = 0, -1.0
    for phase in range(lag):
        score = flux[phase::lag].mean()
        if score > best_score:
            best_phase, best_score = phase, score
    beats = np.arange(best_phase / fps, duration, 60 / bpm)

    # ¿Tempo variable? BPM local por tercios; rango solo si varía de verdad
    thirds = []
    n = len(flux)
    for a, b in [(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]:
        seg = flux[a:b] - flux[a:b].mean()
        c = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
        if hi < len(c):
            w = c[lo:hi] * np.exp(-0.5 * ((np.log2(bpms / 135.0)) / 0.85) ** 2)
            thirds.append(60 * fps / (lo + int(np.argmax(w))))
    bpm_range = None
    # Rango solo si los tercios son plausibles junto al BPM global; si un
    # tercio cae en mitad/doble tempo es error de octava, no tempo variable.
    if thirds and max(thirds) - min(thirds) > 12 and min(thirds) >= 0.8 * bpm:
        bpm_range = (round(min(thirds)), round(max(thirds)))
    return bpm, beats, bpm_range


def _chroma(mag: np.ndarray, sr: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(2048, 1 / sr)
    chroma = np.zeros((12, mag.shape[1]), dtype=np.float32)
    valid = (freqs > 50) & (freqs < 5000)
    midi = np.round(69 + 12 * np.log2(freqs[valid] / 440.0)).astype(int)
    for pc in range(12):
        rows = np.where(valid)[0][midi % 12 == pc]
        if len(rows):
            chroma[pc] = mag[rows].sum(axis=0)
    return chroma


def _suggest_genre(mono, mag, sr, bpm) -> tuple[str, float]:
    """Heurística transparente (sin modelo pesado). Confianza modesta a propósito:
    el selector manual manda. Reglas: BPM muy alto -> hardcore; brillo alto y
    BPM de baile -> EDM; graves dominantes y BPM bajo -> hip-hop/trap; resto pop."""
    freqs = np.fft.rfftfreq(2048, 1 / sr)
    power = (mag ** 2).mean(axis=1)
    centroid = float((freqs * power).sum() / (power.sum() + 1e-9))
    bass_ratio = float(power[freqs < 150].sum() / (power.sum() + 1e-9))
    if bpm >= 175:
        return "hardcore", 0.55
    if 118 <= bpm <= 150 and centroid > 2600:
        return "edm", 0.50
    if bpm <= 105 and bass_ratio > 0.35:
        return "hiphop_trap", 0.45
    if centroid > 3200:
        return "rock_metal", 0.35
    return "kpop_pop", 0.40


# ------------------------------------------------------------------ corte ---
@dataclass
class Segment:
    start_bar: int
    end_bar: int  # exclusivo
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class CutPlan:
    segments: list[Segment]
    genre: str
    crossfade_ms: int
    score: float
    log: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return sum(s.duration for s in self.segments)


def plan_cut(an: Analysis, target: float = 105.0,
             min_dur: float = 90.0, max_dur: float = 120.0,
             keep_intro: bool = False) -> CutPlan:
    """
    Elige 2-3 bloques coherentes (frases completas según género):
    apertura desde el inicio (saltando intro floja), clímax de alta energía
    y cierre que termina con el final real de la canción. Penaliza bloques
    repetidos (similitud de chroma) para no duplicar el mismo coro.
    """
    rules = GENRE_RULES[an.genre]
    phrase = rules["bars_per_phrase"]
    bar_starts = an.beat_times[::4]
    n_bars = len(bar_starts)
    bar_dur = 4 * 60 / an.bpm

    def seg_time(a: int, b: int) -> tuple[float, float]:
        start = float(bar_starts[a])
        end = float(bar_starts[b]) if b < n_bars else an.duration
        return start, end

    def block_score(a: int, b: int) -> float:
        return float(an.bar_energy[a:b].mean())


    def repetition(a: int, b: int, c: int, d: int) -> float:
        va, vb = an.bar_chroma[a:b].mean(axis=0), an.bar_chroma[c:d].mean(axis=0)
        return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))

    # Apertura: primera frase con energía decente (salta intros muy flojas),
    # salvo keep_intro: Daniel pidió respetar el inicio original y llegar
    # por crossfade a la parte fuerte, porque arrancar directo en el grito
    # suena forzado (prueba real Hunting Soul, 2026-12-24).
    intro_start = 0
    if not keep_intro:
        for a in range(0, max(1, n_bars // 4), phrase):
            if block_score(a, min(a + phrase, n_bars)) > 0.35:
                intro_start = a
                break

    def splice_score(before_end: int, after_start: int) -> float:
        # Continuidad del empalme: la última frase antes del corte y la
        # primera después deben parecerse en armonía (chroma) y energía.
        # Sin esto, el corte de Death Of A Swan a los 36 s caía de una
        # frase fuerte a una floja y sonaba mal (reporte de Daniel).
        if before_end < phrase or after_start + phrase > n_bars:
            return 0.0
        sim = repetition(before_end - phrase, before_end,
                         after_start, after_start + phrase)
        ediff = abs(block_score(before_end - phrase, before_end)
                    - block_score(after_start, after_start + phrase))
        return -0.45 * ediff + 0.08 * sim

    def vocal_score(t: float) -> float:
        # Con --vocal, un borde en medio de frase vocal corta palabras
        # (el fallo clásico en K-pop/hip-hop/pop): penalización fuerte,
        # mayor entre más adentro de la frase caiga. Un borde en el
        # respiro entre frases recibe bonus. Sin frases detectadas el
        # término es 0 y el plan es idéntico al de siempre.
        if not an.vocal_phrases:
            return 0.0
        for p in an.vocal_phrases:
            if p.start < t < p.end:
                depth = min(t - p.start, p.end - t)
                return -(0.8 + 2.2 * min(depth, 1.0))
        for prev, nxt in zip(an.vocal_phrases, an.vocal_phrases[1:]):
            if prev.end <= t <= nxt.start and nxt.start - prev.end >= 0.35:
                return 0.45
        return 0.0

    def cut_penalty(bar: int) -> float:
        # Penaliza cortar donde la energía no baja a ninguno de los dos
        # lados: ahí suele ir una voz/grito a medias (en la prueba real el
        # corte a los 116 s partía un grito). Un buen empalme cae en un
        # respiro de frase, con energía menor antes o después.
        if bar <= 0 or bar >= n_bars:
            return 0.0
        before = float(an.bar_energy[max(0, bar - 2):bar].mean())
        after = float(an.bar_energy[bar:bar + 2].mean())
        return max(0.0, min(before, after) - 0.50)

    best: CutPlan | None = None
    # Longitudes en frases, escaladas por BPM: a tempo alto una frase de
    # 4 compases dura ~5 s y con topes fijos (1-2/2-4/1-2) el total no
    # llega a 90 s. Se buscan bloques de ~10-28 s apertura, ~40-85 s
    # clímax y ~10-32 s cierre, siempre en frases completas.
    # En géneros de frases largas (8 compases) los bordes pueden caer a
    # mitad de frase: en BERMUDA el coro entra en el compás 26, no en
    # múltiplo de 8, y forzar la rejilla cortaba palabras (Daniel,
    # 2026-12-27). Ahí los bloques se miden en pasos de 2 compases.
    step = 2 if phrase >= 8 else phrase

    def bar_range(lo_s: float, hi_s: float) -> range:
        import math
        lo = max(step, math.ceil(lo_s / bar_dur / step) * step)
        hi = max(lo, int(hi_s / bar_dur / step) * step)
        return range(lo, hi + 1, step)

    for intro_bars in bar_range(35, 55) if keep_intro else bar_range(11, 28):
        intro = (intro_start, min(intro_start + intro_bars, n_bars))
        for outro_bars in bar_range(15, 32):
            outro = (max(intro[1], n_bars - outro_bars), n_bars)
            fixed = (seg_time(*intro)[1] - seg_time(*intro)[0]
                     + seg_time(*outro)[1] - seg_time(*outro)[0])
            if fixed >= max_dur:
                continue
            for length in bar_range(28, 70) if keep_intro else bar_range(35, 80):
                for a in range(intro[1], max(intro[1] + 1, outro[0] - length + 1), step):
                    b = a + length
                    if b > outro[0]:
                        continue
                    total = fixed + (seg_time(a, b)[1] - seg_time(a, b)[0])
                    if not (min_dur <= total <= max_dur):
                        continue
                    score = (2.0 * block_score(a, b)
                             + 0.6 * block_score(*intro)
                             + 0.8 * block_score(*outro)
                             - 0.9 * max(0.0, repetition(a, b, *intro) - 0.75)
                             - 0.9 * max(0.0, repetition(a, b, *outro) - 0.75)
                             + splice_score(intro[1], a)
                             + splice_score(b, outro[0])
                             - 1.4 * (cut_penalty(intro[1]) + cut_penalty(a)
                                      + cut_penalty(b) + cut_penalty(outro[0]))
                             + (vocal_score(seg_time(*intro)[1])
                                + vocal_score(seg_time(a, b)[0])
                                + vocal_score(seg_time(a, b)[1])
                                + vocal_score(seg_time(*outro)[0]))
                             - abs(total - target) / 35.0)
                    if best is None or score > best.score:
                        segs = [Segment(x, y, *seg_time(x, y))
                                for x, y in (intro, (a, b), outro)]
                        lo, hi = rules["crossfade_ms"]
                        best = CutPlan(segs, an.genre, (lo + hi) // 2, score)
    if best is None:
        raise ValueError("No se encontró un corte de 90-120 s con frases completas; "
                         "prueba otro género (frases más cortas) o revisa el BPM.")
    best.log = [f"Género aplicado: {rules['label']} "
                f"(frases de {phrase} compases, crossfade {best.crossfade_ms} ms, "
                f"prioridad: {rules['climax']}; cierre: {rules['outro']})",
                *[f"  Bloque {i+1}: {s.start:6.1f}s - {s.end:6.1f}s "
                  f"({s.duration:.1f}s, compases {s.start_bar}-{s.end_bar})"
                  for i, s in enumerate(best.segments)],
                f"Duración final: {best.duration:.1f} s"]
    if an.vocal_phrases:
        borders = [t for s in best.segments for t in (s.start, s.end)][1:-1]
        best.log.append("Bordes contra la voz: " + ", ".join(
            f"{t:.1f}s={vocal_border_status(an.vocal_phrases, t)}"
            for t in borders))
    return best


def render(an: Analysis, plan: CutPlan, out_path: Path) -> Path:
    """Ensambla en PCM float (sin pérdida), crossfade equal-power,
    normaliza con limitador suave y codifica MP3 320 kbps CBR solo al final."""
    sr = 44100
    stereo = _ffmpeg_decode(an.path, sr, 2)
    # crossfade_ms puede ser un valor o una lista por empalme: Daniel pidió
    # en Death Of A Swan que la primera parte baje en fade-out y la segunda
    # entre más lento (crossfade largo solo en ese empalme, 2026-12-24).
    fades_ms = (plan.crossfade_ms if isinstance(plan.crossfade_ms, list)
                else [plan.crossfade_ms] * (len(plan.segments) - 1))
    pieces = []
    for s in plan.segments:
        pieces.append(stereo[int(s.start * sr):int(s.end * sr)].copy())
    out = pieces[0]
    for idx, piece in enumerate(pieces[1:]):
        fade = int(fades_ms[min(idx, len(fades_ms) - 1)] / 1000 * sr)
        n = min(fade, len(out), len(piece))
        t = np.linspace(0, math.pi / 2, n, dtype=np.float32)[:, None]
        mixed = out[-n:] * np.cos(t) + piece[:n] * np.sin(t)  # equal-power
        out = np.vstack([out[:-n], mixed, piece[n:]])
    peak = np.abs(out).max()
    if peak > 0:
        out = out * (0.89 / peak)          # ~ -1 dBFS
    out = np.tanh(out * 1.05) / np.tanh(1.05)  # limitador suave anti-clipping

    out_path.parent.mkdir(parents=True, exist_ok=True)
    title = out_path.stem.replace("_", " ")
    cmd = [_ffmpeg_bin(), "-v", "error", "-y",
           "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-",
           "-codec:a", "libmp3lame", "-b:a", "320k", "-ar", "44100",
           "-metadata", f"title={title}",
           "-metadata", f"comment=Edicion Pump It Up {an.bpm_label} "
                        f"({GENRE_RULES[plan.genre]['label']})",
           str(out_path)]
    proc = subprocess.run(cmd, input=out.astype(np.float32).tobytes(),
                          capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg falló al exportar: "
                           f"{proc.stderr.decode(errors='replace')[-400:]}")
    return out_path


def suggested_name(an: Analysis) -> str:
    stem = re.sub(r"[^A-Za-z0-9 _-]+", "", an.path.stem).strip().replace(" ", "_")
    return f"{stem}_{an.bpm_label}_PIU.mp3"


def _parse_time(text: str, duration: float) -> float:
    text = text.strip().lower()
    if text in ("end", "fin", "final"):
        return duration
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        total = 0.0
        for p in parts:
            total = total * 60 + p
        return total
    return float(text)


def manual_plan(an: Analysis, spec: str) -> CutPlan:
    """Plan con segmentos marcados por el usuario, ej.
    --segments "0:00-0:50,2:21-2:51,3:13-end". Para canciones donde la
    detección automática corta palabras: el oído humano elige los cortes
    y el programa solo ensambla con crossfade (pedido de Daniel tras
    BERMUDA [Triangle], 2026-12-27)."""
    segs = []
    for chunk in spec.split(","):
        a, _, b = chunk.partition("-")
        start = _parse_time(a, an.duration)
        end = _parse_time(b, an.duration)
        if not (0 <= start < end <= an.duration + 0.5):
            raise ValueError(f"Segmento inválido: {chunk!r} "
                             f"(la canción dura {an.duration:.1f} s)")
        segs.append(Segment(0, 0, start, min(end, an.duration)))
    if not segs:
        raise ValueError("--segments vacío")
    lo, hi = GENRE_RULES[an.genre]["crossfade_ms"]
    plan = CutPlan(segs, an.genre, (lo + hi) // 2, 0.0)
    plan.log = ["Plan manual (segmentos marcados por el usuario):",
                *[f"  Bloque {i+1}: {s.start:6.1f}s - {s.end:6.1f}s "
                  f"({s.duration:.1f}s)" for i, s in enumerate(segs)],
                f"Duración final: {plan.duration:.1f} s"]
    if not (90 <= plan.duration <= 120):
        plan.log.append("OJO: fuera del rango Pump It Up de 90-120 s")
    if an.vocal_phrases:
        borders = [t for s in segs for t in (s.start, s.end)][1:-1]
        plan.log.append("Bordes contra la voz: " + ", ".join(
            f"{t:.1f}s={vocal_border_status(an.vocal_phrases, t)}"
            for t in borders))
    return plan


# -------------------------------------------------------------------- CLI ---
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ediciones Pump It Up de 90-120 s")
    ap.add_argument("song", help="Archivo de audio (MP3/WAV/FLAC/...)")
    ap.add_argument("--genre", help=f"Género manual: {', '.join(GENRE_RULES)}")
    ap.add_argument("--target", type=float, default=105.0,
                    help="Duración objetivo dentro de 90-120 (def. 105)")
    ap.add_argument("--outdir", default=".", help="Carpeta destino (local o USB)")
    ap.add_argument("--crossfade-ms",
                    help="Crossfade en ms: un valor o lista por empalme, ej. 2500,75")
    ap.add_argument("--bpm", type=float,
                    help="BPM manual, cuando el detector se pierde")
    ap.add_argument("--segments",
                    help='Segmentos manuales "0:00-0:50,2:21-2:51,3:13-end"')
    ap.add_argument("--keep-intro", action="store_true",
                    help="Respeta el inicio original en vez de saltar la intro floja")
    ap.add_argument("--vocal", action="store_true",
                    help="Detecta frases vocales con Whisper y evita cortar "
                         "palabras (requiere faster-whisper; si falta, avisa "
                         "y sigue sin detección vocal)")
    ap.add_argument("--vocal-model", default="small",
                    help="Modelo Whisper: tiny/base/small/medium (def. small)")
    ap.add_argument("--vocal-lang",
                    help="Idioma de la letra, ej. es/en/ko/ja (def. automático)")
    ap.add_argument("--analyze-only", action="store_true",
                    help="Solo analiza y muestra el plan, sin exportar")
    args = ap.parse_args(argv)
    if not (90 <= args.target <= 120):
        ap.error("--target debe estar entre 90 y 120")

    an = analyze(args.song, genre=args.genre, bpm_override=args.bpm,
                 vocal=args.vocal, vocal_model=args.vocal_model,
                 vocal_lang=args.vocal_lang)
    plan = (manual_plan(an, args.segments) if args.segments
            else plan_cut(an, target=args.target, keep_intro=args.keep_intro))
    if args.crossfade_ms:
        vals = [int(v) for v in args.crossfade_ms.split(",")]
        plan.crossfade_ms = vals if len(vals) > 1 else vals[0]
        plan.log.append(f"Crossfade manual: {args.crossfade_ms} ms")
    for line in an.log + plan.log:
        print(line)
    if args.analyze_only:
        print(json.dumps({"bpm": round(an.bpm), "genre": an.genre,
                          "duration": round(plan.duration, 1),
                          "vocal_phrases": len(an.vocal_phrases),
                          "segments": [[round(s.start, 1), round(s.end, 1)]
                                       for s in plan.segments]}))
        return 0
    out = render(an, plan, Path(args.outdir) / suggested_name(an))
    print(f"Guardado: {out}  (MP3 320 kbps CBR, 44.1 kHz estéreo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
