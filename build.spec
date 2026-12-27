# -*- mode: python ; coding: utf-8 -*-
"""Spec compartido de PyInstaller (Linux y Windows).

Genera dist/piu-cutter/ (onedir): ejecutable piu-cutter[.exe] + _internal/
con Python, PySide6, numpy, faster-whisper/ctranslate2 y ffmpeg incluido.

El modelo Whisper NO va dentro (versión ligera): faster-whisper lo descarga
la primera vez que se usa la detección vocal (~500 MB el modelo small) y
queda en la caché del usuario.

ffmpeg: se toma de $FFMPEG_BIN o del PATH al compilar. En Windows el
workflow lo descarga (build estático) y apunta FFMPEG_BIN a ffmpeg.exe.
"""
import os
import shutil
import sys

from PyInstaller.utils.hooks import collect_all

datas, binaries, hiddenimports = [], [], []
for pkg in ("faster_whisper", "ctranslate2", "tokenizers", "huggingface_hub"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

ffmpeg = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
if ffmpeg:
    binaries.append((ffmpeg, "."))
else:
    print("AVISO: ffmpeg no encontrado al compilar; el ejecutable lo "
          "buscará en el PATH del usuario.")

a = Analysis(
    ["app.py"],
    # packaging/av.py: stub de PyAV (faster-whisper lo importa pero no
    # se usa; ver el archivo). Va primero para ganarle al PyAV real.
    pathex=["packaging"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    # Recortar PySide6 a lo que la GUI usa (sin WebEngine/3D/PDF/etc.)
    excludes=[
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebChannel", "PySide6.QtQml", "PySide6.QtQuick",
        "PySide6.Qt3DCore", "PySide6.QtPdf", "PySide6.QtMultimedia",
        "tkinter", "matplotlib", "scipy",
        # hf_xet no se usa; PyAV real tampoco (stub en packaging/av.py,
        # sus ~105 MB de libs se filtran abajo con av.libs)
        "hf_xet",
    ],
    noarchive=False,
)

# Adelgazar: fuera libs Qt que la GUI no carga y traducciones de Qt
_DROP = ("libQt6Quick", "libQt6Qml", "libQt6Pdf", "Qt/translations",
         "Qt\\translations", "av.libs", "hf_xet")
a.binaries = [b for b in a.binaries
              if not any(s in b[0].replace("\\", "/") for s in _DROP)]
a.datas = [d for d in a.datas
           if not any(s in d[0].replace("\\", "/") for s in _DROP)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="piu-cutter",
    debug=False,
    strip=False,
    upx=False,
    # Consola activada para que --cli imprima en terminal (también Windows)
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="piu-cutter",
)
