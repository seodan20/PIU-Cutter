"""Stub de PyAV solo para el ejecutable empaquetado.

faster-whisper importa `av` al arrancar, pero PIU Cutter siempre le pasa
el audio ya decodificado como arreglo numpy (decodifica ffmpeg), así que
PyAV nunca se usa. Incluir el PyAV real costaría ~105 MB de librerías.
Este stub satisface el import; si algo intentara decodificar con PyAV,
falla con un mensaje claro en vez de en silencio.
"""


def open(*args, **kwargs):
    raise RuntimeError(
        "PyAV no va incluido en el ejecutable; PIU Cutter decodifica "
        "con ffmpeg y pasa el audio a Whisper como arreglo numpy.")
