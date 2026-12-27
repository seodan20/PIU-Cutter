# PIU Cutter — ediciones Pump It Up de 90–120 s

Aplicación para crear cortes estilo Pump It Up a partir de canciones
completas, construida con Daniel y probada con canciones reales de metal,
K-pop, EDM, hardcore, hip-hop, pop, jazz, eurobeat, J-core, drum & bass,
dubstep, clásica y trot (diciembre 2026).

## Instalación

Requiere Python 3.10+ y `ffmpeg` en el PATH
(en Windows: `winget install Gyan.FFmpeg`; en Linux: `sudo apt install ffmpeg`).

```bash
cd pump-it-up-cutter
python3 -m venv .venv-app
.venv-app/bin/pip install -r requirements.txt   # numpy, PySide6, faster-whisper
```

En Windows el venv se usa como `.venv-app\Scripts\python`.

El motor (`piu_cutter.py`) solo necesita `numpy` + `ffmpeg`; PySide6 es
para la interfaz y faster-whisper para la detección vocal (opcional: sin
él, `--vocal` avisa y sigue sin detección de voz). El modelo Whisper
`small` (~500 MB) se descarga solo la primera vez que se usa la voz y
después corre local, sin internet.

## Uso: aplicación gráfica

```bash
.venv-app/bin/python app.py [cancion.mp3]
```

Flujo: abrir o arrastrar la canción → **Analizar** (BPM, género, energía
por compás; la franja amarilla marca las frases vocales si la voz está
activada y el verde los bloques elegidos) → corregir género/BPM si el
detector se perdió → **Generar corte** → **Escuchar resultado** con el
reproductor del sistema → reintentar con otro género/objetivo o ajustar
segmentos y crossfades a mano → el MP3 queda en la carpeta elegida
(local o USB).

Opciones de la ventana: género (automático o manual), BPM manual,
duración objetivo 90–120 s, respetar intro, evitar cortar palabras
(Whisper, con idioma), segmentos manuales, crossfade por empalme y
carpeta destino.

## Uso: línea de comandos

```bash
python piu_cutter.py cancion.mp3                                  # corte completo
python piu_cutter.py cancion.flac --genre edm --target 105 --outdir D:\USB
python piu_cutter.py cancion.mp3 --genre pop --keep-intro --vocal # sin cortar palabras
python piu_cutter.py cancion.mp3 --analyze-only                   # solo BPM/plan
python vocal_cuts.py cancion.mp3 --lang es                        # frases y huecos seguros
```

Salida: `Cancion_175BPM_PIU.mp3` (o `Cancion_80-150BPM_PIU.mp3` si el tempo
varía), MP3 320 kbps CBR, 44.1 kHz estéreo, con título y comentario ID3.

## Cómo funciona

```
app.py                 interfaz PySide6 (no duplica lógica)
piu_cutter.py          motor reutilizable + CLI
  analyze()            decodifica con ffmpeg → STFT (numpy) → envolvente de
                       onsets → BPM por autocorrelación (70–220) → rejilla de
                       beats/compases → energía y chroma por compás;
                       con vocal=True transcribe la letra con Whisper
  plan_cut()           elige 3 bloques de frases completas: apertura,
                       clímax de alta energía y cierre con el final real;
                       penaliza bloques repetidos (chroma), empalmes sin
                       continuidad, cortes sin respiro de energía y, con
                       voz, bordes en medio de frase vocal (prefiere los
                       huecos entre frases); total siempre 90–120 s
  manual_plan()        segmentos marcados por el usuario (modo asistido)
  render()             ensambla en PCM float, crossfade equal-power por
                       empalme, normalización ~-1 dBFS + limitador suave,
                       MP3 320 solo al final
vocal_cuts.py          diagnóstico: frases vocales y huecos seguros
```

Decisión de stack: el motor usa solo `numpy` + `ffmpeg` (sin librosa).
Instalar librosa en Windows suele ser la parte que se rompe; con
numpy+ffmpeg corre casi en cualquier PC.

## Mapeo género → reglas de edición

| Género | Frase | Crossfade | Prioridad de clímax | Cierre |
|---|---|---|---|---|
| K-Pop / Pop | 8 compases* | 250–500 ms | coro / fraseo vocal | resolución armónica |
| EDM / Trance / House | 8 compases* | 40–90 ms | drop / subidas | golpe en downbeat |
| Hardcore / Speedcore | 4 compases | 15–45 ms | clímax de alta densidad | golpe seco, cola mínima |
| Rock / Metal | 4 compases | 50–100 ms | riff / hook / coro | cola corta o fade |
| Hip-Hop / Trap | 4 compases | 30–70 ms | hook / coro | downbeat, cola corta |

\* En géneros de frases de 8 compases los bordes se mueven en pasos de 2
compases: en BERMUDA [Triangle] el coro entra en el compás 26, no en
múltiplo de 8, y forzar la rejilla cortaba palabras.

La detección automática de género es una heurística transparente (BPM +
brillo espectral + peso de graves) con confianza modesta a propósito: el
selector manual siempre manda. Lecciones de las pruebas reales: la
electrónica (EDM/hardcore/eurobeat/J-core) sale casi perfecta sola; en
voz (K-pop, hip-hop, pop, trot) y clásica, un solo empalme con crossfade
largo (2.5 s) o la detección vocal es lo que salva los cortes.

## Modo asistido (canciones complicadas)

Cuando la detección automática corta palabras, el usuario ayuda:

- `--segments "0:00-0:50,2:21-2:51,3:13-end"`: segmentos marcados a oído;
  el programa solo ensambla con crossfade. Avisa si el total sale de 90–120 s.
- `--bpm 128`: BPM manual cuando el detector se pierde.
- `--crossfade-ms 75,2500`: crossfade por empalme; el largo hace que una
  parte baje en fade-out y la siguiente entre despacio.
- `--vocal [--vocal-lang es|en|ko|ja] [--vocal-model small]`: Whisper
  detecta las frases cantadas y el planificador penaliza los bordes que
  caigan en medio de frase, prefiriendo los respiros. Tarda ~1 min por
  canción en CPU. Sin faster-whisper instalado avisa y sigue sin voz.

## Limitaciones reales

- Distinguir coro de drop/bridge al 100% no es fiable sin un modelo MIR
  entrenado; "clímax" = energía alta + no repetido + continuidad de
  empalme. La escucha previa y el reintento siguen siendo parte del flujo.
- BPM por autocorrelación puede caer en mitad/doble tempo (drum & bass,
  swing, intros sin percusión); por eso el BPM es editable a mano.
- Whisper transcribe canto con errores y sus tiempos por palabra son
  aproximados (±0.2 s); en rap muy rápido o voces con mucho efecto puede
  perder frases. Aun así evita la mayoría de los cortes de palabra.
- Cortes con colas largas de reverb/delay pueden sonar abruptos aunque el
  crossfade sea equal-power; la separación de stems (Demucs) queda como
  mejora futura.
- La rejilla supone compás de 4/4 constante, cierto en casi todo Pump It
  Up pero no en temas con compases irregulares.
- El ejecutable empaquetado es onedir (~520 MB): hay que mover la carpeta
  completa, no solo el binario. En Linux la GUI necesita libEGL del
  sistema (`sudo apt install libegl1` en Debian/Ubuntu); la CLI no.

## Pruebas

- Regresión: Hunting Soul (metal, `--keep-intro`) sin `--vocal` produce el
  plan aprobado 0.3–39.0 / 66.6–121.8 / 218.4–234.2 (109.6 s, 174 BPM).
- Voz: Celebration (pop, `--keep-intro --vocal`) mueve los bordes fuera
  de las frases vocales (sin voz: 42.0/61.0/110.5/184.7, tres en medio de
  frase; con voz: 42.0/61.0/106.7/177.1, ninguno en medio de frase).
- GUI: ventana PySide6 verificada en modo offscreen (análisis + render +
  registro + botón de escucha) sobre Celebration.

## Ejecutable empaquetado (sin instalar Python)

Con PyInstaller se genera una carpeta autocontenida `dist/piu-cutter/`
(onedir, ~520 MB) con el ejecutable, Python, PySide6, numpy,
faster-whisper/ctranslate2 y **ffmpeg incluido**. El modelo Whisper
**no** va dentro (versión ligera): la primera vez que actives la
detección vocal se descarga el modelo `small` (~500 MB, necesita
internet esa vez) y queda en la caché del usuario; después corre local.

### Linux (compilado y probado)

```bash
.venv-app/bin/pip install pyinstaller
.venv-app/bin/pyinstaller --noconfirm --clean build.spec
./dist/piu-cutter/piu-cutter [cancion.mp3]        # interfaz gráfica
./dist/piu-cutter/piu-cutter --cli cancion.mp3 --genre pop --keep-intro --vocal
```

La GUI en Linux necesita libEGL del sistema (`sudo apt install libegl1`
en Debian/Ubuntu, presente en casi todo escritorio); el modo `--cli`
no necesita librerías gráficas. Para llevarlo a otra máquina se copia
la carpeta `dist/piu-cutter/` completa (o se comprime en ZIP/tar.gz).

### Windows (.exe vía GitHub Actions)

PyInstaller compila para el sistema donde corre, así que el `.exe` se
genera en la nube con el workflow
`.github/workflows/build-windows.yml`:

1. Sube este proyecto a un repositorio de GitHub.
2. En la pestaña **Actions** → **Build Windows (.exe)** → **Run
   workflow** (o publica un tag `v1.0` y corre solo).
3. Al terminar, descarga el artefacto **piu-cutter-windows** de esa
   ejecución: es la carpeta `piu-cutter/` con `piu-cutter.exe` dentro.
4. Descomprímela donde quieras y abre `piu-cutter.exe` con doble clic.
   No hay que instalar Python ni ffmpeg: van incluidos. La primera
   detección vocal descarga el modelo Whisper como se explicó arriba.

El workflow además prueba el `.exe` generado (ayuda + corte de una
canción de prueba sin ffmpeg en el PATH) antes de subir el artefacto.
Nota: como el ejecutable no está firmado, Windows SmartScreen puede
pedir confirmación la primera vez ("Más información" → "Ejecutar de
todas formas").

### Detalles del empaquetado

- `build.spec` es el spec compartido Linux/Windows. Toma ffmpeg de
  `$FFMPEG_BIN` o del PATH al compilar; el motor lo busca en tiempo de
  ejecución junto al ejecutable (`_internal/ffmpeg[.exe]`), luego en
  el PATH, o donde diga `$PIU_FFMPEG`.
- `packaging/av.py` es un stub de PyAV: faster-whisper lo importa al
  arrancar pero nunca se usa (decodifica ffmpeg), y el real costaría
  ~105 MB extra.
- Consola activada a propósito para que `--cli` imprima en terminal;
  en Windows se ve una ventana de consola junto a la GUI.
