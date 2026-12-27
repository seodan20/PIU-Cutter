#!/usr/bin/env python3
"""PIU Cutter — interfaz gráfica (PySide6) sobre el motor piu_cutter.py.

Flujo: abrir/arrastrar canción → análisis automático (BPM, género,
energía por compás y, si se activa, frases vocales con Whisper) →
corregir género/BPM → generar corte → escuchar → reintentar o ajustar
segmentos a mano → guardar en carpeta/USB.

Uso:
    .venv-app/bin/python app.py [cancion.mp3]

La GUI no duplica lógica: todo el análisis, el plan y el render viven
en piu_cutter.py; aquí solo se recogen opciones y se muestran resultados.
"""
from __future__ import annotations

import sys
from pathlib import Path

import piu_cutter as engine

# --cli/--help antes de importar PySide6: la terminal no debe depender
# de las librerías gráficas (libEGL etc.) del sistema.
if __name__ == "__main__" and len(sys.argv) > 1:
    if sys.argv[1] == "--cli":
        sys.exit(engine.main(sys.argv[2:]))
    if sys.argv[1] in ("-h", "--help"):
        print("PIU Cutter — uso: piu-cutter [cancion.mp3]  (interfaz gráfica)\n"
              "             piu-cutter --cli cancion.mp3 [opciones]  (terminal)\n"
              "Opciones de terminal: piu-cutter --cli --help")
        sys.exit(0)

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

AUDIO_FILTER = "Audio (*.mp3 *.wav *.flac *.ogg *.m4a *.aac);;Todos (*.*)"


class Worker(QObject):
    """Ejecuta una función pesada fuera del hilo de la GUI."""
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def run(self):
        try:
            self.done.emit(self._fn())
        except Exception as exc:  # se muestra en la GUI, no se traga
            self.failed.emit(str(exc))


class EnergyView(QWidget):
    """Energía por compás con los bloques del plan y las frases vocales."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(110)
        self.analysis = None
        self.plan = None

    def set_data(self, analysis, plan):
        self.analysis, self.plan = analysis, plan
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 28))
        an = self.analysis
        if an is None or an.bar_energy is None:
            painter.setPen(QColor(160, 160, 160))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "Abre una canción para ver su energía por compás")
            return
        w, h = self.width(), self.height()
        bar_starts = an.beat_times[::4]
        n = len(an.bar_energy)

        def x_of(t):
            return int(t / max(an.duration, 1e-9) * w)

        # Frases vocales: franja superior
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(240, 180, 60, 160))
        for p in an.vocal_phrases:
            painter.drawRect(x_of(p.start), 4,
                             max(1, x_of(p.end) - x_of(p.start)), 8)
        # Bloques elegidos: fondo
        if self.plan:
            painter.setBrush(QColor(70, 140, 90, 90))
            for s in self.plan.segments:
                painter.drawRect(x_of(s.start), 16,
                                 max(1, x_of(s.end) - x_of(s.start)), h - 16)
        # Barras de energía
        painter.setBrush(QColor(90, 170, 240))
        for i in range(n):
            x = int(i / n * w)
            bw = max(1, int(w / n) - 1)
            bh = int(float(an.bar_energy[i]) * (h - 24))
            painter.drawRect(x, h - bh, bw, bh)
        # Bordes del plan
        if self.plan:
            painter.setPen(QColor(255, 90, 90))
            for s in self.plan.segments:
                for t in (s.start, s.end):
                    painter.drawLine(x_of(t), 16, x_of(t), h)


class MainWindow(QMainWindow):
    def __init__(self, initial_song: str | None = None):
        super().__init__()
        self.setWindowTitle("PIU Cutter — ediciones Pump It Up")
        self.resize(880, 680)
        self.setAcceptDrops(True)
        self.song: Path | None = None
        self.analysis = None
        self.plan = None
        self.last_output: Path | None = None
        self._thread: QThread | None = None
        self._worker: Worker | None = None
        self._build_ui()
        if initial_song:
            self.set_song(Path(initial_song))

    # ------------------------------------------------------------- UI ---
    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)

        row = QHBoxLayout()
        self.song_label = QLabel("Sin canción (arrastra un archivo aquí)")
        open_btn = QPushButton("Abrir canción…")
        open_btn.clicked.connect(self.open_song)
        row.addWidget(self.song_label, 1)
        row.addWidget(open_btn)
        layout.addLayout(row)

        self.energy = EnergyView()
        layout.addWidget(self.energy)

        form = QFormLayout()
        self.genre_combo = QComboBox()
        self.genre_combo.addItem("Automático", None)
        for key, rules in engine.GENRE_RULES.items():
            self.genre_combo.addItem(rules["label"], key)
        form.addRow("Género:", self.genre_combo)

        self.bpm_spin = QSpinBox()
        self.bpm_spin.setRange(0, 300)
        self.bpm_spin.setSpecialValueText("Automático")
        self.bpm_spin.setSuffix(" BPM")
        form.addRow("BPM manual (0 = automático):", self.bpm_spin)

        self.target_spin = QSpinBox()
        self.target_spin.setRange(90, 120)
        self.target_spin.setValue(108)
        self.target_spin.setSuffix(" s")
        form.addRow("Duración objetivo:", self.target_spin)

        self.keep_intro = QCheckBox("Respetar el inicio original")
        self.keep_intro.setChecked(True)
        form.addRow("", self.keep_intro)

        vocal_row = QHBoxLayout()
        self.vocal_check = QCheckBox("Evitar cortar palabras (Whisper)")
        self.vocal_lang = QComboBox()
        for label, code in [("Idioma auto", None), ("Español", "es"),
                            ("English", "en"), ("한국어", "ko"),
                            ("日本語", "ja")]:
            self.vocal_lang.addItem(label, code)
        vocal_row.addWidget(self.vocal_check)
        vocal_row.addWidget(self.vocal_lang)
        form.addRow("Voz:", vocal_row)

        self.segments_edit = QLineEdit()
        self.segments_edit.setPlaceholderText(
            'Vacío = automático. Manual ej.: 0:00-0:47,1:54-end')
        form.addRow("Segmentos manuales:", self.segments_edit)

        self.crossfade_edit = QLineEdit()
        self.crossfade_edit.setPlaceholderText(
            "Vacío = según género. Ej.: 2500 o 75,2500 (ms por empalme)")
        form.addRow("Crossfade ms:", self.crossfade_edit)

        out_row = QHBoxLayout()
        self.outdir_edit = QLineEdit(str(Path.cwd() / "salida"))
        out_btn = QPushButton("Carpeta…")
        out_btn.clicked.connect(self.pick_outdir)
        out_row.addWidget(self.outdir_edit, 1)
        out_row.addWidget(out_btn)
        form.addRow("Guardar en:", out_row)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        self.analyze_btn = QPushButton("Analizar")
        self.analyze_btn.clicked.connect(lambda: self.run_task(render=False))
        self.generate_btn = QPushButton("Generar corte")
        self.generate_btn.clicked.connect(lambda: self.run_task(render=True))
        self.play_btn = QPushButton("▶ Escuchar resultado")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self.play_result)
        for b in (self.analyze_btn, self.generate_btn, self.play_btn):
            buttons.addWidget(b)
        layout.addLayout(buttons)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage(
            "Listo. La detección vocal tarda ~1 min por canción en CPU.")

    # --------------------------------------------------------- eventos ---
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            self.set_song(Path(urls[0].toLocalFile()))

    def open_song(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "Abrir canción", "", AUDIO_FILTER)
        if name:
            self.set_song(Path(name))

    def pick_outdir(self):
        name = QFileDialog.getExistingDirectory(self, "Carpeta destino")
        if name:
            self.outdir_edit.setText(name)

    def set_song(self, path: Path):
        self.song = path
        self.song_label.setText(str(path))
        self.analysis = self.plan = None
        self.energy.set_data(None, None)
        self.log.setPlainText(f"Canción: {path.name}\nPulsa Analizar o Generar corte.")

    def play_result(self):
        if self.last_output and self.last_output.exists():
            QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(self.last_output.resolve())))

    # ----------------------------------------------------------- motor ---
    def _options(self):
        return dict(
            genre=self.genre_combo.currentData(),
            bpm_override=float(self.bpm_spin.value()) or None,
            vocal=self.vocal_check.isChecked(),
            vocal_lang=self.vocal_lang.currentData(),
        )

    def _do_work(self, render: bool):
        """Corre en hilo aparte; reutiliza el motor tal cual."""
        if self.song is None:
            raise ValueError("Primero abre una canción.")
        an = engine.analyze(self.song, **self._options())
        spec = self.segments_edit.text().strip()
        if spec:
            plan = engine.manual_plan(an, spec)
        else:
            plan = engine.plan_cut(an, target=float(self.target_spin.value()),
                                   keep_intro=self.keep_intro.isChecked())
        cross = self.crossfade_edit.text().strip()
        if cross:
            vals = [int(v) for v in cross.split(",")]
            plan.crossfade_ms = vals if len(vals) > 1 else vals[0]
            plan.log.append(f"Crossfade manual: {cross} ms")
        out = None
        if render:
            out = engine.render(
                an, plan,
                Path(self.outdir_edit.text()) / engine.suggested_name(an))
        return an, plan, out

    def run_task(self, render: bool):
        if self.song is None:
            QMessageBox.information(self, "PIU Cutter",
                                    "Primero abre una canción.")
            return
        self.analyze_btn.setEnabled(False)
        self.generate_btn.setEnabled(False)
        self.statusBar().showMessage(
            "Trabajando… (con voz puede tardar ~1 min)")
        self._thread = QThread(self)
        self._worker = Worker(lambda: self._do_work(render))
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.done.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    def _finish_ui(self):
        self.analyze_btn.setEnabled(True)
        self.generate_btn.setEnabled(True)

    def _on_done(self, result):
        an, plan, out = result
        self.analysis, self.plan = an, plan
        self.energy.set_data(an, plan)
        # Reflejar lo detectado en los controles editables
        idx = self.genre_combo.findData(an.genre)
        if idx >= 0 and self.genre_combo.currentData() is None:
            self.genre_combo.setCurrentIndex(idx)
        lines = an.log + plan.log
        if out is not None:
            self.last_output = out
            self.play_btn.setEnabled(True)
            lines.append(f"Guardado: {out}  (MP3 320 kbps CBR, 44.1 kHz estéreo)")
        self.log.setPlainText("\n".join(lines))
        self.statusBar().showMessage("Listo.")
        self._finish_ui()

    def _on_failed(self, message):
        self.log.setPlainText(f"Error: {message}")
        self.statusBar().showMessage("Hubo un error; revisa el registro.")
        self._finish_ui()


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    # Modo CLI del ejecutable empaquetado: piu-cutter --cli cancion.mp3 ...
    if len(argv) > 1 and argv[1] == "--cli":
        return engine.main(argv[2:])
    if len(argv) > 1 and argv[1] in ("-h", "--help"):
        print("PIU Cutter — uso: piu-cutter [cancion.mp3]  (interfaz gráfica)\n"
              "             piu-cutter --cli cancion.mp3 [opciones]  (terminal)\n"
              "Opciones de terminal: piu-cutter --cli --help")
        return 0
    app = QApplication(argv)
    window = MainWindow(argv[1] if len(argv) > 1 else None)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
