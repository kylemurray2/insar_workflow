#!/usr/bin/env python3
"""
QGIS click-to-plot tool for OPERA DISP stack time series.

This wrapper is designed for stock QGIS Python (which may not have xarray/pandas).
It calls the external extractor script with your conda/env python, then pops up the PNG.

Run inside QGIS Python Console:
exec(open("/d/loma/src/workflows/disp_opera/qgis_click_timeseries_tool.py").read())
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QPixmap
from qgis.PyQt.QtWidgets import QDialog, QLabel, QTextEdit, QVBoxLayout
from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsProject
from qgis.gui import QgsMapToolEmitPoint


# ---------------------- User settings ----------------------
PYTHON_EXE = "/home/km/Software/miniforge3/envs/isce/bin/python3"
EXTRACTOR_SCRIPT = "/d/loma/src/workflows/disp_opera/qgis_point_timeseries.py"
STACK_ZARR_PATH = "/d/loma/data/temp/opera_disp/asc_35/20160729_20251221/F09157_F11115/stack_35.zarr"
MODEL_PARAMS_PATH = "/d/loma/results/outputs/disp_opera/asc_35/20160729_20251221/F09157_F11115/model_params_35.nc"
STACK_CRS = "EPSG:32610"
EXPORT_DIR = "/d/loma/results/outputs/disp_opera/asc_35/20160729_20251221/F09157_F11115/time_series/qgis_clicks"
# -----------------------------------------------------------


def _ensure_paths():
    if not Path(PYTHON_EXE).exists():
        raise FileNotFoundError(f"PYTHON_EXE not found: {PYTHON_EXE}")
    if not Path(EXTRACTOR_SCRIPT).exists():
        raise FileNotFoundError(f"EXTRACTOR_SCRIPT not found: {EXTRACTOR_SCRIPT}")
    if not Path(STACK_ZARR_PATH).exists():
        raise FileNotFoundError(f"STACK_ZARR_PATH not found: {STACK_ZARR_PATH}")
    Path(EXPORT_DIR).mkdir(parents=True, exist_ok=True)


class DispTsClickTool(QgsMapToolEmitPoint):
    def __init__(self, canvas):
        super().__init__(canvas)
        self.canvas = canvas
        self.idx = 0
        self.dialogs = []
        self.to_wgs84 = QgsCoordinateTransform(
            self.canvas.mapSettings().destinationCrs(),
            QgsCoordinateReferenceSystem("EPSG:4326"),
            QgsProject.instance(),
        )

    def _popup_result(self, lon: float, lat: float, png_path: Path, csv_path: Path, stdout: str):
        dlg = QDialog()
        dlg.setWindowTitle(f"Time series @ lon={lon:.5f}, lat={lat:.5f}")
        layout = QVBoxLayout(dlg)

        img = QLabel()
        pix = QPixmap(str(png_path))
        if not pix.isNull():
            img.setPixmap(pix.scaledToWidth(1000, Qt.TransformationMode.SmoothTransformation))
        else:
            img.setText(f"Could not load PNG: {png_path}")
        layout.addWidget(img)

        txt = QTextEdit()
        txt.setReadOnly(True)
        txt.setPlainText(f"CSV: {csv_path}\nPNG: {png_path}\n\n{stdout}".strip())
        txt.setMinimumHeight(120)
        layout.addWidget(txt)

        dlg.resize(1040, 760)
        dlg.show()
        self.dialogs.append(dlg)

    def canvasReleaseEvent(self, event):
        map_pt = self.toMapCoordinates(event.pos())
        pt_wgs84 = self.to_wgs84.transform(map_pt)
        lon = float(pt_wgs84.x())
        lat = float(pt_wgs84.y())

        idx_str = f"{self.idx:04d}"
        csv_path = Path(EXPORT_DIR) / f"qgis_click_{idx_str}.csv"
        png_path = Path(EXPORT_DIR) / f"qgis_click_{idx_str}.png"

        cmd = [
            PYTHON_EXE,
            EXTRACTOR_SCRIPT,
            "--stack-zarr",
            STACK_ZARR_PATH,
            "--lon",
            str(lon),
            "--lat",
            str(lat),
            "--output-csv",
            str(csv_path),
            "--output-png",
            str(png_path),
            "--stack-crs",
            STACK_CRS,
        ]
        if MODEL_PARAMS_PATH:
            cmd.extend(["--model-params", MODEL_PARAMS_PATH])
        else:
            cmd.extend(["--model-params", ""])

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            iface.messageBar().pushCritical(
                "QGIS click TS",
                f"Extraction failed for lon={lon:.5f}, lat={lat:.5f}. See Python console.",
            )
            print("[qgis-click-ts] command failed:")
            print(" ".join(cmd))
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            return

        print(proc.stdout.strip())
        self._popup_result(lon, lat, png_path, csv_path, proc.stdout)
        self.idx += 1


def activate_tool():
    _ensure_paths()
    tool = DispTsClickTool(iface.mapCanvas())
    iface.mapCanvas().setMapTool(tool)
    print("[qgis-click-ts] Active. Click map pixels to run extractor + popup plot.")
    return tool


QGIS_CLICK_TS_TOOL = activate_tool()
