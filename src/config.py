"""Configuración centralizada, constantes compartidas y mapeo de identidades."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent

# Parámetros de preprocesamiento compartidos (ImageNet-1K / EfficientNet-B0)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
RESIZE_SIZE = 256
STORAGE_SIZE = 256
DEFAULT_CROP_MARGIN = 0.20

ETIQUETA_DESCONOCIDO = "Desconocido"
MIN_CLASES_REQUERIDAS = 4
MIN_IMAGENES_POR_PERSONA = 80
MIN_DESCONOCIDOS = 30

# Rutas por defecto (configurables mediante argumentos o variables de entorno)
DEFAULT_DETECTOR_PATH = Path(
    os.environ.get(
        "RECONOCIMIENTO_DETECTOR_PATH",
        str(ROOT_DIR / "models" / "detector" / "yolov8n-face.onnx"),
    )
)
DEFAULT_CHECKPOINT_PATH = Path(
    os.environ.get(
        "RECONOCIMIENTO_CHECKPOINT_PATH",
        str(ROOT_DIR / "models" / "privado" / "reconocedor_efficientnet_b0.pt"),
    )
)
DEFAULT_NOMBRES_PRIVADOS_PATH = Path(
    os.environ.get(
        "RECONOCIMIENTO_NOMBRES_PATH",
        str(ROOT_DIR / "config" / "nombres_privados.json"),
    )
)
DEFAULT_NOMBRES_EJEMPLO_PATH = ROOT_DIR / "config" / "nombres_ejemplo.json"

DEFAULT_COLAB_URL = os.environ.get(
    "RECONOCIMIENTO_COLAB_URL",
    "https://colab.research.google.com/",
)

# Clases previstas en el proyecto
CLASES_PREVISTAS = {
    "persona_01": "Carlos Parreño",
    "persona_02": "Nancy Chango",
    "persona_03": "Ana Paula",
    "persona_04": "Romel Quintuña",
}


def cargar_mapa_nombres(
    ruta_nombres: str | Path | None = None,
    clases: list[str] | None = None,
) -> Dict[str, str]:
    """Carga el mapa de nombres visibles desde JSON privado o de ejemplo.

    Si no existe ningún archivo de mapeo, retorna un diccionario identidad con los IDs.
    """
    candidatos = []
    if ruta_nombres is not None:
        candidatos.append(Path(ruta_nombres))
    candidatos.append(DEFAULT_NOMBRES_PRIVADOS_PATH)
    candidatos.append(DEFAULT_NOMBRES_EJEMPLO_PATH)

    mapa: Dict[str, str] = {}
    for candidato in candidatos:
        if candidato.is_file():
            with candidato.open("r", encoding="utf-8") as fh:
                datos = json.load(fh)
            if isinstance(datos, dict):
                mapa = {str(k): str(v) for k, v in datos.items()}
                break

    if clases:
        for cid in clases:
            mapa.setdefault(cid, cid)
    return mapa


def resolver_nombre_visible(
    id_clase: str,
    mapa_nombres: Dict[str, str] | None = None,
    usar_nombre_pila: bool = False,
) -> str:
    """Devuelve el nombre visible evitando ambigüedades entre personas homónimas."""
    if id_clase == ETIQUETA_DESCONOCIDO:
        return ETIQUETA_DESCONOCIDO
    if not mapa_nombres:
        return id_clase
    nombre_completo = mapa_nombres.get(id_clase, id_clase)
    if not usar_nombre_pila:
        return nombre_completo
    primer_nombre = nombre_completo.split()[0] if nombre_completo.strip() else id_clase
    conteo_homonimos = sum(
        1
        for v in mapa_nombres.values()
        if v.strip() and v.split()[0].lower() == primer_nombre.lower()
    )
    if conteo_homonimos > 1:
        return nombre_completo
    return primer_nombre
