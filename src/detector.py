"""Detector de rostros YOLOv8-face en ONNX Runtime sin dependencias de OpenCV."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.config import DEFAULT_CROP_MARGIN, DEFAULT_DETECTOR_PATH

DETECTOR_METADATA: Dict[str, Any] = {
    "nombre": "YOLOv8n-face (WIDERFace, export ONNX)",
    "version": "yolov8n-face-lindevs (opset ONNX)",
    "fuente_primaria": "https://github.com/lindevs/yolov8-face/releases/latest/download/yolov8n-face-lindevs.onnx",
    "fuente_respaldo": "https://huggingface.co/deepghs/yolo-face/resolve/main/yolov8n-face/model.onnx",
    "repositorio_origen": "https://github.com/lindevs/yolov8-face",
    "licencia": "AGPL-3.0",
    "dataset_preentrenamiento": "WIDERFace (clase única: face)",
    "formato_entrada_esperado": "float32 NCHW [1, 3, H, W] RGB en [0.0, 1.0] con letterbox (114, 114, 114)",
    "formato_salida_esperado": "float32 [1, 5, N] o [1, N, 5]: [cx, cy, w, h, conf_rostro] en escala letterbox",
}


@dataclass(frozen=True)
class DeteccionRostro:
    """Representa un rostro detectado en coordenadas de la imagen original."""

    caja: Tuple[float, float, float, float]  # (x1, y1, x2, y2) en píxeles
    confianza: float

    @property
    def caja_int(self) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.caja
        return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))


def calcular_sha256(ruta: Path) -> str:
    """Calcula el digest SHA-256 de un archivo binario."""
    h = hashlib.sha256()
    with ruta.open("rb") as fh:
        for bloque in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(bloque)
    return h.hexdigest()


def letterbox_rgb(
    imagen_pil: Image.Image,
    tamano_destino: int = 640,
    color_relleno: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, float, float]:
    """Redimensiona manteniendo proporción y rellena simétricamente a cuadrado.

    Retorna:
        tensor_nchw: np.ndarray float32 [1, 3, tamano_destino, tamano_destino] en [0, 1].
        escala: factor de escala aplicado al ancho y alto originales.
        pad_x: desplazamiento horizontal izquierdo del relleno en píxeles de destino.
        pad_y: desplazamiento vertical superior del relleno en píxeles de destino.
    """
    img_rgb = imagen_pil if imagen_pil.mode == "RGB" else imagen_pil.convert("RGB")
    orig_w, orig_h = img_rgb.size
    escala = min(tamano_destino / max(1, orig_w), tamano_destino / max(1, orig_h))
    nuevo_w = max(1, int(round(orig_w * escala)))
    nuevo_h = max(1, int(round(orig_h * escala)))

    if (nuevo_w, nuevo_h) != (orig_w, orig_h):
        redim = img_rgb.resize((nuevo_w, nuevo_h), Image.Resampling.BILINEAR)
    else:
        redim = img_rgb

    pad_w = tamano_destino - nuevo_w
    pad_h = tamano_destino - nuevo_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2

    lienzo = Image.new("RGB", (tamano_destino, tamano_destino), color_relleno)
    lienzo.paste(redim, (pad_left, pad_top))

    arr = np.asarray(lienzo, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(tensor, dtype=np.float32), escala, float(pad_left), float(pad_top)


def nms_numpy(cajas: np.ndarray, puntajes: np.ndarray, umbral_iou: float = 0.45) -> List[int]:
    """Supresión de no-máximos (NMS) vectorizada en NumPy para cajas [x1, y1, x2, y2]."""
    if len(cajas) == 0:
        return []
    x1 = cajas[:, 0]
    y1 = cajas[:, 1]
    x2 = cajas[:, 2]
    y2 = cajas[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    orden = puntajes.argsort()[::-1]

    seleccionados: List[int] = []
    while orden.size > 0:
        i = int(orden[0])
        seleccionados.append(i)
        if orden.size == 1:
            break
        resto = orden[1:]
        xx1 = np.maximum(x1[i], x1[resto])
        yy1 = np.maximum(y1[i], y1[resto])
        xx2 = np.minimum(x2[i], x2[resto])
        yy2 = np.minimum(y2[i], y2[resto])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[resto] - inter + 1e-6
        iou = inter / union
        orden = resto[iou <= umbral_iou]
    return seleccionados


def recortar_rostro_con_margen(
    imagen_pil: Image.Image,
    caja: Tuple[float, float, float, float],
    margen: float = DEFAULT_CROP_MARGIN,
    tamano_guardado: Optional[int] = None,
) -> Optional[Image.Image]:
    """Recorta un rostro usando ventana cuadrada expandida y respeta los bordes sin deformar.

    Args:
        imagen_pil: Imagen fuente en cualquier modo (se convierte a RGB).
        caja: Coordenadas (x1, y1, x2, y2) en píxeles de `imagen_pil`.
        margen: Proporción adicional alrededor de cada lado de la ventana cuadrada.
        tamano_guardado: Si se indica (p. ej. 256), escala el lado menor proporcionalmente.
    """
    img_rgb = imagen_pil if imagen_pil.mode == "RGB" else imagen_pil.convert("RGB")
    img_w, img_h = img_rgb.size
    x1, y1, x2, y2 = caja
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    lado = max(bw, bh) * (1.0 + 2.0 * max(0.0, margen))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    rx1 = max(0, int(round(cx - lado * 0.5)))
    ry1 = max(0, int(round(cy - lado * 0.5)))
    rx2 = min(img_w, int(round(cx + lado * 0.5)))
    ry2 = min(img_h, int(round(cy + lado * 0.5)))

    if rx2 - rx1 < 8 or ry2 - ry1 < 8:
        return None

    recorte = img_rgb.crop((rx1, ry1, rx2, ry2))
    if tamano_guardado is not None and tamano_guardado > 0:
        rw, rh = recorte.size
        escala = tamano_guardado / float(min(rw, rh))
        nuevo_w = max(1, int(round(rw * escala)))
        nuevo_h = max(1, int(round(rh * escala)))
        if (nuevo_w, nuevo_h) != (rw, rh):
            recorte = recorte.resize((nuevo_w, nuevo_h), Image.Resampling.BILINEAR)
    return recorte


class DetectorRostrosYOLO:
    """Wrapper de inferencia ONNX Runtime para detección facial con YOLOv8-face."""

    def __init__(
        self,
        ruta_modelo: str | Path = DEFAULT_DETECTOR_PATH,
        umbral_conf: float = 0.45,
        umbral_iou: float = 0.45,
        tamano_entrada: int = 640,
        num_threads: Optional[int] = None,
    ) -> None:
        self.ruta_modelo = Path(ruta_modelo)
        if not self.ruta_modelo.is_file():
            raise FileNotFoundError(
                f"No se encontró el peso ONNX del detector facial en '{self.ruta_modelo}'. "
                "Ejecuta primero `python scripts/descargar_detector.py`."
            )
        self.umbral_conf = float(umbral_conf)
        self.umbral_iou = float(umbral_iou)

        n_hilos = (
            max(1, int(num_threads))
            if num_threads is not None
            else min(6, max(1, (os.cpu_count() or 4) - 2))
        )
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = n_hilos
        opciones.inter_op_num_threads = 1
        opciones.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opciones.add_session_config_entry("session.inter_op.allow_spinning", "0")
        opciones.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.ruta_modelo),
            sess_options=opciones,
            providers=["CPUExecutionProvider"],
        )

        entrada = self.session.get_inputs()[0]
        salida = self.session.get_outputs()[0]
        self.input_name = entrada.name
        self.output_name = salida.name
        self.input_shape = entrada.shape
        self.output_shape = salida.shape

        # Si el modelo exportado fija alto y ancho estáticos, respetamos ese tamaño
        h_dim = entrada.shape[2] if len(entrada.shape) >= 4 else None
        w_dim = entrada.shape[3] if len(entrada.shape) >= 4 else None
        if isinstance(h_dim, int) and isinstance(w_dim, int) and h_dim == w_dim and h_dim > 0:
            self.tamano_entrada = int(h_dim)
            self.es_dinamico = False
        else:
            self.tamano_entrada = int(tamano_entrada)
            self.es_dinamico = True

        self.sha256 = calcular_sha256(self.ruta_modelo)

    def metadata_contrato(self) -> Dict[str, Any]:
        """Devuelve un resumen auditable del contrato ONNX real cargado."""
        return {
            **DETECTOR_METADATA,
            "ruta_local": str(self.ruta_modelo),
            "sha256": self.sha256,
            "tamano_bytes": self.ruta_modelo.stat().st_size,
            "input_name": self.input_name,
            "input_shape": list(self.input_shape),
            "output_name": self.output_name,
            "output_shape": list(self.output_shape),
            "tamano_entrada_usado": self.tamano_entrada,
            "entrada_dinamica": self.es_dinamico,
            "umbral_conf": self.umbral_conf,
            "umbral_iou": self.umbral_iou,
        }

    def _decodificar_salida(
        self,
        salida: np.ndarray,
        orig_w: int,
        orig_h: int,
        escala: float,
        pad_x: float,
        pad_y: float,
        umbral_conf: float,
        umbral_iou: float,
    ) -> List[DeteccionRostro]:
        pred = np.asarray(salida)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim != 2:
            raise ValueError(f"Forma de salida inesperada del detector YOLO ONNX: {salida.shape}")

        # Normalizar a [N_anchors, C] donde C >= 5 (cx, cy, w, h, conf, ...)
        if pred.shape[0] <= 64 and pred.shape[1] > pred.shape[0]:
            pred = pred.T

        if pred.shape[1] < 5:
            raise ValueError(f"Se esperaban al menos 5 atributos por detección, recibido {pred.shape}")

        confs = pred[:, 4] if pred.shape[1] == 5 else np.max(pred[:, 4:], axis=1)
        # Algunos exports mantienen coords normalizadas [0, 1] y otros en píxeles [0, tamano_entrada]
        mascara = confs >= umbral_conf
        if not np.any(mascara):
            return []

        filtradas = pred[mascara]
        puntajes = confs[mascara].astype(np.float32)

        cx = filtradas[:, 0].astype(np.float32)
        cy = filtradas[:, 1].astype(np.float32)
        bw = filtradas[:, 2].astype(np.float32)
        bh = filtradas[:, 3].astype(np.float32)

        if float(np.max(bw)) <= 1.5 and float(np.max(cx)) <= 1.5:
            cx *= self.tamano_entrada
            cy *= self.tamano_entrada
            bw *= self.tamano_entrada
            bh *= self.tamano_entrada

        x1 = (cx - 0.5 * bw - pad_x) / escala
        y1 = (cy - 0.5 * bh - pad_y) / escala
        x2 = (cx + 0.5 * bw - pad_x) / escala
        y2 = (cy + 0.5 * bh - pad_y) / escala

        x1 = np.clip(x1, 0.0, float(orig_w))
        y1 = np.clip(y1, 0.0, float(orig_h))
        x2 = np.clip(x2, 0.0, float(orig_w))
        y2 = np.clip(y2, 0.0, float(orig_h))

        validas = (x2 - x1 >= 4.0) & (y2 - y1 >= 4.0)
        if not np.any(validas):
            return []

        cajas = np.stack([x1[validas], y1[validas], x2[validas], y2[validas]], axis=1)
        puntajes = puntajes[validas]

        indices = nms_numpy(cajas, puntajes, umbral_iou=umbral_iou)
        detecciones = [
            DeteccionRostro(
                caja=(
                    float(cajas[idx, 0]),
                    float(cajas[idx, 1]),
                    float(cajas[idx, 2]),
                    float(cajas[idx, 3]),
                ),
                confianza=float(puntajes[idx]),
            )
            for idx in indices
        ]
        detecciones.sort(key=lambda d: d.confianza, reverse=True)
        return detecciones

    def detectar(
        self,
        imagen_pil: Image.Image,
        umbral_conf: Optional[float] = None,
        umbral_iou: Optional[float] = None,
    ) -> List[DeteccionRostro]:
        """Detecta todos los rostros en `imagen_pil` y devuelve cajas en píxeles originales."""
        img_rgb = imagen_pil if imagen_pil.mode == "RGB" else imagen_pil.convert("RGB")
        orig_w, orig_h = img_rgb.size
        tensor, escala, pad_x, pad_y = letterbox_rgb(img_rgb, self.tamano_entrada)
        salidas = self.session.run([self.output_name], {self.input_name: tensor})
        return self._decodificar_salida(
            salidas[0],
            orig_w=orig_w,
            orig_h=orig_h,
            escala=escala,
            pad_x=pad_x,
            pad_y=pad_y,
            umbral_conf=self.umbral_conf if umbral_conf is None else float(umbral_conf),
            umbral_iou=self.umbral_iou if umbral_iou is None else float(umbral_iou),
        )

    def detectar_y_recortar(
        self,
        imagen_pil: Image.Image,
        margen: float = DEFAULT_CROP_MARGIN,
        tamano_guardado: Optional[int] = None,
        umbral_conf: Optional[float] = None,
    ) -> List[Tuple[DeteccionRostro, Image.Image]]:
        """Detecta rostros y devuelve pares (DeteccionRostro, recorte_pil) usando el mismo criterio."""
        resultados: List[Tuple[DeteccionRostro, Image.Image]] = []
        for det in self.detectar(imagen_pil, umbral_conf=umbral_conf):
            recorte = recortar_rostro_con_margen(
                imagen_pil,
                det.caja,
                margen=margen,
                tamano_guardado=tamano_guardado,
            )
            if recorte is not None:
                resultados.append((det, recorte))
        return resultados

    def guardar_metadata_verificada(self, ruta_salida: Path) -> None:
        ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        with ruta_salida.open("w", encoding="utf-8") as fh:
            json.dump(self.metadata_contrato(), fh, indent=2, ensure_ascii=False)
