"""Aplicación local en vivo con Gradio: detección YOLOv8-face ONNX + EfficientNet-B0 (sin cv2)."""

from __future__ import annotations

import argparse
import inspect
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_COLAB_URL,
    DEFAULT_CROP_MARGIN,
    DEFAULT_DETECTOR_PATH,
    DEFAULT_NOMBRES_PRIVADOS_PATH,
    ETIQUETA_DESCONOCIDO,
)
from src.detector import DeteccionRostro, DetectorRostrosYOLO, recortar_rostro_con_margen
from src.reconocedor import ReconocedorPersonas, ResultadoClasificacion


def calcular_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-6
    return inter / union


def _cargar_fuente(tamano: int = 16) -> ImageFont.ImageFont:
    for nombre in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(nombre, tamano)
        except OSError:
            continue
    return ImageFont.load_default()


class MotorReconocimientoEnVivo:
    """Coordina detector ONNX, clasificador EfficientNet-B0, rastreo ligero por IoU y reloj real."""

    def __init__(
        self,
        ruta_detector: Path = DEFAULT_DETECTOR_PATH,
        ruta_checkpoint: Path = DEFAULT_CHECKPOINT_PATH,
        ruta_nombres: Optional[Path] = DEFAULT_NOMBRES_PRIVADOS_PATH,
        umbral_override: Optional[float] = None,
        usar_nombre_pila: bool = False,
        cada_n_cuadros: int = 1,
    ) -> None:
        self._lock = threading.Lock()
        self.ruta_detector = Path(ruta_detector)
        self.ruta_checkpoint = Path(ruta_checkpoint)
        self.ruta_nombres = Path(ruta_nombres) if ruta_nombres else None
        self.usar_nombre_pila = bool(usar_nombre_pila)
        self.cada_n_cuadros = max(1, int(cada_n_cuadros))

        self.detector: Optional[DetectorRostrosYOLO] = None
        self.error_detector: Optional[str] = None
        if self.ruta_detector.is_file():
            try:
                self.detector = DetectorRostrosYOLO(self.ruta_detector)
            except Exception as exc:
                self.error_detector = str(exc)
        else:
            self.error_detector = (
                f"Falta el detector ONNX en '{self.ruta_detector}'. "
                "Ejecuta `python scripts/descargar_detector.py`."
            )

        self.reconocedor: Optional[ReconocedorPersonas] = None
        self.estado_modelo = ""
        self.umbral_actual = float(umbral_override) if umbral_override is not None else 0.70

        self._contador_cuadros = 0
        self._etiquetas_activas: List[Tuple[Tuple[float, float, float, float], ResultadoClasificacion]] = []
        self._tiempos_cuadro: Deque[float] = deque(maxlen=30)
        self._tiempos_inferencia: Deque[float] = deque(maxlen=30)
        self._fuente = _cargar_fuente(16)

        if self.ruta_checkpoint.is_file():
            self.cargar_checkpoint(self.ruta_checkpoint, umbral_override=umbral_override)
        else:
            self.estado_modelo = (
                f"Checkpoint ausente. Coloca el archivo `.pt` exportado desde Colab en "
                f"`{self.ruta_checkpoint}` o impórtalo con «Cargar modelo / Iniciar cámara»."
            )

    def cargar_checkpoint(
        self,
        ruta: str | Path,
        umbral_override: Optional[float] = None,
    ) -> str:
        ruta_p = Path(ruta)
        with self._lock:
            rec = ReconocedorPersonas(
                ruta_checkpoint=ruta_p,
                ruta_nombres=self.ruta_nombres,
                umbral_override=umbral_override,
                usar_nombre_pila=self.usar_nombre_pila,
            )
            self.reconocedor = rec
            self.ruta_checkpoint = ruta_p
            self.umbral_actual = rec.umbral
            self._etiquetas_activas.clear()
            self.estado_modelo = (
                f"Modelo cargado correctamente: `{ruta_p.name}` | "
                f"Clases ({len(rec.classes)}): {', '.join(rec.mapa_nombres.get(c, c) for c in rec.classes)} | "
                f"Umbral Desconocido: {rec.umbral:.2f}"
            )
        return self.estado_modelo

    def actualizar_umbral(self, nuevo_umbral: float) -> str:
        with self._lock:
            self.umbral_actual = float(nuevo_umbral)
            if self.reconocedor is not None:
                self.reconocedor.actualizar_umbral(self.umbral_actual)
            self._etiquetas_activas.clear()
            return f"Umbral actualizado a {self.umbral_actual:.2f}"

    def _asociar_o_inferir(
        self,
        imagen_pil: Image.Image,
        detecciones: List[DeteccionRostro],
        margen: float,
    ) -> Tuple[List[Tuple[DeteccionRostro, Optional[ResultadoClasificacion]]], bool]:
        """Ejecuta clasificación en lote o reutiliza etiqueta por IoU si `cada_n_cuadros > 1`.

        Cuando un rostro sale del cuadro, no aparece en `detecciones` y su etiqueta previa se elimina.
        """
        if self.reconocedor is None or not detecciones:
            self._etiquetas_activas = []
            return [(d, None) for d in detecciones], False

        self._contador_cuadros += 1
        debe_inferir = (self._contador_cuadros % self.cada_n_cuadros == 1) or (
            self.cada_n_cuadros == 1
        ) or (not self._etiquetas_activas)

        resultados_ordenados: List[Optional[ResultadoClasificacion]] = [None] * len(detecciones)
        indices_a_inferir: List[int] = []
        recortes_a_inferir: List[Image.Image] = []

        if not debe_inferir:
            for idx, det in enumerate(detecciones):
                mejor_iou = 0.0
                mejor_res: Optional[ResultadoClasificacion] = None
                for caja_prev, res_prev in self._etiquetas_activas:
                    iou = calcular_iou(det.caja, caja_prev)
                    if iou > mejor_iou:
                        mejor_iou = iou
                        mejor_res = res_prev
                if mejor_iou >= 0.40 and mejor_res is not None:
                    resultados_ordenados[idx] = mejor_res
                else:
                    indices_a_inferir.append(idx)
        else:
            indices_a_inferir = list(range(len(detecciones)))

        for idx in indices_a_inferir:
            rec = recortar_rostro_con_margen(imagen_pil, detecciones[idx].caja, margen=margen)
            if rec is not None:
                recortes_a_inferir.append(rec)
            else:
                indices_a_inferir[indices_a_inferir.index(idx)] = -1

        indices_validos = [i for i in indices_a_inferir if i >= 0]
        hubo_inferencia = False
        if recortes_a_inferir:
            t_inf0 = time.perf_counter()
            preds = self.reconocedor.clasificar_lote(
                recortes_a_inferir, umbral_override=self.umbral_actual
            )
            self._tiempos_inferencia.append(time.perf_counter() - t_inf0)
            hubo_inferencia = True
            for idx, pred in zip(indices_validos, preds):
                resultados_ordenados[idx] = pred

        # Reconstruir etiquetas activas solo con los rostros presentes en este cuadro
        nuevas_activas: List[Tuple[Tuple[float, float, float, float], ResultadoClasificacion]] = []
        pares: List[Tuple[DeteccionRostro, Optional[ResultadoClasificacion]]] = []
        for det, res in zip(detecciones, resultados_ordenados):
            pares.append((det, res))
            if res is not None:
                nuevas_activas.append((det.caja, res))
        self._etiquetas_activas = nuevas_activas
        return pares, hubo_inferencia

    def procesar_cuadro(
        self,
        frame_np: Optional[np.ndarray],
        umbral_ui: Optional[float] = None,
    ) -> Tuple[Optional[np.ndarray], str]:
        """Procesa un fotograma RGB: captura -> detección -> recorte -> clasificación -> dibujo."""
        if frame_np is None:
            return None, "Esperando fotograma de la cámara (si está bloqueada, revisa permisos del navegador)."

        t_inicio = time.perf_counter()
        if umbral_ui is not None and abs(float(umbral_ui) - self.umbral_actual) > 1e-6:
            self.umbral_actual = float(umbral_ui)
            if self.reconocedor is not None:
                self.reconocedor.actualizar_umbral(self.umbral_actual)

        if frame_np.ndim == 3 and frame_np.shape[2] == 3 and frame_np.dtype == np.uint8:
            imagen_pil = Image.fromarray(frame_np)
        else:
            imagen_pil = Image.fromarray(frame_np).convert("RGB")
        dibujo = ImageDraw.Draw(imagen_pil)

        with self._lock:
            if self.detector is None:
                mensaje = self.error_detector or "Detector facial no disponible."
                dibujo.rectangle([8, 8, min(imagen_pil.width - 8, 620), 42], fill=(160, 30, 30))
                dibujo.text((14, 14), mensaje[:80], fill=(255, 255, 255), font=self._fuente)
                return np.asarray(imagen_pil), mensaje

            detecciones = self.detector.detectar(imagen_pil)
            margen = (
                self.reconocedor.crop_margin
                if self.reconocedor is not None
                else DEFAULT_CROP_MARGIN
            )
            pares, _ = self._asociar_o_inferir(imagen_pil, detecciones, margen=margen)

        for det, res in pares:
            x1, y1, x2, y2 = det.caja_int
            if res is None:
                color = (245, 165, 0)
                texto = f"Rostro ({det.confianza:.0%}) - Sin checkpoint"
            elif res.es_desconocido:
                color = (220, 45, 45)
                texto = f"{ETIQUETA_DESCONOCIDO} ({res.confianza:.0%})"
            else:
                color = (25, 175, 85)
                texto = f"{res.nombre_visible} ({res.confianza:.0%})"

            dibujo.rectangle([x1, y1, x2, y2], outline=color, width=3)
            tb = dibujo.textbbox((x1, max(0, y1 - 24)), texto, font=self._fuente)
            dibujo.rectangle(
                [tb[0] - 3, tb[1] - 2, tb[2] + 4, tb[3] + 2],
                fill=color,
            )
            dibujo.text((x1 + 1, max(0, y1 - 23)), texto, fill=(255, 255, 255), font=self._fuente)

        t_fin = time.perf_counter()
        self._tiempos_cuadro.append(t_fin - t_inicio)
        fps_mostrados = (
            len(self._tiempos_cuadro) / sum(self._tiempos_cuadro)
            if sum(self._tiempos_cuadro) > 0
            else 0.0
        )
        fps_inf = (
            len(self._tiempos_inferencia) / sum(self._tiempos_inferencia)
            if sum(self._tiempos_inferencia) > 0
            else 0.0
        )

        banner = f"FPS: {fps_mostrados:.1f} | Rostros: {len(pares)}"
        if self.reconocedor is None:
            banner += " | AVISO: Falta checkpoint (.pt)"
        if len(pares) == 0:
            banner += " | Sin rostros"
        dibujo.rectangle([8, 8, min(imagen_pil.width - 8, 520), 36], fill=(15, 23, 42))
        dibujo.text((14, 13), banner, fill=(255, 255, 255), font=self._fuente)

        estado_resumen = (
            f"FPS mostrados (reloj real): {fps_mostrados:.1f} | "
            f"Rostros en cuadro: {len(pares)} | "
            f"Umbral Desconocido: {self.umbral_actual:.2f}"
        )
        if self.cada_n_cuadros > 1 and fps_inf > 0:
            estado_resumen += f" | Frecuencia de inferencia (cada {self.cada_n_cuadros} cuadros): {fps_inf:.1f} inf/s"
        if self.reconocedor is None:
            estado_resumen += f"\n{self.estado_modelo}"
        return np.asarray(imagen_pil), estado_resumen


def construir_interfaz(
    motor: MotorReconocimientoEnVivo,
    colab_url: str = DEFAULT_COLAB_URL,
) -> gr.Blocks:
    """Construye la aplicación Gradio separando claramente Colab (entrenamiento) y app local."""

    def accion_cargar_modelo(archivo_subido: Any, ruta_texto: str) -> Tuple[str, float]:
        ruta_objetivo = Path(archivo_subido.name) if archivo_subido is not None else Path(ruta_texto.strip())
        if not str(ruta_objetivo):
            return "Indica la ruta del checkpoint `.pt` o súbelo primero.", motor.umbral_actual
        if not ruta_objetivo.is_file():
            return (
                f"No se encontró el checkpoint en `{ruta_objetivo}`. "
                f"Entrena el modelo en Colab, descarga el `.pt` y colócalo en `{motor.ruta_checkpoint}`.",
                motor.umbral_actual,
            )
        try:
            msg = motor.cargar_checkpoint(ruta_objetivo, umbral_override=None)
            return msg, motor.umbral_actual
        except Exception as exc:
            return f"Error al validar o cargar el checkpoint `{ruta_objetivo}`: {exc}", motor.umbral_actual

    with gr.Blocks(title="Reconocimiento de Personas en Vivo — PUCE Ambato") as demo:
        gr.Markdown(
            f"""
            # Sistema Académico de Reconocimiento de Personas en Vivo
            **Equipo:** Carlos Parreño y Nancy Chango (Séptimo A — PUCE Sede Ambato) | **Docente:** Ing. Alex Mora Parra, Mgtr.

            **Flujo de trabajo:**
            1. **Entrenamiento en Google Colab (GPU):** se ejecuta en `notebooks/entrenamiento.ipynb` con salidas visibles.
            2. **Importación del checkpoint:** descarga el archivo `.pt` exportado por Colab y colócalo en `{motor.ruta_checkpoint}` (o cárgalo aquí).
            3. **Inferencia en vivo (CPU local):** captura → detección YOLOv8n-face ONNX → recorte con margen → EfficientNet-B0 en lote → umbral de «Desconocido».
            """
        )

        with gr.Row():
            btn_colab = gr.Button("Entrenar modelo en Colab", variant="secondary", link=colab_url)
            estado_txt = gr.Textbox(
                label="Estado del modelo y advertencias",
                value=motor.estado_modelo,
                interactive=False,
                lines=2,
                scale=3,
            )

        with gr.Accordion("Cargar modelo / Configurar umbral", open=(motor.reconocedor is None)):
            with gr.Row():
                archivo_ckpt = gr.File(
                    label="Importar checkpoint `.pt` descargado de Colab",
                    file_types=[".pt", ".pth"],
                )
                ruta_ckpt_tb = gr.Textbox(
                    label="O ruta local del checkpoint `.pt`",
                    value=str(motor.ruta_checkpoint),
                )
                slider_umbral = gr.Slider(
                    minimum=0.20,
                    maximum=0.98,
                    value=motor.umbral_actual,
                    step=0.01,
                    label="Umbral de «Desconocido»",
                )
            btn_cargar = gr.Button("Cargar modelo / Iniciar cámara", variant="primary")
            btn_cargar.click(
                fn=accion_cargar_modelo,
                inputs=[archivo_ckpt, ruta_ckpt_tb],
                outputs=[estado_txt, slider_umbral],
            )
            slider_umbral.change(
                fn=motor.actualizar_umbral,
                inputs=[slider_umbral],
                outputs=[estado_txt],
            )

        with gr.Tabs():
            with gr.Tab("Cámara en vivo"):
                gr.Markdown(
                    "Permite el acceso a la cámara en el navegador y presiona grabar/iniciar. "
                    "Si no hay cámara conectada o el navegador niega el permiso, usa la pestaña **Prueba sin cámara (imagen)**."
                )
                with gr.Row():
                    cam_in = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="numpy",
                        label="Entrada de cámara local",
                    )
                    cam_out = gr.Image(
                        type="numpy",
                        label="Salida en vivo (cajas, identidad/Desconocido, confianza y FPS)",
                    )
                metricas_vivo = gr.Textbox(label="Telemetría en tiempo real", interactive=False)

                kwargs_stream: Dict[str, Any] = {
                    "fn": motor.procesar_cuadro,
                    "inputs": [cam_in, slider_umbral],
                    "outputs": [cam_out, metricas_vivo],
                }
                sig = inspect.signature(cam_in.stream)
                if "stream_every" in sig.parameters:
                    kwargs_stream["stream_every"] = 0.04
                cam_in.stream(**kwargs_stream)

            with gr.Tab("Prueba sin cámara (imagen)"):
                with gr.Row():
                    img_in = gr.Image(
                        sources=["upload"],
                        type="numpy",
                        label="Sube una imagen con 0, 1 o varios rostros",
                    )
                    img_out = gr.Image(type="numpy", label="Resultado anotado")
                metricas_img = gr.Textbox(label="Detalle de detección e inferencia", interactive=False)
                btn_probar_img = gr.Button("Analizar imagen", variant="primary")
                btn_probar_img.click(
                    fn=motor.procesar_cuadro,
                    inputs=[img_in, slider_umbral],
                    outputs=[img_out, metricas_img],
                )

    return demo


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aplicación en vivo Gradio para reconocimiento facial sin cv2."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR_PATH)
    parser.add_argument("--nombres", type=Path, default=DEFAULT_NOMBRES_PRIVADOS_PATH)
    parser.add_argument("--umbral", type=float, default=None)
    parser.add_argument("--usar-nombre-pila", action="store_true")
    parser.add_argument("--cada-n-cuadros", type=int, default=1)
    parser.add_argument("--colab-url", type=str, default=DEFAULT_COLAB_URL)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--puerto", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    motor = MotorReconocimientoEnVivo(
        ruta_detector=args.detector,
        ruta_checkpoint=args.checkpoint,
        ruta_nombres=args.nombres,
        umbral_override=args.umbral,
        usar_nombre_pila=args.usar_nombre_pila,
        cada_n_cuadros=args.cada_n_cuadros,
    )
    demo = construir_interfaz(motor, colab_url=args.colab_url)
    demo.queue().launch(
        server_name=args.host,
        server_port=args.puerto,
        share=args.share,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
