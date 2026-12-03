"""Clasificador EfficientNet-B0 compartido, preprocesamiento determinista y rechazo de desconocidos."""

from __future__ import annotations

import copy
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torchvision import models

from src.config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CROP_MARGIN,
    ETIQUETA_DESCONOCIDO,
    IMG_SIZE,
    MEAN,
    RESIZE_SIZE,
    STD,
    cargar_mapa_nombres,
    resolver_nombre_visible,
)


CLAVES_CHECKPOINT_REQUERIDAS = {
    "state_dict",
    "arch",
    "classes",
    "img_size",
    "resize_size",
    "mean",
    "std",
    "threshold_unknown",
    "crop_margin",
    "detector_version",
}


class AnadirRuidoGaussiano:
    """Aumentación experimental controlada para la variante A/B 4."""

    def __init__(self, std: float = 0.03) -> None:
        self.std = float(std)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0.0:
            return tensor
        return (tensor + torch.randn_like(tensor) * self.std).clamp(0.0, 1.0)


def _asegurar_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB") if img.mode != "RGB" else img


class CentroFraccion:
    """Conserva la fracción central cuadrada de un recorte facial (quita fondo/hombros)."""

    def __init__(self, frac: float) -> None:
        self.frac = float(frac)

    def __call__(self, im: Image.Image) -> Image.Image:
        if self.frac >= 0.999:
            return im
        w, h = im.size
        lado = int(round(min(w, h) * self.frac))
        x1, y1 = (w - lado) // 2, (h - lado) // 2
        return im.crop((x1, y1, x1 + lado, y1 + lado))


def construir_transformaciones(
    img_size: int = IMG_SIZE,
    resize_size: int = RESIZE_SIZE,
    mean: Sequence[float] = MEAN,
    std: Sequence[float] = STD,
    augment: bool = False,
    ruido_std: float = 0.0,
    face_crop_frac: float = 1.0,
) -> Tuple[T.Compose, T.Compose]:
    """Devuelve (transform_train, transform_eval).

    `transform_eval` es estrictamente determinista y se comparte entre validación, prueba y app en vivo.
    Si `face_crop_frac < 1` (checkpoints de la iteración 2) usa recorte facial central + Resize((img, img));
    si es 1.0 conserva el pipeline clásico Resize(resize_size) + CenterCrop(img_size).
    """
    if face_crop_frac < 0.999:
        evaluacion = T.Compose(
            [
                T.Lambda(_asegurar_rgb),
                CentroFraccion(face_crop_frac),
                T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(),
                T.Normalize(mean=list(mean), std=list(std)),
            ]
        )
        return evaluacion, evaluacion
    evaluacion = T.Compose(
        [
            T.Lambda(_asegurar_rgb),
            T.Resize(resize_size, interpolation=T.InterpolationMode.BILINEAR),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    if not augment:
        return evaluacion, evaluacion

    pasos_train: List[Any] = [
        T.Lambda(_asegurar_rgb),
        T.Resize(resize_size, interpolation=T.InterpolationMode.BILINEAR),
        T.RandomResizedCrop(
            img_size,
            scale=(0.85, 1.0),
            ratio=(0.95, 1.05),
            interpolation=T.InterpolationMode.BILINEAR,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10, interpolation=T.InterpolationMode.BILINEAR),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        T.ToTensor(),
    ]
    if ruido_std > 0.0:
        pasos_train.append(AnadirRuidoGaussiano(std=ruido_std))
    pasos_train.append(T.Normalize(mean=list(mean), std=list(std)))
    return T.Compose(pasos_train), evaluacion


def construir_modelo_efficientnet(
    num_clases: int,
    pretrained: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    """Instancia `efficientnet_b0` reemplazando la cabeza final por `num_clases` salidas."""
    pesos = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=pesos)
    in_features = model.classifier[-1].in_features
    capas: List[nn.Module] = []
    if dropout and dropout > 0.0:
        capas.append(nn.Dropout(p=float(dropout)))
    capas.append(nn.Linear(in_features, num_clases))
    model.classifier = nn.Sequential(*capas)
    return model


def validar_checkpoint(ckpt: Any) -> Dict[str, Any]:
    """Verifica el contrato exportado desde el notebook antes de activar la inferencia."""
    if not isinstance(ckpt, dict):
        raise ValueError("El checkpoint debe ser un diccionario serializado con `torch.save`.")
    faltantes = CLAVES_CHECKPOINT_REQUERIDAS - set(ckpt.keys())
    if faltantes:
        raise ValueError(
            f"El checkpoint no cumple el contrato esperado; faltan claves: {sorted(faltantes)}"
        )
    if ckpt["arch"] != "efficientnet_b0":
        raise ValueError(
            f"Arquitectura no soportada en producción: '{ckpt['arch']}' (se esperaba 'efficientnet_b0')."
        )
    clases = list(ckpt["classes"])
    if len(clases) < 2:
        raise ValueError("El checkpoint debe contener al menos 2 clases registradas.")
    return ckpt


@dataclass(frozen=True)
class ResultadoClasificacion:
    id_clase: str
    nombre_visible: str
    confianza: float
    es_desconocido: bool
    probabilidades: Dict[str, float]


class ReconocedorPersonas:
    """Carga un checkpoint entrenado en Colab y clasifica lotes de recortes faciales."""

    def __init__(
        self,
        ruta_checkpoint: str | Path = DEFAULT_CHECKPOINT_PATH,
        ruta_nombres: Optional[str | Path] = None,
        umbral_override: Optional[float] = None,
        usar_nombre_pila: bool = False,
        device: Optional[str] = None,
    ) -> None:
        self.ruta_checkpoint = Path(ruta_checkpoint)
        if not self.ruta_checkpoint.is_file():
            raise FileNotFoundError(
                f"No se encontró el checkpoint del clasificador en '{self.ruta_checkpoint}'."
            )

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt_raw = torch.load(self.ruta_checkpoint, map_location=self.device, weights_only=False)
        self.ckpt = validar_checkpoint(ckpt_raw)

        self.classes: List[str] = list(self.ckpt["classes"])
        self.img_size = int(self.ckpt["img_size"])
        self.resize_size = int(self.ckpt["resize_size"])
        self.face_crop_frac = float(self.ckpt.get("face_crop_frac", 1.0))
        self.mean = list(self.ckpt["mean"])
        self.std = list(self.ckpt["std"])
        self.dropout = float(self.ckpt.get("dropout", 0.2))
        self.crop_margin = float(self.ckpt.get("crop_margin", DEFAULT_CROP_MARGIN))
        self.detector_version = str(self.ckpt.get("detector_version", "desconocida"))
        self.umbral = (
            float(umbral_override)
            if umbral_override is not None
            else float(self.ckpt["threshold_unknown"])
        )
        self.usar_nombre_pila = bool(usar_nombre_pila)
        self.mapa_nombres = cargar_mapa_nombres(ruta_nombres, clases=self.classes)

        self.model = construir_modelo_efficientnet(
            num_clases=len(self.classes),
            pretrained=False,
            dropout=self.dropout,
        ).to(self.device)
        self.model.load_state_dict(self.ckpt["state_dict"])
        self.model.eval()

        self._usar_channels_last = self.device.type == "cpu"
        if self._usar_channels_last:
            torch.set_num_threads(min(6, max(1, (os.cpu_count() or 4) - 2)))
            self.model = self.model.to(memory_format=torch.channels_last)
            try:
                ejemplo_cl = torch.zeros(
                    1, 3, self.img_size, self.img_size, device=self.device
                ).to(memory_format=torch.channels_last)
                with warnings.catch_warnings(), torch.inference_mode():
                    warnings.simplefilter("ignore", FutureWarning)
                    self._modelo_inferencia = torch.jit.freeze(
                        torch.jit.trace(copy.deepcopy(self.model).eval(), ejemplo_cl)
                    )
            except Exception:
                self._modelo_inferencia = self.model
        else:
            self._modelo_inferencia = self.model

        _, self.transform_eval = construir_transformaciones(
            img_size=self.img_size,
            resize_size=self.resize_size,
            mean=self.mean,
            std=self.std,
            augment=False,
            face_crop_frac=self.face_crop_frac,
        )

    def actualizar_umbral(self, nuevo_umbral: float) -> None:
        self.umbral = float(nuevo_umbral)

    @torch.inference_mode()
    def clasificar_lote(
        self,
        recortes_pil: Sequence[Image.Image],
        umbral_override: Optional[float] = None,
    ) -> List[ResultadoClasificacion]:
        """Clasifica múltiples recortes en un único forward en lote."""
        if not recortes_pil:
            return []
        umbral = float(umbral_override) if umbral_override is not None else self.umbral
        tensores = torch.stack([self.transform_eval(r) for r in recortes_pil], dim=0).to(
            self.device
        )
        if self._usar_channels_last:
            tensores = tensores.to(memory_format=torch.channels_last)
        logits = self._modelo_inferencia(tensores)
        probs = torch.softmax(logits.float(), dim=1).cpu()

        resultados: List[ResultadoClasificacion] = []
        for row in probs:
            conf_val, idx_val = torch.max(row, dim=0)
            conf = float(conf_val.item())
            idx = int(idx_val.item())
            id_raw = self.classes[idx]
            es_desc = conf < umbral
            id_final = ETIQUETA_DESCONOCIDO if es_desc else id_raw
            nombre = resolver_nombre_visible(
                id_final,
                self.mapa_nombres,
                usar_nombre_pila=self.usar_nombre_pila,
            )
            resultados.append(
                ResultadoClasificacion(
                    id_clase=id_final,
                    nombre_visible=nombre,
                    confianza=conf,
                    es_desconocido=es_desc,
                    probabilidades={
                        c: float(row[i].item()) for i, c in enumerate(self.classes)
                    },
                )
            )
        return resultados

    @torch.inference_mode()
    def extraer_representacion(self, recortes_pil: Sequence[Image.Image]) -> torch.Tensor:
        """Devuelve el vector de representación 1280-D previo a la cabeza de clasificación."""
        if not recortes_pil:
            return torch.empty((0, 1280), dtype=torch.float32)
        tensores = torch.stack([self.transform_eval(r) for r in recortes_pil], dim=0).to(
            self.device
        )
        if self._usar_channels_last:
            tensores = tensores.to(memory_format=torch.channels_last)
        feats = self.model.features(tensores)
        pooled = self.model.avgpool(feats).flatten(1)
        return pooled.cpu()
