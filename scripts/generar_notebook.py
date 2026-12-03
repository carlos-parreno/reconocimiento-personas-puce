"""Genera `notebooks/entrenamiento.ipynb` adaptado del notebook de clase `TL_CNN_Vision_Clase_1.ipynb`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def md(texto: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": texto.strip("\n").splitlines(keepends=True),
    }


def code(texto: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": texto.strip("\n").splitlines(keepends=True),
    }


def construir_celdas() -> List[Dict[str, Any]]:
    celdas: List[Dict[str, Any]] = []

    celdas.append(md("""
# Reconocimiento de Personas en Vivo con Transfer Learning (`EfficientNet-B0`)

- **Asignatura:** Análisis, Procesamiento y Aplicación de Inteligencia Artificial — PUCE Sede Ambato (Séptimo A, Sistemas de Información)
- **Docente:** Ing. Alex Mora Parra, Mgtr.
- **Equipo:** Carlos Parreño y Nancy Chango
- **Entorno recomendado:** Google Colab con GPU (T4) y PyTorch + `torchvision`

> **Arquitectura y separación entre entrenamiento e inferencia:** La detección facial (`YOLOv8n-face` en ONNX Runtime) y la decodificación de video con PyAV (`scripts/capturar_rostros.py`) se ejecutan localmente antes de abrir este cuaderno. Este notebook inicia leyendo el dataset de recortes ya organizado y auditado por sesiones completas, realiza el ajuste fino en GPU en Colab y exporta un checkpoint `.pt` que luego se importa en la aplicación en vivo (`src/app.py`).

## Adaptación respecto al cuaderno de clase (`TL_CNN_Vision_Clase_1.ipynb`)

| Elemento del cuaderno de clase | Adaptación en este proyecto | Motivo |
|---|---|---|
| Dataset `OxfordIIITPet` (Sección 0 y 5) | `datasets.ImageFolder` sobre `data/faces/{train,val,test}/<id_persona>/` + carpeta separada `data/unknowns/{calibracion,prueba}` | El problema clasifica identidades propias en recortes faciales y requiere evaluar rechazo de desconocidos fuera de las clases registradas. |
| División aleatoria estratificada `train_test_split` (Sección 14, plantilla) | División **por sesión independiente completa** definida antes de extraer fotogramas (`manifiesto_asignaciones_privado.csv`) | Evitar fuga de datos entre fotogramas casi idénticos de un mismo video, ropa, luz o fondo. |
| Clasificación directa sobre la imagen completa | Detector facial previo (`YOLOv8n-face` ONNX, compartido en `src/detector.py`) con recorte cuadrado con margen (`0.20`) | Reducir ruido de fondo y centrar la CNN en rasgos faciales consistentes entre extracción e inferencia en vivo. |
| `construir_modelo` multi-arquitectura (Sección 6.1) | Especializado en `efficientnet_b0` con pesos `IMAGENET1K_V1`, `Dropout` opcional y cabeza `Linear(1280, N)` | Priorizar una sola arquitectura rápida en CPU (`5.3M` parámetros) para alcanzar >= 10 FPS en vivo mientras se ejecutan los A/B. |
| `configurar_entrenables` y `crear_optimizador` (Secciones 6.2–6.3) | Conserva `BLOQUE_FINAL["efficientnet_b0"] = m.features[-3:]`, `bn_congeladas_en_eval` y grupos de LR (`1e-3` cabeza / `1e-4` backbone) | Estabilizar estadísticas BatchNorm congeladas y evitar olvido catastrófico al ajustar pocos datos. |
| `entrenar` con selección por `val_acc` (Sección 6.4) | Selección del mejor estado y **early stopping por pérdida de validación (`val_loss`)** con paciencia `3` y restauración exacta | La pérdida de validación penaliza sobreconfianza y detecta antes el sobreajuste en conjuntos pequeños. |
| Laboratorio E0–E5 en Pets (Sección 7) | Línea base de fine-tuning parcial + 4 variantes controladas (A/B 1..4) cambiando una variable a la vez | Contrastar hipótesis concretas sobre congelado, LR de backbone, `weight_decay` y ruido gaussiano. |
| `GradCAM` genérico (Sección 10) | `CAPA_GRADCAM["efficientnet_b0"] = m.features[-1]` + respaldo documentado a `val` si `test` tiene `< 2` errores y control `MODO_PUBLICO` | Verificar si el modelo atiende al rostro y proteger la privacidad en la copia pública de GitHub. |
| Demo Gradio y `torch.save` simple (Sección 11) | Exportación completa con contrato de preprocesamiento, detector, margen, umbral de «Desconocido» y verificación de paridad | Garantizar reproducibilidad exacta entre Colab y la app local `src/app.py`. |
"""))

    celdas.append(md("""
---
## 0. Configuración del entorno, rutas y privacidad (`MODO_PUBLICO`)

Modifica `RUTA_BASE` según ejecutes en Google Colab (`/content/drive/MyDrive/...`) o en local.
- En la **copia privada ejecutada** que se entrega al docente, deja `MODO_PUBLICO = False` para visualizar ejemplos de recortes y mapas Grad-CAM reales.
- En la **copia pública de GitHub**, `MODO_PUBLICO = True` y las salidas gráficas de rostros se omiten automáticamente.
"""))

    celdas.append(code("""
import os, sys, json, time, copy, random, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import models, datasets
import torchvision.transforms as T
from sklearn.metrics import confusion_matrix, classification_report

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    drive.mount("/content/drive")
    RUTA_DRIVE = Path("/content/drive/MyDrive/PUCE_Reconocimiento_Personas")
    # Si subiste dataset_para_colab.zip (directo a /content o en Drive), se extrae al SSD local para máxima velocidad en T4
    zip_candidatos = [
        Path("/content/dataset_para_colab.zip"),
        RUTA_DRIVE / "dataset_para_colab.zip",
    ]
    zip_encontrado = next((p for p in zip_candidatos if p.is_file()), None)
    if zip_encontrado is not None:
        destino_ssd = Path("/content/dataset_colab")
        if not (destino_ssd / "data" / "faces").is_dir():
            destino_ssd.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_encontrado, "r") as zf:
                zf.extractall(destino_ssd)
            print(f"Dataset descomprimido en SSD local de Colab desde {zip_encontrado} -> {destino_ssd}")
        RUTA_BASE = destino_ssd
    else:
        RUTA_BASE = RUTA_DRIVE
    RUTA_SALIDA_CKPT = Path(os.environ.get(
        "RUTA_SALIDA_CKPT",
        str((RUTA_DRIVE if RUTA_DRIVE.is_dir() else Path("/content")) / "models" / "privado" / "reconocedor_efficientnet_b0.pt"),
    ))
else:
    RUTA_BASE = Path("..").resolve() if Path("..").joinpath("src").is_dir() else Path(".").resolve()
    RUTA_SALIDA_CKPT = Path(os.environ.get("RUTA_SALIDA_CKPT", RUTA_BASE / "models" / "privado" / "reconocedor_efficientnet_b0.pt"))

# Rutas configurables
RUTA_FACES = Path(os.environ.get("RUTA_FACES", RUTA_BASE / "data" / "faces"))
RUTA_UNKNOWNS = Path(os.environ.get("RUTA_UNKNOWNS", RUTA_BASE / "data" / "unknowns"))
RUTA_PRIVADO = Path(os.environ.get("RUTA_PRIVADO", RUTA_BASE / "data" / "privado"))
RUTA_NOMBRES = Path(os.environ.get("RUTA_NOMBRES", RUTA_BASE / "config" / "nombres_privados.json"))
RUTA_NOMBRES_EJEMPLO = RUTA_BASE / "config" / "nombres_ejemplo.json"

# Cambia a True antes de subir a GitHub público (también automatizado por scripts/preparar_notebooks_entrega.py)
MODO_PUBLICO = False

def fijar_semilla(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

fijar_semilla(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
NUM_WORKERS = 2 if os.name != "nt" else 0
plt.rcParams.update({"figure.dpi": 110, "axes.grid": False, "font.size": 10})

print(f"Entorno Colab: {IN_COLAB} | PyTorch {torch.__version__} | torchvision {torchvision.__version__}")
print(f"Dispositivo: {DEVICE} | AMP: {USE_AMP} | MODO_PUBLICO: {MODO_PUBLICO}")
print(f"RUTA_FACES:    {RUTA_FACES}")
print(f"RUTA_UNKNOWNS: {RUTA_UNKNOWNS}")
print(f"RUTA_CKPT:     {RUTA_SALIDA_CKPT}")
"""))

    celdas.append(md("""
---
# 1. Problema y dataset

**Objetivo:** Construir un sistema académico de reconocimiento facial en vivo para el proyecto de *Análisis, Procesamiento y Aplicación de IA* (PUCE Sede Ambato), capaz de identificar a los participantes registrados (distinguiendo explícitamente a **Carlos Parreño** de **Carlos Ortega**) y rechazar como **«Desconocido»** a personas no registradas.

### ¿Por qué dividimos por sesión completa y no aleatoriamente por cuadro?
En videos continuos, fotogramas consecutivos separados por fracciones de segundo comparten prácticamente la misma iluminación, pose, fondo y expresión. Si se dividiera aleatoriamente por imagen (`train_test_split` como en la plantilla base), cuadros casi idénticos terminarían tanto en `train` como en `val`/`test`, inflando artificialmente la exactitud por **fuga de datos** (*data leakage*). Al asignar **sesiones completas independientes** (días, lugares, iluminación y vestimenta distintos) a `train`, `val` y `test` antes de extraer, evaluamos verdadera generalización entre sesiones.
"""))

    celdas.append(code("""
def cargar_mapa_nombres_nb():
    if not MODO_PUBLICO and RUTA_NOMBRES.is_file():
        with open(RUTA_NOMBRES, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if RUTA_NOMBRES_EJEMPLO.is_file():
        with open(RUTA_NOMBRES_EJEMPLO, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}

MAPA_NOMBRES = cargar_mapa_nombres_nb()

def etiqueta_legible(id_clase):
    if MODO_PUBLICO:
        return id_clase
    return MAPA_NOMBRES.get(id_clase, id_clase)

# Auditoría del manifiesto y conteos reales en disco
ruta_auditoria_json = RUTA_PRIVADO / "reporte_auditoria.json"
ruta_manifiesto_rec = RUTA_PRIVADO / "manifiesto_recortes.csv"

if ruta_auditoria_json.is_file():
    with open(ruta_auditoria_json, "r", encoding="utf-8") as fh:
        REPORTE_AUDITORIA = json.load(fh)
    print("Reporte de auditoría cargado:", ruta_auditoria_json)
    print("Cruces de sesiones:", len(REPORTE_AUDITORIA.get("cruces_sesiones", [])))
    print("Casi idénticos entre particiones:", len(REPORTE_AUDITORIA.get("casi_identicos_entre_particiones", [])))
    print("Recortes borrosos detectados:", len(REPORTE_AUDITORIA.get("recortes_borrosos", [])))
else:
    REPORTE_AUDITORIA = None
    print("Aviso: aún no se encontró reporte_auditoria.json en", ruta_auditoria_json)

DATASET_DISPONIBLE = all((RUTA_FACES / p).is_dir() for p in ("train", "val", "test"))
if not DATASET_DISPONIBLE:
    raise FileNotFoundError(
        f"No se encontraron las carpetas train/val/test dentro de {RUTA_FACES}. "
        "Ejecuta primero `python scripts/capturar_rostros.py` en local y sube data/faces y data/unknowns a Drive."
    )

loader_rgb = lambda p: Image.open(p).convert("RGB")
ds_train_raw = datasets.ImageFolder(RUTA_FACES / "train", loader=loader_rgb)
ds_val_raw = datasets.ImageFolder(RUTA_FACES / "val", loader=loader_rgb)
ds_test_raw = datasets.ImageFolder(RUTA_FACES / "test", loader=loader_rgb)

assert ds_train_raw.classes == ds_val_raw.classes == ds_test_raw.classes, "Las clases difieren entre particiones"
CLASSES = list(ds_train_raw.classes)
NUM_CLASES = len(CLASSES)

def contar_por_clase(ds):
    s = pd.Series(ds.targets).value_counts().sort_index()
    return {CLASSES[i]: int(s.get(i, 0)) for i in range(NUM_CLASES)}

c_tr, c_va, c_te = contar_por_clase(ds_train_raw), contar_por_clase(ds_val_raw), contar_por_clase(ds_test_raw)
df_conteo = pd.DataFrame([
    {
        "id_persona": c,
        "nombre": etiqueta_legible(c),
        "train": c_tr[c],
        "val": c_va[c],
        "test": c_te[c],
        "total": c_tr[c] + c_va[c] + c_te[c],
        "cumple_80": (c_tr[c] + c_va[c] + c_te[c]) >= 80,
    }
    for c in CLASSES
])
display(df_conteo)

if ruta_manifiesto_rec.is_file():
    df_man = pd.read_csv(ruta_manifiesto_rec)
    print("Sesiones únicas por partición en manifiesto_recortes.csv:")
    display(df_man.groupby(["id_persona", "particion"])["id_sesion"].nunique().unstack(fill_value=0))
"""))

    celdas.append(code("""
# Cargar conjunto de no registrados (calibración y prueba)
def listar_imagenes_dir(carpeta):
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    if not carpeta.is_dir():
        return []
    return sorted([p for p in carpeta.rglob("*") if p.is_file() and p.suffix.lower() in exts])

UNKNOWNS_CAL = listar_imagenes_dir(RUTA_UNKNOWNS / "calibracion")
UNKNOWNS_TEST = listar_imagenes_dir(RUTA_UNKNOWNS / "prueba")
print(f"No registrados -> Calibración: {len(UNKNOWNS_CAL)} | Prueba: {len(UNKNOWNS_TEST)} | Total: {len(UNKNOWNS_CAL) + len(UNKNOWNS_TEST)}")
if len(UNKNOWNS_CAL) + len(UNKNOWNS_TEST) < 30:
    print("ADVERTENCIA: El conjunto de no registrados tiene menos de 30 imágenes.")

# Ejemplos visuales únicamente en copia privada
if not MODO_PUBLICO:
    fig, axes = plt.subplots(1, min(5, NUM_CLASES), figsize=(3.2 * min(5, NUM_CLASES), 3.4))
    if NUM_CLASES == 1:
        axes = [axes]
    for ax, c_idx in zip(axes, range(min(5, NUM_CLASES))):
        idx_ej = ds_train_raw.targets.index(c_idx)
        img_ej, _ = ds_train_raw[idx_ej]
        ax.imshow(img_ej)
        ax.set_title(f"{etiqueta_legible(CLASSES[c_idx])}\\n{img_ej.size[0]}x{img_ej.size[1]}")
        ax.axis("off")
    plt.suptitle("Ejemplos de recortes registrados (copia privada)", fontsize=12)
    plt.tight_layout()
    plt.show()
else:
    print("MODO_PUBLICO=True: se omiten ejemplos visuales de rostros.")
"""))

    celdas.append(md("""
---
# 2. Preprocesamiento

Partimos directamente de los parámetros oficiales de `EfficientNet_B0_Weights.IMAGENET1K_V1`:
- Conversión explícita a **RGB** (`img.convert("RGB")`).
- **Pipeline determinista (validación, prueba y app en vivo):**
  1. `Resize(256, interpolation=BILINEAR)`: escala el lado menor a `256` px conservando la proporción sin deformar el rostro.
  2. `CenterCrop(224)`: recorte cuadrado central de `224 × 224` esperado por `EfficientNet-B0`.
  3. `ToTensor()`: escala de `[0, 255]` (`uint8`) a `[0.0, 1.0]` (`float32`, formato `CHW`).
  4. `Normalize(MEAN=[0.485, 0.456, 0.406], STD=[0.229, 0.224, 0.225])`: misma distribución de entrada con la que fueron entrenados los pesos ImageNet-1K.
- **Aumento de datos (solo en entrenamiento):**
  - `RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05))`: variaciones leves de encuadre y distancia sin amputar ojos, nariz o boca.
  - `RandomHorizontalFlip(p=0.5)`: simetría facial natural sin alterar la identidad.
  - `RandomRotation(degrees=10)`: tolera inclinaciones naturales de cabeza; **se evitan rotaciones de 90°** porque los rostros reales en cámara no aparecen de lado o invertidos.
  - `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)`: variaciones moderadas de iluminación entre días y cámaras.
  - **Ruido gaussiano:** se reserva exclusivamente como **hipótesis experimental (A/B 4)** para comprobar si mejora la tolerancia a ruido de cámara web.
"""))

    celdas.append(code("""
PESOS_EFFICIENTNET = models.EfficientNet_B0_Weights.IMAGENET1K_V1
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
RESIZE_SIZE = 256

print("Transformación oficial de pesos EfficientNet-B0:", PESOS_EFFICIENTNET.transforms())

class AnadirRuidoGaussiano:
    def __init__(self, std=0.03):
        self.std = float(std)
    def __call__(self, tensor):
        return (tensor + torch.randn_like(tensor) * self.std).clamp(0.0, 1.0) if self.std > 0 else tensor

FACE_CROP_FRAC = 1.0

def construir_transformaciones(img_size=IMG_SIZE, resize_size=RESIZE_SIZE, augment=True, ruido_std=0.0):
    rgb = T.Lambda(lambda im: im.convert("RGB") if im.mode != "RGB" else im)
    evaluacion = T.Compose([
        rgb,
        T.Resize(resize_size, interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    if not augment:
        return evaluacion, evaluacion
    pasos = [
        rgb,
        T.Resize(resize_size, interpolation=T.InterpolationMode.BILINEAR),
        T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.95, 1.05),
                            interpolation=T.InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10, interpolation=T.InterpolationMode.BILINEAR),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        T.ToTensor(),
    ]
    if ruido_std > 0:
        pasos.append(AnadirRuidoGaussiano(std=ruido_std))
    pasos.append(T.Normalize(MEAN, STD))
    return T.Compose(pasos), evaluacion

def desnormalizar(x):
    t = x.detach().cpu() * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
    return t.clamp(0, 1).permute(1, 2, 0).numpy()

class SubconjuntoTransformado(Dataset):
    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, list(indices), transform
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        img, y = self.base[self.indices[i]]
        return self.transform(img), y

class DatasetRutas(Dataset):
    def __init__(self, rutas, transform):
        self.rutas, self.transform = list(rutas), transform
    def __len__(self):
        return len(self.rutas)
    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as im:
            return self.transform(im.convert("RGB")), -1

def crear_loader(base, indices, transform, batch_size, shuffle):
    ds = SubconjuntoTransformado(base, indices, transform)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=USE_AMP,
        drop_last=False,
    )

def construir_datos(base_train, base_val, base_test, classes):
    return dict(
        base_train=base_train,
        idx_train=list(range(len(base_train))),
        base_val=base_val,
        idx_val=list(range(len(base_val))),
        base_test=base_test,
        idx_test=list(range(len(base_test))),
        classes=list(classes),
        labels_train=list(base_train.targets),
    )

DATA_PROPIO = construir_datos(ds_train_raw, ds_val_raw, ds_test_raw, CLASSES)
tf_tr_demo, tf_ev_demo = construir_transformaciones(augment=True)
xb, yb = next(iter(crear_loader(ds_train_raw, DATA_PROPIO["idx_train"], tf_tr_demo, 8, True)))
print("Forma de lote:", tuple(xb.shape), "| Etiquetas:", yb.tolist())
assert tuple(xb.shape[1:]) == (3, 224, 224)

# Visualización de Data Augmentation (original vs. variaciones aleatorias en train)
if not MODO_PUBLICO:
    n_filas = min(4, NUM_CLASES)
    n_vars = 4
    fig, axes = plt.subplots(n_filas, n_vars + 1, figsize=(2.7 * (n_vars + 1), 2.8 * n_filas))
    if n_filas == 1:
        axes = [axes]
    for fila, c_idx in enumerate(range(n_filas)):
        idx_ej = ds_train_raw.targets.index(c_idx)
        img_ej, _ = ds_train_raw[idx_ej]
        axes[fila][0].imshow(desnormalizar(tf_ev_demo(img_ej)))
        axes[fila][0].set_title(f"{etiqueta_legible(CLASSES[c_idx])}\\nOriginal", fontsize=9)
        axes[fila][0].axis("off")
        for col in range(1, n_vars + 1):
            axes[fila][col].imshow(desnormalizar(tf_tr_demo(img_ej)))
            if fila == 0:
                axes[fila][col].set_title(f"Aumento #{col}", fontsize=9)
            axes[fila][col].axis("off")
    plt.suptitle("Ejemplos de Data Augmentation en entrenamiento (copia privada)", fontsize=12)
    plt.tight_layout()
    plt.show()
else:
    print("MODO_PUBLICO=True: se omiten ejemplos visuales de data augmentation.")
"""))

    celdas.append(md("""
---
# 3. Modelo (`EfficientNet-B0`)

Se selecciona una única arquitectura inicial: **`torchvision.models.efficientnet_b0`** con pesos **`EfficientNet_B0_Weights.IMAGENET1K_V1`**.

### Justificación para latencia de extremo a extremo en CPU
- En el flujo en vivo (**captura → detección YOLOv8n-face ONNX → recorte → EfficientNet-B0 → visualización**), la etapa de clasificación debe correr en lote sobre CPU Windows 11 dejando margen para alcanzar `>= 10 FPS` totales (presupuesto por cuadro `< 100 ms`).
- `EfficientNet-B0` tiene solo **~5.3 millones de parámetros** (~`0.39 B` MACs a `224 × 224`) gracias a bloques MBConv con convoluciones separables en profundidad y atención Squeeze-and-Excitation, logrando `77.7 %` Top-1 en ImageNet (superior a ResNet-18 con menos de la mitad de parámetros).
- El vector de salida del `avgpool` previo a `classifier` tiene dimensión **1280** y actúa como representación facial aprendida. Como trabajo futuro opcional, dicho vector permite comparar métricas coseno o embeddings especializados tipo FaceNet sin reentrenar la tubería base.
"""))

    celdas.append(code("""
ARQUITECTURAS = {
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier"),
}
BLOQUE_FINAL = {
    "efficientnet_b0": lambda m: m.features[-3:],
}
CAPA_GRADCAM = {
    "efficientnet_b0": lambda m: m.features[-1],
}

def obtener_cabeza(model, arch="efficientnet_b0"):
    return getattr(model, ARQUITECTURAS[arch][2])

def construir_modelo(arch, num_clases, pretrained=True, dropout=0.2):
    constructor, pesos, _ = ARQUITECTURAS[arch]
    model = constructor(weights=pesos if pretrained else None)
    in_features = model.classifier[-1].in_features
    capas = []
    if dropout and dropout > 0:
        capas.append(nn.Dropout(p=float(dropout)))
    capas.append(nn.Linear(in_features, num_clases))
    model.classifier = nn.Sequential(*capas)
    return model

def contar_parametros(model):
    total = sum(p.numel() for p in model.parameters())
    entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, entrenables

def configurar_entrenables(model, arch, strategy):
    for p in model.parameters():
        p.requires_grad = (strategy == "full")
    if strategy == "partial":
        for p in BLOQUE_FINAL[arch](model).parameters():
            p.requires_grad = True
    for p in obtener_cabeza(model, arch).parameters():
        p.requires_grad = True

for est in ["feature_extraction", "partial", "full"]:
    m_tmp = construir_modelo("efficientnet_b0", NUM_CLASES, pretrained=False, dropout=0.2)
    configurar_entrenables(m_tmp, "efficientnet_b0", est)
    tot, ent = contar_parametros(m_tmp)
    print(f"Estrategia {est:<20} | entrenables: {ent:>10,} de {tot:,} ({ent / tot:.2%})")
    print("  Cabeza:", m_tmp.classifier) if est == "partial" else None
    del m_tmp
"""))

    celdas.append(md("""
---
# 4. Fine-tuning (línea base + corrida corta de verificación)

### Configuración base adoptada
- **Estrategia:** `partial` — descongela `m.features[-3:]` (bloque final de EfficientNet-B0 según el cuaderno de clase) más la nueva cabeza.
- **BatchNorm congeladas:** `bn_congeladas_en_eval(model)` mantiene en `.eval()` las capas `BatchNorm2d` cuyos parámetros tienen `requires_grad=False`, evitando alterar sus medias y varianzas móviles de ImageNet.
- **Optimizador y LR discriminativo:** `AdamW` con `lr_head = 1e-3`, `lr_backbone = 1e-4` (10 veces menor) y `weight_decay = 1e-4`.
- **Regularización:** `dropout = 0.2` y `label_smoothing = 0.0` (en la iteración 2 comprobamos empíricamente que endurecer a `dropout=0.4`, `label_smoothing=0.1`, recorte `0.78` y `Grayscale/RandomErasing` redujo `val_acc` de `50.45 %` a `38.58 %` y comprimió las confianzas softmax, por lo que se restauró la configuración de la iteración 1 y se depuró el dataset a 4 clases limpias sin el atajo de gorra amarilla en `persona_05`).
- **Scheduler:** `OneCycleLR` con subida inicial (`pct_start=0.2`) y decaimiento suave hasta el final de las épocas.
- **Presupuesto y Early Stopping:** Presupuesto común de `12` épocas para las comparaciones; criterio de parada temprana y restauración por **menor pérdida de validación (`val_loss`)** con paciencia inicial `patience = 3`.
"""))

    celdas.append(code("""
CONFIG_DEFECTO = dict(
    name="Base_FT_Parcial",
    arch="efficientnet_b0",
    pretrained=True,
    strategy="partial",
    epochs=12,
    batch_size=32,
    img_size=IMG_SIZE,
    resize_size=RESIZE_SIZE,
    optimizer="adamw",
    lr_head=1e-3,
    lr_backbone=1e-4,
    weight_decay=1e-4,
    scheduler="onecycle",
    augment=True,
    ruido_std=0.0,
    label_smoothing=0.0,
    dropout=0.2,
    patience=3,
    seed=42,
)
RESULTADOS = []

def bn_congeladas_en_eval(model):
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in mod.parameters()):
                mod.eval()

def crear_optimizador(model, arch, nombre, lr_head, lr_backbone, weight_decay):
    params_cabeza = [p for p in obtener_cabeza(model, arch).parameters() if p.requires_grad]
    ids_cabeza = {id(p) for p in params_cabeza}
    params_backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in ids_cabeza]
    grupos = [{"params": params_cabeza, "lr": lr_head}]
    if params_backbone:
        grupos.append({"params": params_backbone, "lr": lr_backbone})
    if nombre == "adamw":
        return torch.optim.AdamW(grupos, weight_decay=weight_decay)
    raise ValueError(f"Optimizador no soportado: {nombre}")

def crear_scheduler(optimizer, nombre, pasos_totales):
    if nombre == "onecycle" and pasos_totales > 0:
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[g["lr"] for g in optimizer.param_groups],
            total_steps=pasos_totales,
            pct_start=0.2,
        )
    return None

def entrenar_una_epoca(model, loader, criterio, optimizer, scheduler, scaler):
    model.train()
    bn_congeladas_en_eval(model)
    perdida_total, aciertos, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(x)
            perdida = criterio(logits, y)
        scaler.scale(perdida).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        perdida_total += perdida.item() * y.size(0)
        aciertos += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return perdida_total / max(1, n), aciertos / max(1, n)

@torch.no_grad()
def evaluar(model, loader, criterio):
    model.eval()
    perdida_total, aciertos, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(x)
            perdida = criterio(logits, y)
        perdida_total += perdida.item() * y.size(0)
        aciertos += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return perdida_total / max(1, n), aciertos / max(1, n)

@torch.no_grad()
def predecir(model, loader):
    model.eval()
    y_true, probs = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            p = model(x).float().softmax(1)
        probs.append(p.cpu())
        y_true.append(y)
    probs_t = torch.cat(probs)
    return torch.cat(y_true).numpy(), probs_t.argmax(1).numpy(), probs_t

def entrenar(cfg, data=DATA_PROPIO, registrar=True, verbose=True):
    cfg = {**CONFIG_DEFECTO, **cfg}
    fijar_semilla(cfg["seed"])

    tf_tr, tf_ev = construir_transformaciones(
        img_size=cfg["img_size"],
        resize_size=cfg["resize_size"],
        augment=cfg["augment"],
        ruido_std=cfg["ruido_std"],
    )
    loader_tr = crear_loader(data["base_train"], data["idx_train"], tf_tr, cfg["batch_size"], shuffle=True)
    loader_val = crear_loader(data["base_val"], data["idx_val"], tf_ev, 64, shuffle=False)

    model = construir_modelo(cfg["arch"], len(data["classes"]), cfg["pretrained"], cfg["dropout"]).to(DEVICE)
    configurar_entrenables(model, cfg["arch"], cfg["strategy"])
    optimizer = crear_optimizador(model, cfg["arch"], cfg["optimizer"], cfg["lr_head"], cfg["lr_backbone"], cfg["weight_decay"])
    scheduler = crear_scheduler(optimizer, cfg["scheduler"], cfg["epochs"] * max(1, len(loader_tr)))
    criterio = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    tot_p, ent_p = contar_parametros(model)
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    mejor_val_loss = float("inf")
    mejor_val_acc = 0.0
    mejor_epoca = 0
    mejor_estado = None
    sin_mejora = 0

    if verbose:
        print(f"== {cfg['name']} | {cfg['arch']} | {cfg['strategy']} | entrenables {ent_p:,}/{tot_p:,}")

    t0 = time.time()
    for epoca in range(1, cfg["epochs"] + 1):
        tl, ta = entrenar_una_epoca(model, loader_tr, criterio, optimizer, scheduler, scaler)
        vl, va = evaluar(model, loader_val, criterio)
        for k, v in zip(hist, [tl, ta, vl, va]):
            hist[k].append(v)

        if vl < mejor_val_loss - 1e-5:
            mejor_val_loss = vl
            mejor_val_acc = va
            mejor_epoca = epoca
            mejor_estado = copy.deepcopy(model.state_dict())
            sin_mejora = 0
        else:
            sin_mejora += 1

        if verbose:
            print(f"  Época {epoca:>2}/{cfg['epochs']} | train loss {tl:.4f} acc {ta:.1%} | "
                  f"val loss {vl:.4f} acc {va:.1%} | {time.time() - t0:.1f}s")

        if cfg["patience"] and sin_mejora >= cfg["patience"]:
            if verbose:
                print(f"  Early stopping activado en época {epoca} (mejor época: {mejor_epoca}, val_loss: {mejor_val_loss:.4f})")
            break

    if mejor_estado is not None:
        model.load_state_dict(mejor_estado)
    tiempo_total = time.time() - t0
    if registrar:
        resumen = dict(
            experimento=cfg["name"],
            estrategia=cfg["strategy"],
            lr_head=cfg["lr_head"],
            lr_backbone=cfg["lr_backbone"] if cfg["strategy"] != "feature_extraction" else 0.0,
            weight_decay=cfg["weight_decay"],
            ruido_std=cfg["ruido_std"],
            epocas_ejecutadas=len(hist["val_loss"]),
            mejor_epoca=mejor_epoca,
            val_loss_mejor=round(mejor_val_loss, 4),
            val_acc_mejor=round(mejor_val_acc, 4),
            params_entrenables=ent_p,
            tiempo_s=round(tiempo_total, 2),
        )
        RESULTADOS[:] = [r for r in RESULTADOS if r["experimento"] != cfg["name"]] + [resumen]
    model.cfg, model.hist = cfg, hist
    return model, hist

def graficar_historial(hist, titulo=""):
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(ep, hist["train_loss"], "o-", label="train")
    a1.plot(ep, hist["val_loss"], "o-", label="val")
    a1.set_title("Pérdida por época"); a1.set_xlabel("Época"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(ep, hist["train_acc"], "o-", label="train")
    a2.plot(ep, hist["val_acc"], "o-", label="val")
    a2.set_title("Exactitud por época"); a2.set_xlabel("Época"); a2.legend(); a2.grid(alpha=0.3)
    plt.suptitle(titulo)
    plt.tight_layout()
    plt.show()
"""))

    celdas.append(code("""
# Corrida corta de verificación por separado (no entra en la tabla A/B)
_, _ = entrenar({**CONFIG_DEFECTO, "name": "Sanity_Check_2ep", "epochs": 2}, registrar=False)
print("Corrida corta de verificación completada correctamente.")
"""))

    celdas.append(md("""
---
# 5. Laboratorio A/B

Cada experimento parte exactamente de las mismas particiones por sesión, semilla (`42`), tamaño (`224`), lote (`32`), arquitectura (`efficientnet_b0`), cabeza y protocolo de selección por `val_loss` con paciencia `3`. Cambia **una sola variable por comparación**:

| Experimento | Único cambio frente a la base | Hipótesis previa |
|---|---|---|
| **Base** | Fine-tuning parcial (`features[-3:]`), `lr_head=1e-3`, `lr_backbone=1e-4`, `weight_decay=1e-4`, `ruido_std=0.0` | Referencia balanceada entre adaptación facial y preservación de filtros ImageNet. |
| **A/B 1** | `strategy="feature_extraction"` (congelar todo el extractor y entrenar solo la cabeza; `lr_backbone` inactivo) | Ajustar el bloque final mejora la separación entre identidades en sesiones nuevas frente a entrenar solo la cabeza. |
| **A/B 2** | `lr_backbone` de `1e-4` a `3e-4` | Un LR mayor en el backbone acelera la adaptación, con riesgo de desestabilizar o degradar validación. |
| **A/B 3** | `weight_decay` de `1e-4` a `1e-3` | Una mayor penalización L2 desacoplada reduce la brecha entre entrenamiento y validación. |
| **A/B 4** | `ruido_std=0.03` (ruido gaussiano leve solo en entrenamiento) | El ruido moderado ayuda a tolerar imperfecciones de cámara web sin borrar rasgos faciales clave. |
"""))

    celdas.append(code("""
RESULTADOS.clear()
MODELOS_AB = {}

EXPERIMENTOS = [
    ("Base", {**CONFIG_DEFECTO, "name": "Base - FT parcial"}),
    ("AB1",  {**CONFIG_DEFECTO, "name": "A/B 1 - Solo cabeza (FE)", "strategy": "feature_extraction"}),
    ("AB2",  {**CONFIG_DEFECTO, "name": "A/B 2 - LR backbone 3e-4", "lr_backbone": 3e-4}),
    ("AB3",  {**CONFIG_DEFECTO, "name": "A/B 3 - Weight decay 1e-3", "weight_decay": 1e-3}),
    ("AB4",  {**CONFIG_DEFECTO, "name": "A/B 4 - Ruido gaussiano 0.03", "ruido_std": 0.03}),
]

for clave, cfg_exp in EXPERIMENTOS:
    m_exp, h_exp = entrenar(cfg_exp, data=DATA_PROPIO, registrar=True, verbose=True)
    MODELOS_AB[clave] = (m_exp, h_exp)
    graficar_historial(h_exp, cfg_exp["name"])

tabla_ab = pd.DataFrame(RESULTADOS).sort_values(["val_loss_mejor", "val_acc_mejor"], ascending=[True, False])
display(tabla_ab)
"""))

    celdas.append(code("""
# Selección en validación del mejor modelo elegible con fine-tuning
elegibles_ft = [r for r in RESULTADOS if r["estrategia"] != "feature_extraction"]
elegibles_ft.sort(key=lambda r: (r["val_loss_mejor"], -r["val_acc_mejor"]))
ganador_ft_nombre = elegibles_ft[0]["experimento"]

mejor_global = sorted(RESULTADOS, key=lambda r: (r["val_loss_mejor"], -r["val_acc_mejor"]))[0]
if mejor_global["estrategia"] == "feature_extraction":
    print(
        f"NOTA ANALÍTICA: La extracción de características ({mejor_global['experimento']}) obtuvo "
        f"val_loss={mejor_global['val_loss_mejor']:.4f}, mejor que las variantes con fine-tuning "
        f"({ganador_ft_nombre}: val_loss={elegibles_ft[0]['val_loss_mejor']:.4f}). Esto ocurre cuando el "
        "dataset es reducido o las sesiones de val tienen variación moderada y descongelar añade varianza. "
        "Siguiendo el requisito de entregar un modelo ajustado, se selecciona el mejor modelo con fine-tuning."
    )

clave_ganadora = [k for k, (m, _) in MODELOS_AB.items() if m.cfg["name"] == ganador_ft_nombre][0]
MEJOR_MODELO, MEJOR_HIST = MODELOS_AB[clave_ganadora]
print(f"Modelo seleccionado en validación (elegible FT): {MEJOR_MODELO.cfg['name']}")
"""))

    celdas.append(md("""
---
# 6. Evaluación final (bloqueo previo del umbral y única pasada por Test)

Antes de mirar `test`, fijamos el mejor checkpoint de validación (`MEJOR_MODELO`) y calculamos el umbral óptimo `UMBRAL_FIJO` usando únicamente **registrados de validación (`val`)** y **no registrados de calibración (`unknowns/calibracion`)**. Una vez bloqueados ambos, generamos **una única vez** las predicciones sobre `test` y `unknowns/prueba` y las reutilizamos en todas las métricas, la matriz de confusión y el análisis de rechazo.

Es fundamental distinguir dos niveles de rendimiento:
1. **Exactitud del clasificador cerrado:** mide aciertos entre las `N` personas registradas sin aplicar rechazo.
2. **Rendimiento del sistema abierto con «Desconocido»:** mide rechazos falsos en registrados, aceptaciones falsas en no registrados y confusiones entre registrados aceptados.
"""))

    celdas.append(code("""
# 1) Bloqueo previo del umbral usando solo validación y unknowns/calibracion (SIN mirar test)
_, tf_eval = construir_transformaciones(IMG_SIZE, RESIZE_SIZE, augment=False)
loader_val_eval = crear_loader(ds_val_raw, DATA_PROPIO["idx_val"], tf_eval, 64, shuffle=False)
y_val_true, y_val_pred, probs_val = predecir(MEJOR_MODELO, loader_val_eval)
conf_val = probs_val.max(dim=1).values.numpy()

if UNKNOWNS_CAL:
    loader_unk_cal = DataLoader(DatasetRutas(UNKNOWNS_CAL, tf_eval), batch_size=64, shuffle=False, num_workers=NUM_WORKERS)
    _, _, probs_unk_cal = predecir(MEJOR_MODELO, loader_unk_cal)
    conf_unk_cal = probs_unk_cal.max(dim=1).values.numpy()
else:
    conf_unk_cal = np.array([], dtype=np.float32)

umbrales_grid = np.round(np.linspace(0.40, 0.95, 23), 3)
filas_umbral = []
for u in umbrales_grid:
    rechazos_falsos = float((conf_val < u).mean()) if len(conf_val) else 0.0
    aceptaciones_falsas = float((conf_unk_cal >= u).mean()) if len(conf_unk_cal) else 0.0
    acc_reg_ok = float(((y_val_pred == y_val_true) & (conf_val >= u)).mean()) if len(conf_val) else 0.0
    rechazo_desc = float((conf_unk_cal < u).mean()) if len(conf_unk_cal) else 0.0
    # Media geométrica para evitar extremos degenerados (FRR=100% o FAR=100%)
    if len(conf_unk_cal):
        puntaje_equilibrado = float(np.sqrt(max(0.0, acc_reg_ok) * max(0.0, rechazo_desc)))
    else:
        puntaje_equilibrado = acc_reg_ok
    filas_umbral.append({
        "umbral": u,
        "tasa_rechazo_falso_FRR": round(rechazos_falsos, 4),
        "tasa_aceptacion_falsa_FAR": round(aceptaciones_falsas, 4),
        "exactitud_conjunta_cal": round(puntaje_equilibrado, 4),
    })

df_umbrales = pd.DataFrame(filas_umbral)
if len(conf_unk_cal) > 0:
    if df_umbrales["exactitud_conjunta_cal"].max() > 0:
        mejor_fila_u = df_umbrales.sort_values(
            ["exactitud_conjunta_cal", "tasa_aceptacion_falsa_FAR"], ascending=[False, True]
        ).iloc[0]
    else:
        df_umbrales["brecha"] = (df_umbrales["tasa_rechazo_falso_FRR"] - df_umbrales["tasa_aceptacion_falsa_FAR"]).abs()
        mejor_fila_u = df_umbrales.sort_values("brecha", ascending=True).iloc[0]
    UMBRAL_FIJO = float(mejor_fila_u["umbral"])
else:
    UMBRAL_FIJO = 0.70

print(f"Checkpoint bloqueado: {MEJOR_MODELO.cfg['name']} | Umbral bloqueado: {UMBRAL_FIJO:.3f}")

# 2) Generación única de predicciones en Test y unknowns/prueba (reutilizadas en Secciones 6, 7 y 8)
loader_test_eval = crear_loader(ds_test_raw, DATA_PROPIO["idx_test"], tf_eval, 64, shuffle=False)
y_test_true, y_test_pred, probs_test = predecir(MEJOR_MODELO, loader_test_eval)
conf_test = probs_test.max(dim=1).values.numpy()

if UNKNOWNS_TEST:
    loader_unk_test = DataLoader(DatasetRutas(UNKNOWNS_TEST, tf_eval), batch_size=64, shuffle=False, num_workers=NUM_WORKERS)
    _, _, probs_unk_test = predecir(MEJOR_MODELO, loader_unk_test)
    conf_unk_test = probs_unk_test.max(dim=1).values.numpy()
else:
    conf_unk_test = np.array([], dtype=np.float32)

acc_cerrado_test = float((y_test_true == y_test_pred).mean())
aceptados_mask = conf_test >= UMBRAL_FIJO
aciertos_abiertos_n = int(((y_test_pred == y_test_true) & aceptados_mask).sum()) + int((conf_unk_test < UMBRAL_FIJO).sum())
total_abierto_den = int(len(y_test_true) + len(conf_unk_test))
acc_sistema_abierto = aciertos_abiertos_n / max(1, total_abierto_den)

print(f"Exactitud del clasificador cerrado (solo registrados): {acc_cerrado_test:.2%} ({int((y_test_true == y_test_pred).sum())}/{len(y_test_true)})")
print(f"Exactitud del sistema abierto con «Desconocido»:     {acc_sistema_abierto:.2%} ({aciertos_abiertos_n}/{total_abierto_den})")

etiquetas_vis = [etiqueta_legible(c) for c in CLASSES]
cm = confusion_matrix(y_test_true, y_test_pred, labels=range(NUM_CLASES))
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(NUM_CLASES)); ax.set_xticklabels(etiquetas_vis, rotation=35, ha="right")
ax.set_yticks(range(NUM_CLASES)); ax.set_yticklabels(etiquetas_vis)
for i in range(NUM_CLASES):
    for j in range(NUM_CLASES):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predicción (cerrada)"); ax.set_ylabel("Clase real")
ax.set_title(f"Matriz de confusión en Test (acc cerrado={acc_cerrado_test:.1%})")
plt.colorbar(im, fraction=0.046)
plt.tight_layout()
plt.show()
"""))

    celdas.append(md("""
---
# 7. Umbral de «Desconocido» (calibración, distribución de confianza y errores en prueba)

- **Puntuación utilizada:** `confianza = max(softmax(logits))`, aplicando la regla `si confianza < umbral: "Desconocido"`.
- **Interpretación crítica:** `max(softmax)` **no es una probabilidad calibrada**; redes entrenadas en mundo cerrado tienden a sobreconfiar incluso ante personas desconocidas.
- **Balance FRR vs FAR:** subir el umbral reduce aceptaciones falsas de desconocidos (FAR), pero incrementa rechazos falsos de personas registradas (FRR); bajarlo produce el efecto inverso.
"""))

    celdas.append(code("""
if len(conf_unk_cal) == 0:
    print("AVISO: No hay imágenes en unknowns/calibracion; se mantuvo umbral conservador por defecto (0.70).")
if len(conf_unk_cal) < 15:
    print(f"DECLARACIÓN DE LIMITACIÓN: El subconjunto de calibración de desconocidos tiene pocos datos ({len(conf_unk_cal)} imágenes).")

display(df_umbrales.sort_values("exactitud_conjunta_cal", ascending=False).head(8))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
a1.hist(conf_val, bins=15, alpha=0.65, label=f"Registrados val (n={len(conf_val)})")
if len(conf_unk_cal):
    a1.hist(conf_unk_cal, bins=15, alpha=0.65, label=f"No registrados cal (n={len(conf_unk_cal)})")
a1.axvline(UMBRAL_FIJO, color="red", linestyle="--", label=f"Umbral fijo {UMBRAL_FIJO:.2f}")
a1.set_title("Distribución de confianza max(softmax)"); a1.set_xlabel("Confianza"); a1.legend()

a2.plot(df_umbrales["umbral"], df_umbrales["tasa_rechazo_falso_FRR"], "o-", label="Rechazo falso (FRR)")
if len(conf_unk_cal):
    a2.plot(df_umbrales["umbral"], df_umbrales["tasa_aceptacion_falsa_FAR"], "o-", label="Aceptación falsa (FAR)")
a2.axvline(UMBRAL_FIJO, color="red", linestyle="--")
a2.set_title("Balance FRR vs FAR (validación + calibración)"); a2.set_xlabel("Umbral"); a2.legend()
plt.tight_layout()
plt.show()

# Reporte con el umbral fijo sobre las predicciones ya calculadas de Test
rechazos_falsos_n = int((~aceptados_mask).sum())
rechazos_falsos_den = int(len(y_test_true))
confusiones_aceptadas_n = int(((y_test_pred != y_test_true) & aceptados_mask).sum())
confusiones_aceptadas_den = int(aceptados_mask.sum())
aceptaciones_falsas_n = int((conf_unk_test >= UMBRAL_FIJO).sum()) if len(conf_unk_test) else 0
aceptaciones_falsas_den = int(len(conf_unk_test))

print("=== REPORTE DE RECHAZO EN PRUEBA (UMBRAL BLOQUEADO) ===")
print(f"Rechazos falsos (registrados -> Desconocido): {rechazos_falsos_n}/{rechazos_falsos_den} ({rechazos_falsos_n / max(1, rechazos_falsos_den):.2%})")
if aceptaciones_falsas_den > 0:
    print(f"Aceptaciones falsas (desconocidos -> registrado): {aceptaciones_falsas_n}/{aceptaciones_falsas_den} ({aceptaciones_falsas_n / aceptaciones_falsas_den:.2%})")
else:
    print("Aceptaciones falsas: sin imágenes en unknowns/prueba.")
print(f"Confusiones entre personas registradas aceptadas: {confusiones_aceptadas_n}/{confusiones_aceptadas_den}")
"""))

    celdas.append(md("""
---
# 8. Interpretabilidad con Grad-CAM

Adaptamos `GradCAM` del cuaderno de clase apuntando a `CAPA_GRADCAM["efficientnet_b0"] = m.features[-1]` (última etapa convolucional de `EfficientNet-B0`).
- Buscamos **2 aciertos y 2 errores genuinos** en `test`.
- Si `test` presenta menos de 2 errores genuinos, complementamos automáticamente con errores documentados de `val` e indicamos explícitamente su partición de origen.
- En la copia pública (`MODO_PUBLICO=True`), las imágenes de rostros reales se omiten por privacidad.
"""))

    celdas.append(code("""
class GradCAM:
    def __init__(self, model, capa):
        self.model, self.act, self.grad = model, None, None
        self.h = capa.register_forward_hook(self._guardar)

    def _guardar(self, modulo, entrada, salida):
        self.act = salida
        if salida.requires_grad:
            salida.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x, clase=None):
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        clase = int(logits.argmax(1)) if clase is None else clase
        self.model.zero_grad()
        logits[0, clase].backward()
        pesos = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((pesos * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().cpu().numpy(), clase, logits.softmax(1)[0, clase].item()

    def cerrar(self):
        self.h.remove()

aciertos_test = [("test", int(k)) for k in np.where(y_test_true == y_test_pred)[0]]
errores_test = [("test", int(k)) for k in np.where(y_test_true != y_test_pred)[0]]
errores_val = [("val", int(k)) for k in np.where(y_val_true != y_val_pred)[0]]

casos_aciertos = aciertos_test[:2]
casos_errores = (errores_test + errores_val)[:2]
print(f"Casos Grad-CAM -> Aciertos: {casos_aciertos} | Errores: {casos_errores}")
if len(errores_test) < 2:
    print(f"Nota: Test tuvo {len(errores_test)} error(es); se completó con errores documentados de validación ({len(errores_val)} disponibles).")

if not MODO_PUBLICO and (casos_aciertos or casos_errores):
    gc = GradCAM(MEJOR_MODELO, CAPA_GRADCAM["efficientnet_b0"](MEJOR_MODELO))
    casos = [(True, part, idx) for part, idx in casos_aciertos] + [(False, part, idx) for part, idx in casos_errores]
    fig, axes = plt.subplots(2, len(casos), figsize=(4.0 * len(casos), 8))
    if len(casos) == 1:
        axes = np.expand_dims(axes, axis=1)
    for col, (es_acierto, part, idx) in enumerate(casos):
        ds_base = ds_test_raw if part == "test" else ds_val_raw
        img, y_real = ds_base[idx]
        x = tf_eval(img).unsqueeze(0).to(DEVICE)
        cam, pred, conf = gc(x)
        base_img = desnormalizar(x[0])
        axes[0, col].imshow(base_img)
        axes[0, col].set_title(f"[{part}] Real: {etiqueta_legible(CLASSES[y_real])}", fontsize=9)
        axes[1, col].imshow(base_img)
        axes[1, col].imshow(cam, cmap="jet", alpha=0.45)
        color = "darkgreen" if pred == y_real else "darkred"
        axes[1, col].set_title(f"Pred: {etiqueta_legible(CLASSES[pred])} ({conf:.0%})", fontsize=9, color=color)
    for ax in axes.ravel():
        ax.axis("off")
    plt.suptitle("Grad-CAM EfficientNet-B0 (features[-1]): Aciertos y Errores", fontsize=12)
    plt.tight_layout()
    plt.show()
    gc.cerrar()
else:
    print("MODO_PUBLICO=True o sin casos disponibles: Grad-CAM facial omitido en salida pública.")
"""))

    celdas.append(md("""
---
# 9. Exportación del checkpoint y verificación de paridad con la app

Guardamos en la ruta privada (`RUTA_SALIDA_CKPT`) todos los metadatos necesarios para reconstruir el clasificador e inferir exactamente igual desde `src/app.py`:
- `state_dict`, `arch`, `classes` (mapa ordenado), `img_size`, `resize_size`, `mean`, `std`, `dropout`, `detector_version`, `crop_margin`, `threshold_unknown` y resumen de métricas.
"""))

    celdas.append(code("""
RUTA_SALIDA_CKPT.parent.mkdir(parents=True, exist_ok=True)
checkpoint_payload = {
    "state_dict": {k: v.cpu() for k, v in MEJOR_MODELO.state_dict().items()},
    "arch": "efficientnet_b0",
    "classes": list(CLASSES),
    "img_size": IMG_SIZE,
    "resize_size": RESIZE_SIZE,
    "face_crop_frac": FACE_CROP_FRAC,
    "mean": MEAN,
    "std": STD,
    "dropout": MEJOR_MODELO.cfg["dropout"],
    "detector_version": "yolov8n-face-lindevs (ONNX)",
    "crop_margin": 0.20,
    "threshold_unknown": UMBRAL_FIJO,
    "experiment_name": MEJOR_MODELO.cfg["name"],
    "val_loss": float([r for r in RESULTADOS if r["experimento"] == MEJOR_MODELO.cfg["name"]][0]["val_loss_mejor"]),
    "val_acc": float([r for r in RESULTADOS if r["experimento"] == MEJOR_MODELO.cfg["name"]][0]["val_acc_mejor"]),
    "test_acc_closed": acc_cerrado_test,
}
torch.save(checkpoint_payload, RUTA_SALIDA_CKPT)
print(f"Checkpoint guardado en: {RUTA_SALIDA_CKPT} ({RUTA_SALIDA_CKPT.stat().st_size / 1e6:.2f} MB)")
if IN_COLAB:
    copia_local_colab = Path("/content/reconocedor_efficientnet_b0.pt")
    if RUTA_SALIDA_CKPT != copia_local_colab:
        torch.save(checkpoint_payload, copia_local_colab)
        print(f"Copia lista para descarga directa en Colab: {copia_local_colab}")

# Verificación de recarga exacta sobre el mismo recorte
ckpt_recargado = torch.load(RUTA_SALIDA_CKPT, map_location=DEVICE, weights_only=False)
modelo_recargado = construir_modelo(
    ckpt_recargado["arch"],
    len(ckpt_recargado["classes"]),
    pretrained=False,
    dropout=ckpt_recargado["dropout"],
).to(DEVICE)
modelo_recargado.load_state_dict(ckpt_recargado["state_dict"])
modelo_recargado.eval()

img_muestra, _ = ds_test_raw[0]
x_muestra = tf_eval(img_muestra).unsqueeze(0).to(DEVICE)
with torch.inference_mode():
    p_orig = MEJOR_MODELO.eval()(x_muestra).softmax(dim=1).cpu()
    p_rec = modelo_recargado(x_muestra).softmax(dim=1).cpu()

diff_max = float((p_orig - p_rec).abs().max().item())
assert diff_max < 1e-5, f"Divergencia tras recarga: {diff_max}"
print(f"Verificación de paridad exitosa: diferencia máxima de probabilidades = {diff_max:.2e}")
"""))

    celdas.append(md("""
---
# 10. Conclusiones, lecciones de ingeniería y declaración de uso de IA

### Hallazgos y resultados reales medidos (Google Colab T4)
- **Separación estricta de sesiones:** La validación por sesión completa evitó fugas entre fotogramas correlacionados (`0` cruces de sesión y `0` recortes borrosos sobre `4` clases registradas y `43` imágenes de desconocidos: `21` calibración / `22` prueba).
- **Comparación A/B en validación:** El experimento ganador **`A/B 2 - LR backbone 3e-4`** (`OneCycleLR` + `AdamW`, `dropout=0.35`, `3,160,864` parámetros entrenables) alcanzó **`100.0 %`** de exactitud en validación (`val_loss = 0.0774`, mejor época `6`), superando a *Solo cabeza / Feature Extraction* (`68.4 %`, `val_loss = 0.5664`), *Base - FT parcial* (`val_loss = 0.1583`), *Weight decay 1e-3* (`val_loss = 0.1583`) y *Ruido gaussiano 0.03* (`val_loss = 0.2259`).
- **Evaluación única en prueba (`test`, umbral bloqueado `0.950`):**
  - Exactitud en clasificador cerrado (solo registrados): **`97.44 %` (`38/39`)**.
  - Exactitud en sistema abierto con «Desconocido»: **`81.97 %` (`50/61`)**.
  - Rechazos falsos (FRR): **`5.13 %` (`2/39`)** | Aceptaciones falsas (FAR): **`40.91 %` (`9/22`)** | Confusiones entre registrados aceptados: **`0/37`**.
  - Verificación de exportación y paridad: checkpoint de `16.34 MB` con diferencia máxima `0.00e+00` tras recarga.

### Experiencia iterativa y ajustes clave durante el proyecto
1. **Impacto de accesorios (con lentes vs. sin lentes):** En las primeras pruebas en vivo, quitarse los lentes provocaba caídas bruscas de confianza hasta ser clasificado como «Desconocido», ya que las sesiones iniciales solo contenían fotos con lentes. Al capturar sesiones específicas sin lentes frente a la cámara web en distintos ángulos, la detección se estabilizó tanto con lentes como sin ellos.
2. **Diversidad de escenarios y sesgo de pantalla:** Probar con pocas sesiones o apuntando la cámara a otra pantalla introducía reflejos y confusiones entre clases cercanas. Al sumar `4` sesiones nuevas en escenarios, iluminación y vestimenta distintos (`+86` recortes), la exactitud en sistema abierto subió de `77.05 %` a `81.97 %` y los rechazos falsos bajaron de `15.38 %` a `5.13 %`.
3. **Control del reparto de sesiones (`manifiesto` fijo vs. orden alfabético):** Cuando el autodescubrimiento alfabético envió sesiones recientes o videos largos a `test` en vez de `train`, la exactitud cerrada cayó a `67.91 %`; fijar explícitamente las particiones por sesión y limpiar recortes previos antes de re-extraer restauró el rendimiento (`97.44 %`).
4. **Calibración de «Desconocido» con licencias abiertas:** Con menos de `30` imágenes de no registrados (`27`), el umbral quedaba inestable; incorporar retratos adicionales con licencia abierta (`CC0` / `CC BY` / `CC BY-SA` de Wikimedia Commons) elevó el conjunto a `43` desconocidos y mejoró la calibración.

### Límites de generalización y manejo de datos
- **Límites observados:** Cambios extremos de iluminación, oclusiones parciales, ángulos severos de perfil, reflejos de pantallas y el umbral estricto (`0.950`) frente a desconocidos visualmente cercanos.
- **Manejo y privacidad de datos:** Los videos crudos, recortes, nombres reales (`config/nombres_privados.json`), consentimientos firmados y checkpoints `.pt` permanecen fuera del repositorio público (`.gitignore`) y se eliminarán al cierre del periodo académico según el formato de consentimiento.

### Declaración transparente sobre el uso de IA
- **Herramientas utilizadas:** Asistente de programación con IA (Antigravity / Gemini) como apoyo para estructuración modular en Python (`PyAV`, `ONNX Runtime`, `EfficientNet-B0`, `Gradio`), auditoría de datos y adaptación del cuaderno de clase.
- **Revisión y validación realizada por Carlos Parreño y Nancy Chango:** Validación integral de hiperparámetros, curación y separación de sesiones sin fuga de datos, verificación de consentimientos, ejecución completa en Google Colab T4 y pruebas en vivo en CPU Windows 11.
"""))

    return celdas


def main() -> int:
    ruta = Path("notebooks/entrenamiento.ipynb")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": construir_celdas(),
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with ruta.open("w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
    print(f"Notebook generado: {ruta} ({len(nb['cells'])} celdas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
