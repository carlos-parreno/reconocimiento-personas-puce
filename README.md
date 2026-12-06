# Sistema Académico de Reconocimiento de Personas en Vivo con Transfer Learning

- **Equipo:** Carlos Parreño y Nancy Chango — Séptimo A, Carrera de Sistemas de Información, PUCE Sede Ambato
- **Asignatura:** Análisis, Procesamiento y Aplicación de Inteligencia Artificial
- **Docente:** Ing. Alex Mora Parra, Mgtr.
- **Python verificado:** `3.14.7` (Windows 11, CPU AMD64)

---

## 1. Flujo de cuatro etapas en vivo (sin `cv2`)

```text
Captura local (Gradio webcam)
   │
   ▼
Detección facial y recorte con margen (src/detector.py -> YOLOv8n-face ONNX + PIL)
   │
   ▼
Clasificación en lote + umbral «Desconocido» (src/reconocedor.py -> EfficientNet-B0)
   │
   ▼
Visualización en tiempo real (src/app.py -> cajas, nombre/Desconocido, confianza y FPS)
```

- **Cero código con `cv2` ni instalación de OpenCV:** la decodificación de videos locales se realiza con **PyAV (`av`)**, la detección facial corre sobre **ONNX Runtime** (`CPUExecutionProvider`), el recorte/anotación usa **Pillow (`PIL`)** y la cámara web local corre en **Gradio**.
- **Separación entrenamiento ↔ inferencia:** el ajuste fino se ejecuta en Google Colab con GPU (`notebooks/entrenamiento.ipynb`, botón **«Entrenar modelo en Colab»**), y el checkpoint `.pt` resultante se importa en la app local mediante **«Cargar modelo / Iniciar cámara»** o colocándolo en `models/privado/reconocedor_efficientnet_b0.pt`.

---

## 2. Arquitectura y modelos utilizados

| Componente | Modelo y pesos | Origen / Licencia | Contrato I/O |
|---|---|---|---|
| **Detector de rostros** | `YOLOv8n-face` (entrenado en WIDERFace, export ONNX) | [lindevs/yolov8-face](https://github.com/lindevs/yolov8-face) (`AGPL-3.0`), SHA-256 `8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414` (`12,250,955` bytes) | Entrada `images: float32 [1, 3, 640, 640]` RGB en `[0,1]` con letterbox `(114,114,114)`; salida `output0: float32 [1, 5, 8400]` (`cx, cy, w, h, conf`) + NMS |
| **Clasificador** | `torchvision.models.efficientnet_b0` (`EfficientNet_B0_Weights.IMAGENET1K_V1`) | `torchvision` (ImageNet-1K) | Entrada `224 × 224` RGB (`Resize(256)` + `CenterCrop(224)` + normalización ImageNet); cabeza nueva `Linear(1280, N)` |

### ¿Por qué EfficientNet-B0 para CPU?
`EfficientNet-B0` combina bloques `MBConv` con convoluciones separables en profundidad y atención *Squeeze-and-Excitation* en ~5.3M parámetros (~0.39B MACs), logrando mayor exactitud base en ImageNet (`77.7 %`) con menor costo de inferencia que ResNet-18/50. El vector de `1280` dimensiones previo a `classifier` puede reutilizarse como representación facial en comparaciones futuras (por ejemplo, frente a FaceNet con similitud coseno).

---

## 3. Instalación reproducible en Windows (PowerShell desde clon limpio)

```powershell
# 1. Clonar el repositorio e ingresar al directorio
git clone https://github.com/carlos-parreno/reconocimiento-personas-puce.git
cd reconocimiento-personas-puce

# 2. Crear y activar entorno virtual con Python 3.14.x
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Instalar dependencias fijadas (sin OpenCV)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Descargar los pesos ONNX verificables del detector de rostros
python scripts/descargar_detector.py
```

### Cómo descargar y ubicar el checkpoint entrenado (carpeta privada del docente)
1. Ingresa a la carpeta compartida de Google Drive restringida al docente.
2. Descarga `reconocedor_efficientnet_b0.pt` y el archivo de mapeo `nombres_privados.json` (si aplica autorización local).
3. Colócalos en:
   - `models/privado/reconocedor_efficientnet_b0.pt`
   - `config/nombres_privados.json` (opcional; si no existe, usa `config/nombres_ejemplo.json` o los IDs del checkpoint).

---

## 4. Uso de la extracción local, entrenamiento y aplicación en vivo

### Paso A: Extraer y auditar sesiones localmente (Fase 1)
Acepta **videos** (decodificados con PyAV), **fotos sueltas** o **carpetas por sesión** (`<raiz>/<id_persona>/<id_sesion>/`).
1. Completa un manifiesto CSV siguiendo `config/manifiesto_esquema_ejemplo.csv` asegurando **sesiones completas independientes** por persona para `train`, `val` y `test` y `autorizado=true`.
2. Ejecuta con manifiesto o autodescubriendo carpetas de sesiones y empaquetando un `.zip` listo para Colab:
```powershell
python scripts/capturar_rostros.py --manifiesto data/privado/manifiesto_sesiones.csv --empaquetar-colab
# O desde carpetas <raiz>/<id_persona>/<id_sesion>/ (solo si ya cuentan con consentimientos firmados):
python scripts/capturar_rostros.py --autodescubrir-raiz data/raw_videos --autorizar-autodescubiertos --empaquetar-colab
```
Si una persona solo dispone de una sesión grabada, el script detendrá la extracción e informará qué particiones faltan (salvo pruebas técnicas con `--permitir-provisional`).

### Paso B: Entrenar en Google Colab con GPU T4 (Fase 2)
Abre `notebooks/entrenamiento.ipynb` en Google Colab con acelerador **GPU (T4)**, sube `data/privado/dataset_para_colab.zip` (al almacenamiento de la sesión `/content/dataset_para_colab.zip` o a `MyDrive/PUCE_Reconocimiento_Personas/`) y ejecuta las 10 secciones. El notebook descomprime el ZIP en SSD local automáticamente, entrena los 5 experimentos A/B, calibra el umbral en validación, evalúa una vez en test, genera Grad-CAM y exporta `reconocedor_efficientnet_b0.pt`.

Para generar la copia pública limpia desde el notebook privado ejecutado:
```powershell
python scripts/preparar_notebooks_entrega.py --privado notebooks/privado/entrenamiento_ejecutado.ipynb --publico notebooks/entrenamiento.ipynb
```

### Paso C: Iniciar la aplicación en vivo (Fase 3)
```powershell
python src/app.py --checkpoint models/privado/reconocedor_efficientnet_b0.pt --detector models/detector/yolov8n-face.onnx
```
Argumentos configurables: `--umbral`, `--nombres`, `--usar-nombre-pila`, `--cada-n-cuadros`, `--colab-url`, `--host`, `--puerto`.

---

## 5. Resultados medidos y verificación

### A. Entrenamiento y evaluación en Google Colab T4 (`EfficientNet-B0`)
- **Dataset auditado:** `4` clases registradas (`persona_01` `182` recortes, `persona_02` `287`, `persona_03` `79`, `persona_04` `76`) + **`43` imágenes de no registrados** (`21` calibración / `22` prueba, incluyendo `16` retratos con licencia abierta `CC0`/`CC BY`/`CC BY-SA` de Wikimedia Commons), **`0` cruces de sesiones** y **`0` recortes borrosos**.
- **Comparación A/B en validación:**

| Experimento | Modo | Mejor época | `val_loss` | `val_acc` |
|---|---|---|---|---|
| **`A/B 2 - LR backbone 3e-4` (ganador)** | FT parcial (`3,160,864` params) | `8` | **`0.0422`** | **`100.0 %`** |
| `A/B 3 - Weight decay 1e-3` | FT parcial (`3,160,864` params) | `8` | `0.1424` | `100.0 %` |
| `Base - FT parcial` (`lr_backbone=1e-4`) | FT parcial (`3,160,864` params) | `8` | `0.1425` | `100.0 %` |
| `A/B 4 - Ruido gaussiano 0.03` | FT parcial (`3,160,864` params) | `12` | `0.2385` | `97.4 %` (`100.0 %` ép. 5) |
| `A/B 1 - Solo cabeza (FE)` | Backbone congelado (`5,124` params) | `9` | `0.5880` | `60.5 %` |

- **Evaluación única en `test` (umbral bloqueado `0.925`):**
  - **Exactitud del clasificador cerrado (solo registrados):** **`100.00 %` (`39/39`)**
  - **Exactitud del sistema abierto con «Desconocido»:** **`88.52 %` (`54/61`)**
  - **Rechazos falsos (FRR):** **`2.56 %` (`1/39`)** | **Aceptaciones falsas (FAR):** **`27.27 %` (`6/22`)** | **Confusiones entre registrados aceptados:** **`0/38`**
  - **Paridad de exportación:** checkpoint de `16.34 MB`, diferencia máxima tras recarga `0.00e+00`.

### B. Rendimiento técnico en CPU local (Windows 11, `640×480`)
- Verificación integral (`scripts/verificar_sistema.py`): `0` importaciones `cv2`, `0` paquetes `opencv` instalados, `4` rostros detectados en prueba multicara (`escena_multicara.jpg`), `0` cruces de sesión y sanitizador público verificado (`0` imágenes en JSON).
- **1 rostro en cuadro (`--cada-n-cuadros 1`):** `9.45 FPS` reales medidos en CPU.
- **3 rostros simultáneos en lote (`--cada-n-cuadros 1`):** `7.03 FPS` reales medidos en CPU (`7.2 FPS` reloj real).
- **3 rostros simultáneos con asociación por IoU (`--cada-n-cuadros 2`):** `7.91 FPS` mostrados (`8.3 FPS` reloj real, `17.5 inf/s` de clasificador).
*(Optimizaciones activas en CPU: `allow_spinning=0` con 6 hilos en ONNX Runtime, `torch.set_num_threads(6)`, `channels_last` y traza congelada en PyTorch).*

### C. Capturas de la aplicación y resultados en Colab

- **Interfaz Gradio — Reconocimiento en vivo (rostro pixelado por privacidad, `9.7 FPS`):**

  ![Detección en vivo](assets/capturas/demo_vivo.jpg)

- **Interfaz Gradio — Rechazo de «Desconocido» (retrato con licencia abierta Wikimedia Commons):**

  ![Rechazo de Desconocido](assets/capturas/demo_desconocido.jpg)

- **Curvas del modelo ganador (`A/B 2 - LR backbone 3e-4`) y calibración FAR/FRR en Google Colab T4:**

  ![Curvas de entrenamiento A/B 2](assets/capturas/colab_ab2.jpg)

  ![Curva de calibración FAR/FRR](assets/capturas/colab_metricas.png)

---

## 6. Privacidad, ética y limitaciones

- **Privacidad en Git:** `.gitignore` excluye videos (`.mp4`, `.mov`, etc.), recortes (`data/faces/`, `data/unknowns/`, `data/privado/`), consentimientos (`*consentimiento*.pdf`), pesos y checkpoints (`.pt`, `.onnx`, `models/`), correspondencia privada de identidades (`config/nombres_privados.json`) y la copia privada ejecutada (`notebooks/privado/`).
- **Dos copias del notebook:** la copia privada contiene muestras visuales reales y Grad-CAM para evaluación del docente; la copia pública en GitHub se ejecuta/sanitiza con `MODO_PUBLICO = True` sin rostros ni rutas privadas.
- **Consentimiento y eliminación:** todos los participantes autorizan explícitamente su participación con fines exclusivamente académicos y los datos biométricos se eliminan al cierre del periodo académico.
- **Limitaciones:** sensibilidad ante iluminación extrema, oclusiones parciales, ángulos severos de perfil y tamaño reducido de personas distintas en calibración de desconocidos.

---

## 7. Declaración transparente sobre el uso de IA

- **Herramientas utilizadas:** Asistente de programación con IA (Antigravity / Gemini) como apoyo para la estructuración modular en Python (`PyAV`, `ONNX Runtime`, `EfficientNet-B0`, `Gradio`), auditoría de datos y adaptación del cuaderno de clase.
- **Revisión y validación del equipo (Carlos Parreño y Nancy Chango):** Validación integral de hiperparámetros, curación y separación de sesiones sin fuga de datos, verificación de consentimientos, ejecución completa en Google Colab T4 y pruebas en vivo en CPU Windows 11.
