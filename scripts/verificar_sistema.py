"""Suite integral de verificación offline del sistema (sin cv2, PyAV, YOLO ONNX, EfficientNet-B0 y FPS en CPU)."""

from __future__ import annotations

import ast
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import av
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision import datasets

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.capturar_rostros import (
    extraer_desde_manifiesto,
    generar_manifiesto_desde_carpeta,
)
from scripts.preparar_notebooks_entrega import sanitizar_notebook
from src.app import MotorReconocimientoEnVivo
from src.auditoria import EntradaManifiesto, validar_y_asignar_sesiones
from src.config import DEFAULT_DETECTOR_PATH, IMG_SIZE, MEAN, RESIZE_SIZE, STD
from src.detector import DetectorRostrosYOLO, recortar_rostro_con_margen
from src.reconocedor import (
    ReconocedorPersonas,
    construir_modelo_efficientnet,
    construir_transformaciones,
)


def verificar_cero_cv2() -> None:
    """Verifica con AST y `pip list` que no existe uso ni instalación de cv2/opencv."""
    archivos_py = list((ROOT_DIR / "src").glob("*.py")) + list((ROOT_DIR / "scripts").glob("*.py"))
    for archivo in archivos_py:
        arbol = ast.parse(archivo.read_text(encoding="utf-8"), filename=str(archivo))
        for nodo in ast.walk(arbol):
            if isinstance(nodo, ast.Import):
                for alias in nodo.names:
                    if alias.name.split(".")[0] == "cv2":
                        raise AssertionError(f"Import prohibido `cv2` encontrado en {archivo}")
            elif isinstance(nodo, ast.ImportFrom):
                if nodo.module and nodo.module.split(".")[0] == "cv2":
                    raise AssertionError(f"Import prohibido `cv2` encontrado en {archivo}")

    res = subprocess.run(
        [sys.executable, "-m", "pip", "list"],
        capture_output=True,
        text=True,
        check=True,
    )
    for linea in res.stdout.splitlines():
        if "opencv" in linea.lower():
            raise AssertionError(f"Paquete OpenCV encontrado en entorno: {linea}")
    print("[OK] Cero importaciones de `cv2` y cero paquetes `opencv` en .venv.")


def crear_video_pyav_desde_imagen(
    ruta_video: Path,
    imagen_base: Image.Image,
    num_cuadros: int = 12,
    desplazamiento_max: int = 16,
    tamano: tuple[int, int] = (640, 480),
) -> None:
    """Codifica un video MP4 de prueba usando exclusivamente PyAV."""
    ruta_video.parent.mkdir(parents=True, exist_ok=True)
    w, h = tamano
    fondo_base = imagen_base.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    with av.open(str(ruta_video), mode="w") as cont:
        stream = cont.add_stream("mpeg4", rate=12)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for i in range(num_cuadros):
            dx = int((i - num_cuadros / 2) * (desplazamiento_max / max(1, num_cuadros)))
            lienzo = Image.new("RGB", (w, h), (30 + (i * 7) % 60, 45, 65))
            lienzo.paste(fondo_base, (dx, 0))
            frame = av.VideoFrame.from_image(lienzo)
            for pkt in stream.encode(frame):
                cont.mux(pkt)
        for pkt in stream.encode():
            cont.mux(pkt)


def construir_escena_sintetica_si_falta(ruta_img: Path) -> Image.Image:
    """Genera escena limpia de respaldo si no existe imagen grupal descargada."""
    if ruta_img.is_file():
        return Image.open(ruta_img).convert("RGB")
    img = Image.new("RGB", (640, 480), (215, 220, 225))
    d = ImageDraw.Draw(img)
    for idx, cx in enumerate([130, 320, 510]):
        d.ellipse([cx - 55, 130, cx + 55, 270], fill=(225 - idx * 15, 185 - idx * 10, 160))
        d.ellipse([cx - 28, 175, cx - 10, 192], fill=(40, 30, 25))
        d.ellipse([cx + 10, 175, cx + 28, 192], fill=(40, 30, 25))
        d.arc([cx - 22, 215, cx + 22, 242], start=10, end=170, fill=(130, 60, 60), width=3)
    ruta_img.parent.mkdir(parents=True, exist_ok=True)
    img.save(ruta_img, format="JPEG", quality=95)
    return img


def main() -> int:
    verificar_cero_cv2()

    if not DEFAULT_DETECTOR_PATH.is_file():
        raise FileNotFoundError(
            f"Falta el detector ONNX en {DEFAULT_DETECTOR_PATH}. Ejecuta `scripts/descargar_detector.py`."
        )

    detector = DetectorRostrosYOLO(DEFAULT_DETECTOR_PATH, umbral_conf=0.35)
    base_prueba = ROOT_DIR / "data" / "prueba_codigo_sintetica"
    if (base_prueba / "dataset_test").exists():
        shutil.rmtree(base_prueba / "dataset_test")

    ruta_grupal = base_prueba / "escena_multicara.jpg"
    img_grupal = construir_escena_sintetica_si_falta(ruta_grupal)
    dets_grupales = detector.detectar(img_grupal, umbral_conf=0.35)
    print(f"[OK] Detección multicara sobre {ruta_grupal.name}: {len(dets_grupales)} rostro(s) detectado(s).")
    if len(dets_grupales) < 3:
        raise AssertionError(
            f"Se esperaban >= 3 rostros detectados en prueba multicara y se detectaron {len(dets_grupales)}."
        )

    # Extraer 4 recortes individuales de la foto grupal para simular 4 identidades en videos sintéticos PyAV
    recortes_identidad: List[Image.Image] = []
    for det in dets_grupales[:5]:
        rec = recortar_rostro_con_margen(img_grupal, det.caja, margen=0.25, tamano_guardado=256)
        if rec is not None:
            recortes_identidad.append(rec)
    assert len(recortes_identidad) >= 4, "No hay suficientes recortes individuales para prueba."

    # Preparar videos PyAV con sesiones separadas (s01 train, s02 val, s03 test) + no autorizado + multicara + desconocidos
    videos_dir = base_prueba / "videos"
    filas_manifiesto = []
    clases_test = ["persona_01", "persona_02", "persona_03"]
    particiones = [("s01", "train"), ("s02", "val"), ("s03", "test")]
    for idx_c, cid in enumerate(clases_test):
        cara = recortes_identidad[idx_c]
        for ses, part in particiones:
            lienzo = Image.new("RGB", (640, 480), (45 + idx_c * 35, 60 + len(part) * 15, 95))
            cara_red = cara.resize((220, 220), Image.Resampling.BILINEAR)
            lienzo.paste(cara_red, (210, 120))
            vpath = videos_dir / cid / f"{ses}.mp4"
            crear_video_pyav_desde_imagen(vpath, lienzo, num_cuadros=10)
            filas_manifiesto.append(
                {
                    "ruta_video": str(vpath),
                    "id_persona": cid,
                    "id_sesion": ses,
                    "particion": part,
                    "autorizado": "true",
                    "es_registrado": "true",
                    "notas": "Prueba tecnica sintetica PyAV",
                }
            )

    # Clip sin autorización (debe omitirse)
    v_no_aut = videos_dir / "no_autorizado.mp4"
    crear_video_pyav_desde_imagen(v_no_aut, recortes_identidad[0], num_cuadros=6)
    filas_manifiesto.append(
        {
            "ruta_video": str(v_no_aut),
            "id_persona": "persona_01",
            "id_sesion": "s99",
            "particion": "test",
            "autorizado": "false",
            "es_registrado": "true",
            "notas": "Sin autorizacion - debe omitirse",
        }
    )

    # Clip multicara asignado a persona_01 (debe descartar los cuadros con >1 cara)
    v_multi = videos_dir / "multicara.mp4"
    crear_video_pyav_desde_imagen(v_multi, img_grupal, num_cuadros=6)
    filas_manifiesto.append(
        {
            "ruta_video": str(v_multi),
            "id_persona": "persona_01",
            "id_sesion": "s04",
            "particion": "train",
            "autorizado": "true",
            "es_registrado": "true",
            "notas": "Multicara - debe enviarse a revision y no etiquetarse automatico",
        }
    )

    # Desconocidos en calibración y prueba
    for unk_id, part, ses, rec_u in [
        ("desconocido_01", "calibracion", "u_s01", recortes_identidad[3]),
        ("desconocido_02", "prueba", "u_s02", recortes_identidad[min(4, len(recortes_identidad) - 1)]),
    ]:
        lienzo_u = Image.new("RGB", (640, 480), (80, 70, 60))
        lienzo_u.paste(rec_u.resize((220, 220), Image.Resampling.BILINEAR), (210, 120))
        v_u = videos_dir / f"{unk_id}.mp4"
        crear_video_pyav_desde_imagen(v_u, lienzo_u, num_cuadros=8)
        filas_manifiesto.append(
            {
                "ruta_video": str(v_u),
                "id_persona": unk_id,
                "id_sesion": ses,
                "particion": part,
                "autorizado": "true",
                "es_registrado": "false",
                "notas": "No registrado sintetico",
            }
        )

    manifiesto_csv = base_prueba / "manifiesto_prueba.csv"
    with manifiesto_csv.open("w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(
            fh,
            fieldnames=[
                "ruta_video",
                "id_persona",
                "id_sesion",
                "particion",
                "autorizado",
                "es_registrado",
                "notas",
            ],
        )
        escritor.writeheader()
        escritor.writerows(filas_manifiesto)

    ds_dir = base_prueba / "dataset_test"
    reporte = extraer_desde_manifiesto(
        manifiesto_csv=manifiesto_csv,
        dir_faces=ds_dir / "faces",
        dir_unknowns=ds_dir / "unknowns",
        dir_privado=ds_dir / "privado",
        ruta_detector=DEFAULT_DETECTOR_PATH,
        intervalo_segundos=0.15,
        umbral_conf=0.35,
        umbral_nitidez=5.0,
        modo_multicara="revisar",
        permitir_provisional=False,
        empaquetar_colab=True,
    )
    assert len(reporte["cruces_sesiones"]) == 0, "Hubo cruce de sesiones en la extracción."
    assert len(reporte["validacion_manifiesto"]["omitidas_no_autorizadas"]) == 1, "No omitió video sin autorización."
    assert reporte["validacion_manifiesto"]["descartados_multicara"] > 0, "No filtró cuadros multicara."
    assert Path(reporte["dataset_colab_zip"]).is_file(), "No se generó dataset_para_colab.zip."
    print("[OK] Extracción PyAV + validación de sesiones + omisión no autorizado + filtro multicara + ZIP Colab.")

    # Probar también autodescubrimiento y extracción desde carpeta de fotos
    fotos_raiz = base_prueba / "fotos_sesiones_test"
    if fotos_raiz.exists():
        shutil.rmtree(fotos_raiz)
    for ses in ("s01", "s02", "s03"):
        d_s = fotos_raiz / "persona_foto" / ses
        d_s.mkdir(parents=True, exist_ok=True)
        lienzo_f = Image.new("RGB", (480, 480), (60, 80, 110))
        lienzo_f.paste(recortes_identidad[0].resize((220, 220), Image.Resampling.BILINEAR), (130, 120))
        lienzo_f.save(d_s / f"foto_{ses}.jpg", format="JPEG")
    man_fotos = base_prueba / "manifiesto_fotos.csv"
    generar_manifiesto_desde_carpeta(fotos_raiz, man_fotos, autorizado=True)
    ds_fotos_dir = base_prueba / "dataset_fotos_test"
    rep_fotos = extraer_desde_manifiesto(
        manifiesto_csv=man_fotos,
        dir_faces=ds_fotos_dir / "faces",
        dir_unknowns=ds_fotos_dir / "unknowns",
        dir_privado=ds_fotos_dir / "privado",
        ruta_detector=DEFAULT_DETECTOR_PATH,
        umbral_conf=0.35,
        umbral_nitidez=5.0,
        permitir_provisional=False,
    )
    assert rep_fotos["validacion_manifiesto"]["total_recortes_guardados"] == 3
    print("[OK] Autodescubrimiento y extracción desde carpetas de fotos verificados.")

    # Verificar rechazo de persona con una sola sesión y modo provisional explícito
    entradas_1_sesion = [
        EntradaManifiesto(
            ruta_video=videos_dir / "persona_01" / "s01.mp4",
            id_persona="persona_01",
            id_sesion="s01",
            particion="train",
            autorizado=True,
            es_registrado=True,
        )
    ]
    rechazada = False
    try:
        validar_y_asignar_sesiones(entradas_1_sesion, permitir_provisional=False)
    except ValueError:
        rechazada = True
    assert rechazada, "Debía rechazar persona con una sola sesión cuando permitir_provisional=False."
    val_prov = validar_y_asignar_sesiones(entradas_1_sesion, permitir_provisional=True)
    assert val_prov["es_division_provisional"] is True, "Debía marcar división como provisional."
    print("[OK] Regla de sesión única (bloqueo estricto vs división provisional) verificada.")

    # Entrenamiento corto de verificación (2 épocas) y exportación de checkpoint de prueba
    tf_tr, tf_ev = construir_transformaciones(IMG_SIZE, RESIZE_SIZE, augment=True)
    ds_tr = datasets.ImageFolder(ds_dir / "faces" / "train", transform=tf_tr)
    loader_tr = DataLoader(ds_tr, batch_size=4, shuffle=True)
    modelo = construir_modelo_efficientnet(len(ds_tr.classes), pretrained=False, dropout=0.2)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    modelo.train()
    for _ in range(2):
        for xb, yb in loader_tr:
            opt.zero_grad()
            loss = crit(modelo(xb), yb)
            loss.backward()
            opt.step()
    modelo.eval()

    ckpt_prueba = base_prueba / "ckpt_prueba.pt"
    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "arch": "efficientnet_b0",
            "classes": list(ds_tr.classes),
            "img_size": IMG_SIZE,
            "resize_size": RESIZE_SIZE,
            "mean": MEAN,
            "std": STD,
            "dropout": 0.2,
            "detector_version": "yolov8n-face-lindevs (ONNX)",
            "crop_margin": 0.20,
            "threshold_unknown": 0.65,
        },
        ckpt_prueba,
    )

    rec_app = ReconocedorPersonas(ckpt_prueba)
    img_test_sample, _ = datasets.ImageFolder(ds_dir / "faces" / "test")[0]
    with torch.inference_mode():
        p_orig = modelo(tf_ev(img_test_sample).unsqueeze(0)).softmax(1)[0]
    res_rec = rec_app.clasificar_lote([img_test_sample])[0]
    diff = max(abs(float(p_orig[i].item()) - res_rec.probabilidades[c]) for i, c in enumerate(ds_tr.classes))
    assert diff < 1e-5, f"Paridad fallida tras recarga: {diff}"
    print(f"[OK] Paridad checkpoint <-> ReconocedorPersonas verificada (diff={diff:.2e}).")

    # Construir escena realista 640x480 con 1 rostro y con 3 rostros simultáneos a escala webcam
    escena_1_pil = Image.new("RGB", (640, 480), (45, 55, 70))
    escena_1_pil.paste(recortes_identidad[0].resize((180, 180), Image.Resampling.BILINEAR), (230, 140))
    frame_1_np = np.asarray(escena_1_pil)

    escena_3_pil = Image.new("RGB", (640, 480), (45, 55, 70))
    for i_pos, px in enumerate([50, 255, 460]):
        escena_3_pil.paste(recortes_identidad[i_pos].resize((130, 130), Image.Resampling.BILINEAR), (px, 165))
    frame_3_np = np.asarray(escena_3_pil)

    # Probar app sin checkpoint (degradación elegante)
    motor_sin_ckpt = MotorReconocimientoEnVivo(
        ruta_detector=DEFAULT_DETECTOR_PATH,
        ruta_checkpoint=base_prueba / "no_existe.pt",
    )
    assert motor_sin_ckpt.reconocedor is None
    out_sin_ckpt, msg_sin_ckpt = motor_sin_ckpt.procesar_cuadro(frame_3_np)
    assert out_sin_ckpt is not None and ("Falta checkpoint" in msg_sin_ckpt or "Checkpoint ausente" in msg_sin_ckpt)
    print("[OK] Manejo de ausencia de checkpoint verificado.")

    # Probar app con checkpoint cargado: 0 rostros, 1 rostro y 3 rostros simultáneos
    motor_vivo = MotorReconocimientoEnVivo(
        ruta_detector=DEFAULT_DETECTOR_PATH,
        ruta_checkpoint=ckpt_prueba,
    )
    negro_np = np.zeros((480, 640, 3), dtype=np.uint8)
    _, msg_cero = motor_vivo.procesar_cuadro(negro_np)
    assert "Rostros en cuadro: 0" in msg_cero
    print("[OK] Caso 0 rostros verificado.")

    _, msg_uno = motor_vivo.procesar_cuadro(frame_1_np)
    assert "Rostros en cuadro: 1" in msg_uno
    print("[OK] Caso 1 rostro verificado.")

    _, msg_tres = motor_vivo.procesar_cuadro(frame_3_np)
    assert "Rostros en cuadro: 3" in msg_tres
    print("[OK] Caso 3 rostros simultáneos verificado.")

    # Benchmark sostenido en CPU: 1 rostro (60 cuadros) y 3 rostros simultáneos (60 cuadros)
    n_bench = 60
    for _ in range(5):
        motor_vivo.procesar_cuadro(frame_1_np)
    t0 = time.perf_counter()
    for _ in range(n_bench):
        motor_vivo.procesar_cuadro(frame_1_np)
    fps_1 = n_bench / (time.perf_counter() - t0)

    for _ in range(5):
        motor_vivo.procesar_cuadro(frame_3_np)
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _, msg_multi = motor_vivo.procesar_cuadro(frame_3_np)
    dt_3 = time.perf_counter() - t0
    fps_3 = n_bench / dt_3
    print(f"[BENCHMARK CPU] 1 rostro (640x480, cada_n=1): {fps_1:.2f} FPS")
    print(f"[BENCHMARK CPU] 3 rostros en lote (640x480, cada_n=1, {n_bench} cuadros en {dt_3:.2f}s): {fps_3:.2f} FPS")
    print(f"Último estado en vivo: {msg_multi}")

    if fps_3 < 10.0:
        motor_stride2 = MotorReconocimientoEnVivo(
            ruta_detector=DEFAULT_DETECTOR_PATH,
            ruta_checkpoint=ckpt_prueba,
            cada_n_cuadros=2,
        )
        for _ in range(5):
            motor_stride2.procesar_cuadro(frame_3_np)
        t0 = time.perf_counter()
        for _ in range(n_bench):
            _, msg_s2 = motor_stride2.procesar_cuadro(frame_3_np)
        fps_s2 = n_bench / (time.perf_counter() - t0)
        print(f"[BENCHMARK CPU] 3 rostros (640x480, cada_n=2): {fps_s2:.2f} FPS mostrados | {msg_s2}")

    # Validar notebook JSON y sanitización pública/privada
    nb_path = ROOT_DIR / "notebooks" / "entrenamiento.ipynb"
    if nb_path.is_file():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx_celda, celda in enumerate(nb["cells"]):
            if celda["cell_type"] == "code":
                ast.parse("".join(celda["source"]), filename=f"entrenamiento.ipynb#cell_{idx_celda}")
        print(f"[OK] Sintaxis verificada en {len(nb['cells'])} celdas de {nb_path.name}.")

        nb_priv_sim = base_prueba / "nb_privado_simulado.ipynb"
        nb_pub_sim = base_prueba / "nb_publico_simulado.ipynb"
        nb_sim = json.loads(nb_path.read_text(encoding="utf-8"))
        nb_sim["cells"][2]["outputs"] = [
            {"output_type": "display_data", "data": {"image/png": "iVBORw0KGgo=", "text/plain": ["<Figure>"]}, "metadata": {}}
        ]
        nb_priv_sim.write_text(json.dumps(nb_sim, ensure_ascii=False), encoding="utf-8")
        res_san = sanitizar_notebook(nb_priv_sim, nb_pub_sim)
        assert res_san["contiene_imagenes_en_json"] is False and res_san["imagenes_eliminadas"] == 1
        print("[OK] Sanitizador de copia pública/privada verificado (0 imágenes en JSON).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
