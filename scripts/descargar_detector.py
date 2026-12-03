"""Descarga y verifica los pesos ONNX de YOLOv8n-face desde fuente pública verificable."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DEFAULT_DETECTOR_PATH
from src.detector import DETECTOR_METADATA, DetectorRostrosYOLO


def descargar_archivo(url: str, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    curl_exe = Path(r"C:\WINDOWS\system32\curl.exe")
    if os.name == "nt" and curl_exe.is_file():
        res = subprocess.run(
            [
                str(curl_exe),
                "-4",
                "--http1.1",
                "-L",
                "--fail",
                "--retry",
                "5",
                "--retry-delay",
                "2",
                "-o",
                str(destino),
                url,
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and destino.is_file() and destino.stat().st_size > 0:
            return
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "PUCE-Ambato-ReconocimientoPersonas/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, destino.open("wb") as out:
        while True:
            bloque = resp.read(1024 * 256)
            if not bloque:
                break
            out.write(bloque)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Descarga YOLOv8n-face en formato ONNX y verifica su contrato entrada/salida."
    )
    parser.add_argument(
        "--destino",
        type=Path,
        default=DEFAULT_DETECTOR_PATH,
        help="Ruta local de salida del modelo ONNX.",
    )
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="Re-descargar incluso si el archivo ya existe.",
    )
    args = parser.parse_args()

    urls = [
        DETECTOR_METADATA["fuente_primaria"],
        DETECTOR_METADATA["fuente_respaldo"],
    ]

    if not args.destino.is_file() or args.forzar:
        ultimo_error: Exception | None = None
        for url in urls:
            try:
                print(f"Descargando detector facial desde: {url}")
                descargar_archivo(url, args.destino)
                print(f"Descarga completada: {args.destino} ({args.destino.stat().st_size:,} bytes)")
                break
            except Exception as exc:  # pragma: no cover - respaldo en red
                ultimo_error = exc
                print(f"Fallo al descargar desde {url}: {exc}")
                if args.destino.exists():
                    args.destino.unlink()
        else:
            raise RuntimeError(f"No fue posible descargar el detector facial: {ultimo_error}")
    else:
        print(f"El modelo ya existe en {args.destino}. Validando contrato...")

    detector = DetectorRostrosYOLO(args.destino)
    meta_path = args.destino.parent / "detector_metadata_verificada.json"
    detector.guardar_metadata_verificada(meta_path)
    print(json.dumps(detector.metadata_contrato(), indent=2, ensure_ascii=False))
    print(f"Metadatos verificados guardados en: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
