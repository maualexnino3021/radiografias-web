"""Convierte tu modelo entrenado (.pth) a ONNX para usarlo en el navegador y VERIFICA que da lo mismo.
Uso (desde la carpeta radiografias-web, con el entorno de imagenes-medicas):
    ..\\imagenes-medicas\\.venv\\Scripts\\python -m pip install onnx onnxruntime
    ..\\imagenes-medicas\\.venv\\Scripts\\python tools\\exportar_onnx.py
Opciones: --pth <ruta del .pth>   --proyecto <carpeta de imagenes-medicas>
Escribe en public/model/: blobs/modelo-<huella>.onnx y modelo.json. El .pth NO se copia ni se sube.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

RAIZ = Path(__file__).resolve().parent.parent
MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
UMBRAL = 0.70
TOLERANCIA_LOGITS = 1e-3


def sha256_de(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def exportar(modelo, size, destino):
    ficticio = torch.zeros(1, 3, size, size)
    args = dict(input_names=["input"], output_names=["logits"], opset_version=17)
    try:
        torch.onnx.export(modelo, ficticio, str(destino), dynamo=False, **args)   # exportador clasico
    except TypeError:                                                              # torch antiguo
        torch.onnx.export(modelo, ficticio, str(destino), **args)


def entradas_de_prueba(size, proyecto, nombre_npz):
    """Entradas aleatorias y, si existen, imagenes reales del conjunto de prueba."""
    rng = np.random.default_rng(0)
    lotes = [rng.normal(0, 1, (1, 3, size, size)).astype(np.float32) for _ in range(10)]
    lotes.append(np.zeros((1, 3, size, size), dtype=np.float32))
    npz = proyecto / "datos" / "medico" / nombre_npz
    if npz.exists():
        imgs = np.load(npz)["test_images"][:50]
        if imgs.ndim == 3:
            for g in imgs:
                x = np.stack([(g.astype(np.float32) / 255 - MEDIA[c]) / STD[c] for c in range(3)])[None]
                lotes.append(x.astype(np.float32))
    return lotes


def verificar(modelo, ruta_onnx, entradas):
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(onnx.load(str(ruta_onnx)))
    sesion = ort.InferenceSession(str(ruta_onnx), providers=["CPUExecutionProvider"])
    peor, distintos = 0.0, 0
    with torch.no_grad():
        for x in entradas:
            esperado = modelo(torch.from_numpy(x)).numpy()
            obtenido = sesion.run(["logits"], {"input": x})[0]
            peor = max(peor, float(np.abs(esperado - obtenido).max()))
            distintos += int(esperado.argmax() != obtenido.argmax())
    return peor, distintos, len(entradas)


def publicar(onnx_temporal, destino, clases, size, pth):
    """Renombra el .onnx con su huella, borra versiones antiguas y escribe modelo.json."""
    sha = sha256_de(onnx_temporal)
    blobs = destino / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    for viejo in blobs.glob("modelo-*.onnx"):
        viejo.unlink()
    nombre = f"modelo-{sha[:12]}.onnx"
    onnx_temporal.replace(blobs / nombre)
    meta = {
        "version": 1,
        "archivo": f"blobs/{nombre}",
        "sha256": sha,
        "bytes": (blobs / nombre).stat().st_size,
        "entrada": "input",
        "salida": "logits",
        "size": int(size),
        "clases": list(clases),
        "umbral": UMBRAL,
        "origen_pth_sha256": sha256_de(pth),
        "fecha_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (destino / "modelo.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proyecto", default=str(RAIZ.parent / "imagenes-medicas"))
    ap.add_argument("--pth", default=None)
    args = ap.parse_args()
    proyecto = Path(args.proyecto).resolve()
    pth = Path(args.pth).resolve() if args.pth else proyecto / "models" / "resnet18_pneumoniamnist_128.pth"
    if not pth.exists():
        raise SystemExit(f"No se encontro el modelo: {pth}\nEntrena primero (python entrenar_medico.py) o usa --pth.")

    ckpt = torch.load(pth, map_location="cpu", weights_only=True)
    if ckpt.get("dataset") != "pneumoniamnist":
        raise SystemExit("Este exportador solo esta preparado para el modelo pneumoniamnist.")
    clases, size = ckpt["clases"], int(ckpt["size"])
    modelo = models.resnet18(weights=None)
    modelo.fc = nn.Linear(modelo.fc.in_features, len(clases))
    modelo.load_state_dict(ckpt["state_dict"])
    modelo.eval()

    destino = RAIZ / "public" / "model"
    destino.mkdir(parents=True, exist_ok=True)
    temporal = destino / "temporal.onnx"
    print("Exportando a ONNX...")
    exportar(modelo, size, temporal)

    nombre_npz = "pneumoniamnist.npz" if size == 28 else f"pneumoniamnist_{size}.npz"
    entradas = entradas_de_prueba(size, proyecto, nombre_npz)
    peor, distintos, n = verificar(modelo, temporal, entradas)
    print(f"Verificacion con {n} entradas: diferencia maxima de logits = {peor:.2e}; "
          f"clase distinta en {distintos} de {n}.")
    if peor > TOLERANCIA_LOGITS or distintos:
        temporal.unlink(missing_ok=True)
        sys.exit("ERROR: el modelo ONNX no coincide con el de PyTorch. No se publico nada.")

    meta = publicar(temporal, destino, clases, size, pth)
    print(f"Listo: {meta['archivo']} ({meta['bytes'] / 1048576:.1f} MB)")
    print("Clases:", meta["clases"], "| entrada:", meta["size"], "px | huella:", meta["sha256"][:12])
    print("Siguiente paso: python tools/revisar_antes_de_subir.py")


if __name__ == "__main__":
    main()
