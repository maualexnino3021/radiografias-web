"""Crea imagenes de prueba en ESCALA DE GRISES (PNG, 8 bits) desde el conjunto de prueba de PneumoniaMNIST.
Escribe en ejemplos\ (esa carpeta esta en .gitignore: no se sube a GitHub).
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--proyecto", default=str(RAIZ.parent / "imagenes-medicas"))
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--cuantas", type=int, default=5, help="imagenes por clase")
args = ap.parse_args()

nombre = "pneumoniamnist.npz" if args.size == 28 else f"pneumoniamnist_{args.size}.npz"
ruta = Path(args.proyecto) / "datos" / "medico" / nombre
if not ruta.exists():
    raise SystemExit(f"No se encontro: {ruta}")

datos = np.load(ruta)
imgs, etiquetas = datos["test_images"], datos["test_labels"].ravel()
salida = RAIZ / "ejemplos"
salida.mkdir(exist_ok=True)

nombres = {0: "normal", 1: "neumonia"}
contador = {0: 0, 1: 0}
for im, e in zip(imgs, etiquetas):
    e = int(e)
    if contador[e] >= args.cuantas:
        continue
    Image.fromarray(im.astype("uint8"), "L").save(salida / f"{nombres[e]}_{contador[e] + 1}.png")
    contador[e] += 1

print(f"Listo: {sum(contador.values())} imagenes en {salida}")
