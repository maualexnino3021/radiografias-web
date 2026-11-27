"""Servidor local para probar la web con las MISMAS cabeceras de seguridad que Vercel.
Uso:  python tools/servir_local.py            ->  http://127.0.0.1:8000
      python tools/servir_local.py --puerto 9000
- Solo escucha en 127.0.0.1: otros equipos de tu red no pueden entrar.
- Lee las cabeceras de vercel.json, asi lo que pruebas aqui es lo que se despliega.
- Solo sirve archivos de la carpeta public/ y no lista directorios.
"""
import argparse
import json
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PUBLICO = RAIZ / "public"
TIPOS = {
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8", ".wasm": "application/wasm",
    ".onnx": "application/octet-stream", ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon",
}


def cargar_reglas():
    """Convierte las reglas 'headers' de vercel.json en (expresion regular, [(clave, valor)])."""
    config = json.loads((RAIZ / "vercel.json").read_text(encoding="utf-8"))
    reglas = []
    for regla in config.get("headers", []):
        partes = regla["source"].split("(.*)")
        patron = "^" + ".*".join(re.escape(p) for p in partes) + "$"
        reglas.append((re.compile(patron), [(h["key"], h["value"]) for h in regla["headers"]]))
    return reglas


class Manejador(SimpleHTTPRequestHandler):
    reglas = cargar_reglas()

    def guess_type(self, path):
        # Tipos fijados a mano: en Windows el registro puede dar tipos incorrectos para .mjs o .wasm.
        return TIPOS.get(Path(str(path)).suffix.lower(), "application/octet-stream")

    def end_headers(self):
        ruta = self.path.split("?", 1)[0]
        puestas = set()
        for patron, cabeceras in self.reglas:
            if patron.match(ruta):
                for clave, valor in cabeceras:
                    if clave.lower() == "strict-transport-security":
                        continue          # HSTS solo tiene sentido con https
                    self.send_header(clave, valor)
                    puestas.add(clave.lower())
        if "cache-control" not in puestas:
            self.send_header("Cache-Control", "no-store")   # en local, nunca se guarda en cache
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404, "No encontrado")
        return None

    def log_message(self, formato, *args):
        print("%s - %s" % (self.address_string(), formato % args))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=8000)
    args = ap.parse_args()
    if not PUBLICO.is_dir():
        raise SystemExit(f"No existe {PUBLICO}")
    servidor = ThreadingHTTPServer(("127.0.0.1", args.puerto), partial(Manejador, directory=str(PUBLICO)))
    print(f"Sirviendo {PUBLICO} en http://127.0.0.1:{args.puerto}  (Ctrl+C para parar)")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")


if __name__ == "__main__":
    main()
