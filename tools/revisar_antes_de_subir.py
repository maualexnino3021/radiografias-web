"""Revisa el proyecto ANTES de subirlo a GitHub: busca secretos, datos y archivos que no deben publicarse.
Uso:  python tools/revisar_antes_de_subir.py
Devuelve codigo 1 si encuentra algun problema grave (sirve para automatizarlo).
Es una red de seguridad basica, no sustituye a la proteccion de GitHub (Secret scanning / Push protection).
"""
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
IGNORAR_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__"}
MAX_ARCHIVO = 50 * 1024 * 1024        # GitHub avisa a los 50 MB y bloquea a los 100 MB
MAX_TOTAL = 90 * 1024 * 1024          # Vercel (Hobby) admite 100 MB de archivos estaticos por despliegue
PROHIBIDAS_EXT = {".pth", ".pt", ".npz", ".pem", ".key", ".p12", ".pfx", ".csv", ".dcm", ".log", ".zip", ".sqlite", ".db"}
PROHIBIDOS_NOMBRE = re.compile(r"^(\.env(\..*)?|id_rsa.*|\.npmrc|credentials(\.json)?)$", re.I)
PROHIBIDAS_DIRS = {"datos", "models", "imagenes_web", "ejemplos", ".vercel"}

SECRETOS = [
    ("clave de AWS", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("token de GitHub", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("token de GitHub (fine-grained)", re.compile(r"github_pat_[A-Za-z0-9_]{22,}")),
    ("token de Slack", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("clave de Google API", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("clave de Stripe", re.compile(r"\b[sr]k_live_[0-9A-Za-z]{16,}")),
    ("clave tipo sk- (OpenAI/Anthropic u otras)", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}")),
    ("clave privada", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY")),
    ("token JWT", re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    ("asignacion de secreto", re.compile(
        r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*['\"][^'\"\s]{8,}['\"]")),
    ("URL con usuario y clave", re.compile(r"https?://[^/\s:@]+:[^/\s:@]+@[^/\s]+")),
    ("ruta personal de Windows", re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}(?!TU_USUARIO|<|\.\.\.|Public|Default)[A-Za-z0-9._ -]+\\{1,2}")),
    ("ruta personal de macOS/Linux", re.compile(r"/(?:Users|home)/(?!TU_USUARIO|runner|vercel|user\b)[a-z0-9._-]+/")),
    ("correo personal", re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com|example\.(?:com|org))[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
]
# Lineas que se aceptan aunque coincidan (por ejemplo, ejemplos de documentacion marcados a proposito).
MARCA_OK = "revisar-ok"


def archivos_del_proyecto():
    """Archivos que Git subiria (respeta .gitignore); si no hay Git, recorre la carpeta."""
    try:
        salida = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=RAIZ, capture_output=True, check=True).stdout.decode("utf-8", "replace")
        rutas = [RAIZ / r for r in salida.split("\0") if r]
        if rutas:
            return [r for r in rutas if r.is_file()], True
    except (OSError, subprocess.CalledProcessError):
        pass
    todas = [p for p in RAIZ.rglob("*") if p.is_file() and not (set(p.relative_to(RAIZ).parts) & IGNORAR_DIRS)]
    return todas, False


def es_texto(ruta):
    with open(ruta, "rb") as f:
        return b"\0" not in f.read(4096)


def revisar(archivos):
    graves, avisos, total = [], [], 0
    for ruta in archivos:
        rel = ruta.relative_to(RAIZ).as_posix()
        tam = ruta.stat().st_size
        total += tam
        partes = set(rel.split("/")[:-1])
        if ruta.suffix.lower() in PROHIBIDAS_EXT:
            graves.append(f"{rel}: extension que no debe subirse ({ruta.suffix})")
        if PROHIBIDOS_NOMBRE.match(ruta.name):
            graves.append(f"{rel}: nombre tipico de archivo con secretos")
        if partes & PROHIBIDAS_DIRS:
            graves.append(f"{rel}: carpeta que no debe subirse ({', '.join(sorted(partes & PROHIBIDAS_DIRS))})")
        if tam > MAX_ARCHIVO:
            graves.append(f"{rel}: pesa {tam / 1048576:.0f} MB (limite recomendado de GitHub: 50 MB)")
        if rel.startswith("public/vendor/") or tam > 2_000_000 or not es_texto(ruta):
            continue                                   # solo se buscan secretos en texto de tamano razonable
        for n, linea in enumerate(ruta.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if MARCA_OK in linea:
                continue
            for nombre, patron in SECRETOS:
                if patron.search(linea):
                    destino = avisos if nombre in ("correo personal",) else graves
                    destino.append(f"{rel}:{n}: posible {nombre}")
    if total > MAX_TOTAL:
        graves.append(f"Tamano total {total / 1048576:.0f} MB: supera el margen para el limite de 100 MB de Vercel (Hobby)")
    return graves, avisos, total


def comprobar_modelo():
    """Informa del estado del modelo publicado (no es un error si aun no se ha exportado)."""
    import hashlib
    import json
    ruta = RAIZ / "public" / "model" / "modelo.json"
    if not ruta.exists():
        return ["Todavia no hay public/model/modelo.json: ejecuta tools/exportar_onnx.py antes de desplegar."]
    meta = json.loads(ruta.read_text(encoding="utf-8"))
    onnx = RAIZ / "public" / "model" / meta["archivo"]
    if not onnx.exists():
        return [f"modelo.json apunta a {meta['archivo']}, pero ese archivo no existe."]
    h = hashlib.sha256(onnx.read_bytes()).hexdigest()
    if h != meta["sha256"]:
        return ["La huella SHA-256 del .onnx no coincide con modelo.json: vuelve a ejecutar tools/exportar_onnx.py."]
    return []


def main():
    archivos, con_git = archivos_del_proyecto()
    print(f"Revisando {len(archivos)} archivos ({'segun Git' if con_git else 'sin Git: se recorre la carpeta'})...")
    graves, avisos, total = revisar(archivos)
    for a in comprobar_modelo():
        avisos.append(a)
    for a in avisos:
        print("AVISO :", a)
    for g in graves:
        print("GRAVE :", g)
    print(f"\nTamano total: {total / 1048576:.1f} MB")
    if graves:
        print(f"\n{len(graves)} problema(s) grave(s). NO subas el proyecto hasta corregirlos.")
        sys.exit(1)
    print("\nNo se encontraron secretos ni archivos prohibidos. Recuerda: esto no sustituye a Secret scanning de GitHub.")


if __name__ == "__main__":
    main()
