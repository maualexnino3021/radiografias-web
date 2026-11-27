# Política de seguridad

## Qué datos trata esta aplicación
Ninguno en servidor. Las imágenes se leen y procesan en el navegador de quien usa la página y no se envían, guardan ni registran.
No hay cuentas, cookies, analítica, base de datos ni variables de entorno.

## Cómo informar de una vulnerabilidad
Abre un aviso privado en la pestaña *Security → Report a vulnerability* del repositorio (o escribe al propietario por un canal privado).
No publiques los detalles en un *issue* abierto. Indica pasos para reproducirlo, navegador y versión.

## Alcance
Incluye: la interfaz web, `vercel.json` (cabeceras) y las herramientas de `tools/`.
No incluye: la exactitud clínica del modelo. Es un proyecto educativo y **no está pensado para uso diagnóstico**.

## Reglas para quien mantiene el proyecto
- No subir `.env`, claves, tokens, `.pth`, `.npz`, `.csv`, imágenes ni carpetas `datos/` o `models/`. Ejecutar `python tools/revisar_antes_de_subir.py` antes de cada `git push`.
- Si se sube un secreto por error: revocarlo de inmediato y reescribir el historial; borrar el archivo no basta.
- No añadir scripts de terceros por CDN ni `unsafe-inline`/`unsafe-eval` a la CSP. Si se actualiza el motor ONNX, usar una versión publicada hace más de 14 días y regenerar las huellas.
- No publicar modelos entrenados con datos privados de pacientes.
