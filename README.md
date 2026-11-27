# Clasificador de radiografías de tórax (versión web, proyecto educativo)

**Demo / Live demo:** https://radiografias-web.vercel.app

Clasifica radiografías de tórax como **normal** o **neumonía** con una red ResNet-18 entrenada con PneumoniaMNIST.
Corre **dentro del navegador** (ONNX Runtime Web): no hay servidor propio, ni base de datos, ni claves, ni variables de entorno.
Las imágenes **no salen del equipo** de quien usa la página.

> **PROYECTO EDUCATIVO: no está pensado para diagnosticar.** No puede verificar que la imagen sea una radiografía de tórax infantil.
> Un porcentaje alto no implica acierto. No es un producto sanitario.

## Diseño, idiomas y autoría

- **Estilo:** azul marino profundo con bruma dorada abajo, título en serif dorado, logo de pulso, píldora de estado («Modelo listo / Model ready»), controles en barra y tarjetas oscuras con borde dorado.
- **Español e inglés a la vez** en toda la interfaz: etiquetas, resultados, avisos, errores, tabla, créditos y limitaciones (los textos largos van en dos columnas ES | EN). Los fragmentos en inglés llevan `lang="en"` para lectores de pantalla.
  El CSV conserva sus columnas y valores en español; sus avisos van en ambos idiomas.
- **Distribución horizontal:** en pantallas anchas, tres paneles lado a lado (cargar · imagen · resultado), la tabla a todo el ancho y el pie en dos columnas. En pantallas pequeñas se apilan.
  El aviso de archivos rechazados es un banner de ancho completo para no deformar los paneles.
- **Adaptable de ~200 px a 3840 px** de ancho (de una pantalla de unas 2,5 pulgadas a una TV de unas 50): letra que escala de 14 a 30 px, botones táctiles, tabla desplazable dentro de su tarjeta.
  Las pulgadas físicas no se pueden medir desde CSS: se probó con 10 anchos en píxeles en Chrome, no en dispositivos físicos.
- **Contraste:** el mínimo medido en 29 elementos de texto es 5,0:1 (AA exige 4,5:1).
- **Favicon:** `favicon.svg`, `favicon.ico`, `favicon-32.png` y `apple-touch-icon.png` (logo de pulso dorado sobre marino), todos propios del mismo origen, sin recursos externos.
- **Textos breves y de tono amable**, en español y en inglés natural (no traducido palabra por palabra). Cada texto se redujo por debajo del 81 % de su longitud anterior; el conjunto quedó en torno al 73 %.
- **Sin contador de visitas ni analítica** de ningún tipo.
- **Pie con autoría:** «Desarrollado por Mauricio Niño Gamboa · Diciembre 2026 / Developed by Mauricio Niño Gamboa · December 2026», créditos de terceros y limitaciones. Para cambiar el nombre o la fecha, edita el `<footer>` de `public/index.html`.
  Ese pie hace **público tu nombre** en el sitio desplegado. No incluye correo, teléfono ni dirección.

## Estructura

```
radiografias-web/
  vercel.json                  Configuración de Vercel + cabeceras de seguridad (CSP, HSTS, ...)
  .gitignore                   Evita subir secretos, datos, modelos .pth e imágenes
  public/                      Lo único que se publica
    index.html  css/  js/      Interfaz bilingüe (sin scripts ni estilos en línea)
    favicon.svg/.ico, favicon-32.png, apple-touch-icon.png
    vendor/ort-1.31.1/         Motor ONNX autoalojado (sin CDN) + huellas SHA-256
    model/                     modelo.json + blobs/modelo-<huella>.onnx  (los crea tools/exportar_onnx.py)
  tools/
    exportar_onnx.py           .pth -> ONNX, con verificación contra PyTorch
    revisar_antes_de_subir.py  Busca secretos y archivos que no deben publicarse
    servir_local.py            Servidor local con las MISMAS cabeceras que Vercel
  tests/                       Pruebas del núcleo (node tests/core.test.mjs)
```

## Paso 1. Exportar tu modelo a ONNX (una sola vez, y cada vez que reentrenes)

Necesitas el modelo entrenado `..\imagenes-medicas\models\resnet18_pneumoniamnist_128.pth`. En PowerShell, dentro de esta carpeta:

```powershell
..\imagenes-medicas\.venv\Scripts\python -m pip install onnx onnxruntime
..\imagenes-medicas\.venv\Scripts\python tools\exportar_onnx.py
```

El script convierte el modelo, lo **compara con PyTorch** (si la diferencia es mayor que 1e-3 o cambia alguna clase, aborta y no publica nada)
y crea `public/model/modelo.json` y `public/model/blobs/modelo-<huella>.onnx` (unos 45 MB). El `.pth` no se copia.

## Paso 2. Probar en local

```powershell
python tools\servir_local.py
```

Abre http://127.0.0.1:8000 . El servidor solo escucha en tu equipo y aplica las mismas cabeceras de seguridad que Vercel.
La primera carga descarga el modelo (45 MB) y comprueba su huella SHA-256 antes de usarlo.

Para comprobar que la página funciona con tu modelo real, carga imágenes del conjunto de prueba o de `imagenes_web` y compara
con `python probar_web.py` del proyecto de escritorio: las probabilidades deben coincidir con diferencias de décimas de punto
(el navegador y Pillow decodifican los JPEG con pequeñas diferencias; en PNG deben coincidir casi exactamente).

## Paso 3. Revisar antes de subir

```powershell
python tools\revisar_antes_de_subir.py
```

Busca claves, tokens, rutas personales, correos, archivos `.pth/.npz/.csv`, carpetas de datos y archivos demasiado grandes.
Si devuelve problemas graves, **no subas** hasta corregirlos.

## Paso 4. Subir a GitHub

1. En GitHub crea un repositorio **vacío** (sin README). Recomendado: **privado**.
2. Activa la autenticación en dos pasos en tu cuenta y, en el repositorio, *Settings → Code security*: activa *Secret scanning* y *Push protection* (disponibles según el plan y la visibilidad del repositorio).
3. En PowerShell, dentro de la carpeta:

```powershell
git init -b main
git config user.name "TU_NOMBRE"
git config user.email "ID+TU_USUARIO@users.noreply.github.com"
git add .
git status
git commit -m "Primera versión"
git remote add origin https://github.com/TU_USUARIO/radiografias-web.git
git push -u origin main
```

Usa el correo *noreply* de GitHub (Settings → Emails) para no publicar tu correo personal en el historial.
Revisa `git status` antes del commit: no deben aparecer `.env`, `.pth`, `.npz`, `datos/`, `models/` ni `.csv`.

> Si subes algo sensible por error, **borrar el archivo no basta**: queda en el historial. Cambia/revoca esa clave de inmediato y reescribe el historial.

## Paso 5. Desplegar en Vercel

1. En vercel.com: *Add New… → Project → Import Git Repository* y elige el repositorio.
2. *Framework Preset*: **Other**. *Output Directory*: `public` (ya lo fija `vercel.json`). No hay *Build Command* ni *Install Command*.
3. **No añadas variables de entorno**: esta app no necesita ninguna.
4. *Deploy*.

Comprueba después:

```powershell
curl.exe -I https://TU-PROYECTO.vercel.app/
```

Deben aparecer `Content-Security-Policy`, `Strict-Transport-Security`, `X-Content-Type-Options`, `Referrer-Policy` y `Permissions-Policy`.
Abre la página con las herramientas de desarrollador (F12, pestaña *Console*): no debe haber errores de CSP.
En *Settings → Deployment Protection* revisa quién puede abrir los despliegues según tu plan.

### Límites de Vercel que te afectan (verificados en su documentación)

- El plan **Hobby es solo para uso personal no comercial**.
- Hasta **100 MB** de archivos estáticos por despliegue en Hobby: este proyecto ocupa unos 60 MB con el modelo.
- Cada visitante nuevo descarga ~45 MB (el navegador lo guarda en caché, porque el nombre del `.onnx` incluye su huella).
  Con el ancho de banda del plan Hobby, eso limita cuántas primeras visitas caben al mes.

## Medidas de seguridad incluidas

| Riesgo | Medida |
|---|---|
| Fuga de imágenes de pacientes | No hay servidor: todo se procesa en el navegador. La CSP (`connect-src 'self'`) impide enviar datos a otros sitios |
| Claves/secretos expuestos | No existen: sin backend, sin API keys, sin variables de entorno. `.gitignore` + `revisar_antes_de_subir.py` |
| XSS (nombres de archivo con HTML) | Solo `textContent`, nunca `innerHTML`; CSP sin scripts ni estilos en línea |
| Código de terceros | Motor ONNX autoalojado, versión fijada, huellas SHA-256 en `vendor/`; sin CDN |
| Modelo alterado o corrupto | `modelo.json` valida formato; el navegador comprueba el SHA-256 del `.onnx` antes de ejecutarlo |
| Archivos maliciosos o no válidos | Se valida el contenido real (cabecera PNG/JPEG), tamaño (25 MB), píxeles (50 M), 16 bits, transparencia, color y uniformidad |
| Inyección de fórmulas en el CSV | Los textos que empiezan por `= + - @` se neutralizan |
| Clickjacking / sniffing / referer | `frame-ancestors 'none'`, `X-Frame-Options`, `nosniff`, `Referrer-Policy: no-referrer` |
| Permisos del navegador | `Permissions-Policy` desactiva cámara, micrófono, geolocalización, etc. |
| Transporte | HSTS; Vercel sirve solo por HTTPS |
| Indexación | `noindex` y `robots.txt` (quítalos si quieres que se encuentre en buscadores) |

## Qué revisa la página antes de procesar una imagen

| Caso | Qué hace |
|---|---|
| Archivo que no es JPG/PNG (PDF, TXT, DICOM, GIF…) | No se procesa. Aviso destacado con el nombre y el motivo, que pide una radiografía JPG o PNG y ofrece «Elegir otra imagen» |
| JPG/PNG falso (el contenido no coincide), vacío, > 25 MB, > 50 millones de píxeles, 16 bits o con transparencia | Rechazado, con su motivo |
| Imagen claramente a color (índice de color > 15) | **Rechazada**: una radiografía es en escala de grises |
| Imagen casi uniforme (blanca, negra o vacía; desviación < 8) | **Rechazada** |
| Tinte de color leve (índice entre 5 y 15), imagen pequeña o no cuadrada | Se procesa **con aviso** |
| Duplicada exacta (mismo SHA-256) | Se procesa **con aviso** que nombra la otra imagen |
| Muy parecida (diferencia media ≤ 3 niveles de gris) | Se procesa **con aviso**: detecta la misma imagen guardada con otra calidad JPEG, otro tamaño o como RGB |

Los umbrales se midieron con 16 imágenes reales (6 a color: índice de color entre 19,5 y 56,9; 9 en grises: 0; copias re-guardadas: diferencia entre 0 y 1,2; imágenes distintas: mínimo 18,7).
Se pueden ajustar en `CFG` de `public/js/core.mjs`.

**Lo que NO detecta:**

- **Fotografías, dibujos o textos en escala de grises** (una foto en blanco y negro, un documento escaneado): se procesan y el modelo responde igual.
  Distinguirlos de una radiografía de forma fiable exige un modelo adicional de «tipo de imagen», entrenado con radiografías y con muchas clases de imágenes que no lo son. Este paquete no lo incluye.
- **Recortes o desplazamientos** de una imagen ya cargada (un recorte del 5 % ya da una diferencia de ~10 niveles).
- Duplicados **entre sesiones**: solo se compara dentro de la lista actual; al pulsar «Limpiar lista» o recargar la página se olvidan.
- Los umbrales **no se han validado con radiografías reales** (no tuve acceso a ellas): si ves avisos de duplicado o rechazos por color incorrectos, ajústalos.

## Qué NO garantiza

- Que la imagen sea una radiografía de tórax pediátrica: si no lo es, el resultado no tiene validez.
- Que un porcentaje alto sea correcto: en pruebas con imágenes de otra fuente, el modelo se equivocó con alta confianza.
- El umbral de «no concluyente» (70 %) es arbitrario y no está calibrado.
- Un modelo entrenado con datos privados de pacientes **no debe publicarse** (los pesos pueden filtrar información). Este usa un dataset público.
- Las pruebas automáticas se hicieron en Chrome. Revisa tú el funcionamiento en Firefox y Safari antes de compartirla.

## Pruebas

```powershell
node tests\core.test.mjs
```

Requiere Node 18 o superior. Comprueba la validación de archivos y que el preprocesamiento da **los mismos píxeles que Pillow**.

## Atribuciones

- Datos de entrenamiento: PneumoniaMNIST, colección MedMNIST v2 (CC BY 4.0). Cita a Yang et al., *Scientific Data*, 2023.
- Radiografías originales: Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, *Cell* 172(5):1122-1131, 2018 (doi 10.1016/j.cell.2018.02.010; CC BY 4.0). Su repositorio indica «uso solo para investigación»: respétalo.
- Red: ResNet-18 (He et al., 2016) con pesos de ImageNet vía PyTorch/torchvision.
- Motor: ONNX Runtime Web 1.31.1 (licencia MIT).
