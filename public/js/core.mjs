// core.mjs - funciones puras (sin DOM ni red): validacion, preprocesamiento y decision.
// Replica el preprocesamiento de predecir_medico.py:
//   gris -> recorte central cuadrado -> reduccion bilineal (algoritmo de Pillow) -> normalizacion ImageNet.

export const CFG = Object.freeze({
  extensiones: Object.freeze([".jpg", ".jpeg", ".png"]),
  maxBytes: 25 * 1024 * 1024,     // se rechazan archivos de mas de 25 MB
  maxPixeles: 50_000_000,         // evita imagenes "bomba" (descompresion gigante)
  umbral: 0.70,                   // bajo este valor: "no concluyente" (arbitrario, sin calibrar)
  colorAviso: 5,                  // diferencia media entre canales (0-255): por encima, se avisa de un tinte de color
  colorRechazo: 15,               // por encima, se rechaza: parece una fotografia a color, no una radiografia
  desviacionMin: 8,               // desviacion tipica minima (0-255) del gris reducido: por debajo, imagen uniforme
  duplicadoMad: 3,                // diferencia media absoluta (0-255) bajo la cual dos imagenes se consideran la misma
  relacionMax: 1.5,               // relacion ancho/alto a partir de la cual se avisa del recorte
  media: Object.freeze([0.485, 0.456, 0.406]),
  std: Object.freeze([0.229, 0.224, 0.225]),
});

/** Error de entrada con mensaje en espanol (message) e ingles (en). */
export class ErrorEntrada extends Error {
  constructor(es, en) { super(es); this.en = en ?? es; }
}

// ---------------------------------------------------------------- validacion de bytes
export function formatoReal(b) {
  if (b.length >= 8 && b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47 &&
      b[4] === 0x0d && b[5] === 0x0a && b[6] === 0x1a && b[7] === 0x0a) return "png";
  if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return "jpeg";
  return null;
}

const u32 = (b, i) => (((b[i] << 24) | (b[i + 1] << 16) | (b[i + 2] << 8) | b[i + 3]) >>> 0);

export function cabeceraPNG(b) {
  if (b.length < 26 || String.fromCharCode(b[12], b[13], b[14], b[15]) !== "IHDR") return null;
  return { ancho: u32(b, 16), alto: u32(b, 20), bits: b[24], tipoColor: b[25] };
}

export function cabeceraJPEG(b) {
  let i = 2;
  while (i + 9 < b.length) {
    if (b[i] !== 0xff) { i++; continue; }
    const m = b[i + 1];
    if (m === 0xff) { i++; continue; }
    if (m === 0x00 || m === 0x01 || (m >= 0xd0 && m <= 0xd8)) { i += 2; continue; }
    if (m === 0xd9) break;
    const largo = (b[i + 2] << 8) | b[i + 3];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) {
      return { bits: b[i + 4], alto: (b[i + 5] << 8) | b[i + 6], ancho: (b[i + 7] << 8) | b[i + 8] };
    }
    i += 2 + largo;
  }
  return null;
}

/** Valida nombre y contenido ANTES de decodificar. Lanza ErrorEntrada si no es utilizable. */
export function validarBytes(nombre, bytes) {
  const punto = nombre.lastIndexOf(".");
  const ext = punto >= 0 ? nombre.slice(punto).toLowerCase() : "";
  if (!CFG.extensiones.includes(ext)) throw new ErrorEntrada("tipo de archivo no admitido (solo JPG y PNG)", "unsupported file type (JPG and PNG only)");
  if (bytes.length === 0) throw new ErrorEntrada("archivo vacío", "empty file");
  if (bytes.length > CFG.maxBytes) throw new ErrorEntrada(`supera los ${CFG.maxBytes / 1048576} MB`, `larger than ${CFG.maxBytes / 1048576} MB`);
  const formato = formatoReal(bytes);
  if (!formato) throw new ErrorEntrada("no parece un JPG o PNG real (su contenido es otro)", "does not look like a genuine JPG or PNG (different content)");
  const cab = formato === "png" ? cabeceraPNG(bytes) : cabeceraJPEG(bytes);
  if (!cab || !cab.ancho || !cab.alto) throw new ErrorEntrada("no se pudo leer", "could not be read");
  if (cab.ancho * cab.alto > CFG.maxPixeles) throw new ErrorEntrada("demasiados píxeles (máximo: 50 millones)", "too many pixels (maximum: 50 million)");
  if (formato === "png" && cab.bits === 16) {
    throw new ErrorEntrada("16 bits: expórtala como JPG o PNG de 8 bits", "16-bit: please export as 8-bit JPG or PNG");
  }
  if (formato === "jpeg" && cab.bits !== 8) throw new ErrorEntrada("JPEG que no es de 8 bits", "non-8-bit JPEG");
  return { formato, ancho: cab.ancho, alto: cab.alto };
}

// ---------------------------------------------------------------- pixeles
/** Escala de grises con la misma formula entera que Pillow (ITU-R 601-2). */
export function aGris(rgba, n) {
  const g = new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    g[i] = (rgba[j] * 19595 + rgba[j + 1] * 38470 + rgba[j + 2] * 7471 + 0x8000) >> 16;
  }
  return g;
}

export function hayTransparencia(rgba) {
  for (let j = 3; j < rgba.length; j += 4) if (rgba[j] !== 255) return true;
  return false;
}

/** Recorte del cuadrado central (mismos desplazamientos que predecir_medico.py). */
export function recorteCentral(g, w, h) {
  const lado = Math.min(w, h);
  const izq = (w - lado) >> 1, sup = (h - lado) >> 1;
  const out = new Uint8Array(lado * lado);
  for (let y = 0; y < lado; y++) {
    const o = (sup + y) * w + izq;
    out.set(g.subarray(o, o + lado), y * lado);
  }
  return { datos: out, lado };
}

const PREC = 22;   // precision de los coeficientes de Pillow (8 bits por canal)

function coeficientes(tamEntrada, tamSalida) {
  const escala = tamEntrada / tamSalida;
  const escalaFiltro = Math.max(escala, 1.0);
  const soporte = 1.0 * escalaFiltro;          // filtro bilineal: soporte 1
  const ss = 1.0 / escalaFiltro;
  const inicios = new Int32Array(tamSalida), cuantos = new Int32Array(tamSalida), pesos = [];
  for (let xx = 0; xx < tamSalida; xx++) {
    const centro = (xx + 0.5) * escala;
    let xmin = Math.trunc(centro - soporte + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(centro + soporte + 0.5); if (xmax > tamEntrada) xmax = tamEntrada;
    const n = xmax - xmin;
    const k = new Float64Array(n);
    let ww = 0;
    for (let x = 0; x < n; x++) {
      const d = Math.abs((x + xmin - centro + 0.5) * ss);
      const w = d < 1 ? 1 - d : 0;
      k[x] = w; ww += w;
    }
    const ki = new Int32Array(n);
    for (let x = 0; x < n; x++) {
      const kn = ww !== 0 ? k[x] / ww : k[x];
      ki[x] = Math.trunc(kn >= 0 ? 0.5 + kn * (1 << PREC) : -0.5 + kn * (1 << PREC));
    }
    inicios[xx] = xmin; cuantos[xx] = n; pesos.push(ki);
  }
  return { inicios, cuantos, pesos };
}

const recortar8 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

/** Reduccion/ampliacion bilineal identica a Image.resize(..., Image.BILINEAR) de Pillow (modo L). */
export function reducirBilineal(src, sw, sh, dw, dh) {
  let actual = src, aw = sw, ah = sh;
  if (dw !== sw) {                                   // pasada horizontal primero
    const c = coeficientes(sw, dw);
    const out = new Uint8Array(dw * ah);
    for (let y = 0; y < ah; y++) {
      const fila = y * aw;
      for (let xx = 0; xx < dw; xx++) {
        const k = c.pesos[xx], x0 = c.inicios[xx], n = c.cuantos[xx];
        let acc = 1 << (PREC - 1);
        for (let x = 0; x < n; x++) acc += actual[fila + x0 + x] * k[x];
        out[y * dw + xx] = recortar8(acc >> PREC);
      }
    }
    actual = out; aw = dw;
  }
  if (dh !== sh) {                                   // luego la vertical
    const c = coeficientes(sh, dh);
    const out = new Uint8Array(aw * dh);
    for (let yy = 0; yy < dh; yy++) {
      const k = c.pesos[yy], y0 = c.inicios[yy], n = c.cuantos[yy];
      for (let x = 0; x < aw; x++) {
        let acc = 1 << (PREC - 1);
        for (let y = 0; y < n; y++) acc += actual[(y0 + y) * aw + x] * k[y];
        out[yy * aw + x] = recortar8(acc >> PREC);
      }
    }
    actual = out;
  }
  return actual;
}

/** Tensor float32 [1,3,size,size]: gris repetido en 3 canales y normalizado como ImageNet. */
export function aTensor(gris, size) {
  const n = size * size, t = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const m = CFG.media[c], s = CFG.std[c];
    for (let i = 0; i < n; i++) t[c * n + i] = (gris[i] / 255 - m) / s;
  }
  return t;
}

// ---------------------------------------------------------------- avisos y decision
/** Indice de color: diferencia media entre canales (0 = escala de grises pura), sobre una muestra de pixeles. */
export function colorMedio(rgba) {
  const n = rgba.length / 4, paso = Math.max(1, Math.floor(n / 16384));
  let suma = 0, cuenta = 0;
  for (let p = 0; p < n; p += paso) {
    const j = p * 4;
    suma += (Math.abs(rgba[j] - rgba[j + 1]) + Math.abs(rgba[j + 1] - rgba[j + 2])) / 2;
    cuenta++;
  }
  return cuenta ? suma / cuenta : 0;
}

/** Rechaza imagenes claramente a color: las radiografias son en escala de grises. */
export function rechazarSiColor(rgba) {
  if (colorMedio(rgba) > CFG.colorRechazo) {
    throw new ErrorEntrada("está a color; las radiografías suelen ser en grises, así que esta no parece serlo", "in color; X-rays are usually grayscale, so this doesn't look like one");
  }
}

export function desviacionGris(g) {
  let suma = 0, suma2 = 0;
  for (let i = 0; i < g.length; i++) { suma += g[i]; suma2 += g[i] * g[i]; }
  const media = suma / g.length;
  return Math.sqrt(Math.max(0, suma2 / g.length - media * media));
}

/** Rechaza imagenes casi uniformes (vacias, todo negro o todo blanco). */
export function rechazarSiUniforme(g) {
  if (desviacionGris(g) < CFG.desviacionMin) throw new ErrorEntrada("casi uniforme (parece vacía o sin contenido)", "almost uniform (looks blank or has no content)");
}

export function diferenciaMedia(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
}

/** Busca entre las imagenes ya procesadas una identica (mismo contenido) o muy parecida (misma imagen guardada de otra forma). */
export function buscarDuplicado(sha, gris, previos) {
  let mejor = null;
  for (const p of previos) {
    if (!p.gris || p.gris.length !== gris.length) continue;
    if (p.sha256_archivo && p.sha256_archivo === sha) return { tipo: "exacto", archivo: p.archivo, diferencia: 0 };
    const d = diferenciaMedia(gris, p.gris);
    if (d <= CFG.duplicadoMad && (!mejor || d < mejor.diferencia)) mejor = { tipo: "parecida", archivo: p.archivo, diferencia: d };
  }
  return mejor;
}

/** Avisos sobre la imagen (informativos; no bloquean la prediccion). Cada aviso es {es, en}. */
export function avisosImagen(w, h, rgbaCuadrado, size) {
  const avisos = [];
  if (Math.min(w, h) < size) {
    avisos.push({ es: `Imagen pequeña (${w}x${h}); el modelo usa ${size} px.`,
                  en: `Small image (${w}x${h}); the model uses ${size} px.` });
  }
  if (Math.max(w, h) / Math.min(w, h) > CFG.relacionMax) {
    avisos.push({ es: "Imagen no cuadrada: se usa el cuadrado central.",
                  en: "Non-square image: only the central square is used." });
  }
  if (colorMedio(rgbaCuadrado) > CFG.colorAviso) {
    avisos.push({ es: "Leve tinte de color; el modelo se entrenó con imágenes en escala de grises.",
                  en: "Slight color tint; the model was trained on grayscale images." });
  }
  return avisos;
}

export function softmax(logits) {
  const m = Math.max(...logits);
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

export function decidir(prob, clases, umbral = CFG.umbral) {
  let i = 0;
  for (let k = 1; k < prob.length; k++) if (prob[k] > prob[i]) i = k;
  return { clase: clases[i], indice: i, concluyente: prob[i] >= umbral };
}

// ---------------------------------------------------------------- utilidades
export const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");

/** Evita que Excel interprete un texto como formula (inyeccion de CSV). */
export function seguroCsv(v) {
  const t = String(v);
  return /^[=+\-@\t\r]/.test(t) ? "'" + t : t;
}

export function aCsv(filas, campos) {
  const esc = (v) => {
    const t = seguroCsv(v ?? "");
    return /[",\n\r]/.test(t) ? '"' + t.replace(/"/g, '""') + '"' : t;
  };
  const lineas = [campos.join(","), ...filas.map((f) => campos.map((c) => esc(f[c])).join(","))];
  return "\ufeff" + lineas.join("\r\n") + "\r\n";
}
