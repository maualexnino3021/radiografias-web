// Pruebas del nucleo. Sin dependencias: solo necesita Node 18 o superior.
// Uso:  node tests/core.test.mjs
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import {
  CFG, ErrorEntrada, validarBytes, aGris, hayTransparencia, recorteCentral, reducirBilineal,
  aTensor, avisosImagen, softmax, decidir, seguroCsv, aCsv, formatoReal,
  colorMedio, rechazarSiColor, rechazarSiUniforme, desviacionGris, diferenciaMedia, buscarDuplicado,
} from "../public/js/core.mjs";

const aqui = dirname(fileURLToPath(import.meta.url));
let ok = 0, fallos = 0;
function comprobar(nombre, cond, extra = "") {
  if (cond) { ok++; console.log("  OK   ", nombre); } else { fallos++; console.log("  FALLA", nombre, extra); }
}
function lanza(fn, fragmento) {
  try { fn(); return false; } catch (e) { return e instanceof ErrorEntrada && e.message.includes(fragmento); }
}

// ---- bytes de ejemplo (solo cabeceras: la validacion previa no decodifica)
function png(ancho, alto, bits = 8, tipo = 0) {
  const b = new Uint8Array(40);
  b.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52]);
  new DataView(b.buffer).setUint32(16, ancho); new DataView(b.buffer).setUint32(20, alto);
  b[24] = bits; b[25] = tipo;
  return b;
}
function jpeg(ancho, alto, bits = 8) {
  const b = new Uint8Array(40);
  b.set([0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, 0xff, 0xc0, 0, 11, bits, alto >> 8, alto & 255, ancho >> 8, ancho & 255, 1]);
  return b;
}

console.log("[1] Validacion de archivos");
comprobar("PNG valido", validarBytes("a.png", png(300, 200)).formato === "png");
comprobar("JPEG valido (.JPG en mayusculas)", validarBytes("A.JPG", jpeg(300, 200)).ancho === 300);
comprobar("rechaza .gif", lanza(() => validarBytes("a.gif", png(10, 10)), "no admitido"));
comprobar("rechaza sin extension", lanza(() => validarBytes("archivo", png(10, 10)), "no admitido"));
comprobar("rechaza vacio", lanza(() => validarBytes("a.png", new Uint8Array(0)), "vacío"));
comprobar("rechaza texto disfrazado", lanza(() => validarBytes("a.jpg", new TextEncoder().encode("hola mundo")), "no parece"));
comprobar("rechaza GIF disfrazado de PNG", lanza(() => validarBytes("a.png", new TextEncoder().encode("GIF89a....")), "no parece"));
comprobar("rechaza PNG de 16 bits", lanza(() => validarBytes("a.png", png(10, 10, 16)), "16 bits"));
comprobar("rechaza demasiados pixeles", lanza(() => validarBytes("a.png", png(9000, 9000)), "píxeles"));
comprobar("rechaza 26 MB", lanza(() => validarBytes("a.png", new Uint8Array(26 * 1048576).fill(1)), "supera"));
comprobar("rechaza PNG con cabecera truncada", lanza(() => validarBytes("a.png", png(1, 1).slice(0, 20)), "no se pudo leer"));
comprobar("acepta PNG con extension .jpg (contenido real)", validarBytes("a.jpg", png(50, 50)).formato === "png");
const causas = [() => validarBytes("a.gif", png(10, 10)), () => validarBytes("a.png", new Uint8Array(0)), () => validarBytes("a.jpg", new TextEncoder().encode("hola")),
  () => validarBytes("a.png", png(10, 10, 16)), () => validarBytes("a.png", png(9000, 9000)), () => rechazarSiColor(sintetica2()), () => rechazarSiUniforme(new Uint8Array(100))];
function sintetica2() { const a = new Uint8ClampedArray(400); for (let i = 0; i < 100; i++) { a[i * 4] = 255; a[i * 4 + 3] = 255; } return a; }
comprobar("todos los errores de entrada traen mensaje en ingles distinto del espanol", causas.every((f) => { try { f(); return false; } catch (e) { return e instanceof ErrorEntrada && e.en && e.en !== e.message && /[a-z]/.test(e.en); } }));
comprobar("formatoReal desconocido", formatoReal(new Uint8Array([1, 2, 3])) === null);

console.log("[2] Preprocesamiento identico a Pillow (valores de referencia en golden.json)");
const golden = JSON.parse(readFileSync(join(aqui, "golden.json"), "utf-8"));
function generar(w, h, semilla) {
  let s = semilla >>> 0; const o = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; o[i] = s >>> 24; }
  return o;
}
for (const c of golden.casos) {
  const { datos, lado } = recorteCentral(generar(c.ancho, c.alto, c.semilla), c.ancho, c.alto);
  const r = reducirBilineal(datos, lado, lado, golden.tamano_salida, golden.tamano_salida);
  const sha = createHash("sha256").update(r).digest("hex");
  comprobar(`${c.ancho}x${c.alto} -> ${golden.tamano_salida}x${golden.tamano_salida}`, sha === c.sha256);
}
// gris: formula de Pillow (valores calculados con Image.convert("L"))
const g = aGris(new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 20, 30, 255, 200, 200, 200, 255]), 5);
comprobar("conversion a gris (rojo, verde, azul, mezcla, gris)", Array.from(g).join() === "76,150,29,18,200", Array.from(g).join());
comprobar("hayTransparencia detecta alfa < 255", hayTransparencia(new Uint8ClampedArray([1, 2, 3, 254])) && !hayTransparencia(new Uint8ClampedArray([1, 2, 3, 255])));
const t = aTensor(new Uint8Array([0, 255, 128, 64]), 2);
comprobar("tensor: 3 canales normalizados", t.length === 12 && Math.abs(t[0] - (0 - 0.485) / 0.229) < 1e-6 && Math.abs(t[5] - (1 - 0.456) / 0.224) < 1e-6);

console.log("[3] Avisos, decision y CSV");
const gris = new Uint8ClampedArray(64 * 64 * 4).fill(128); for (let i = 3; i < gris.length; i += 4) gris[i] = 255;
comprobar("gris, cuadrada y grande: sin avisos", avisosImagen(256, 256, gris, 128).length === 0);
comprobar("imagen pequena avisa", avisosImagen(64, 64, gris, 128).some((a) => a.es.includes("pequeña") && a.en.includes("Small")));
comprobar("imagen ancha avisa del recorte", avisosImagen(600, 200, gris, 128).some((a) => a.es.includes("cuadrada") && a.en.includes("Non-square")));
function sintetica(r, g, b, n = 64 * 64) { const a = new Uint8ClampedArray(n * 4); for (let i = 0; i < n; i++) { a[i * 4] = r; a[i * 4 + 1] = g; a[i * 4 + 2] = b; a[i * 4 + 3] = 255; } return a; }
const rojo = sintetica(255, 0, 0), tinte = sintetica(128, 128, 140), casiGris = sintetica(128, 128, 134);
comprobar("color puro: se rechaza", lanza(() => rechazarSiColor(rojo), "a color"));
comprobar("gris puro: no se rechaza", !lanza(() => rechazarSiColor(gris), "a color") && colorMedio(gris) === 0);
comprobar("tinte leve (indice 6): no se rechaza pero avisa", colorMedio(tinte) === 6 && avisosImagen(256, 256, tinte, 128).some((a) => a.es.includes("tinte") && a.en.includes("tint")));
comprobar("casi gris (indice 3): ni se rechaza ni avisa", colorMedio(casiGris) === 3 && avisosImagen(256, 256, casiGris, 128).length === 0);
comprobar("imagen gris no avisa de color", !avisosImagen(256, 256, gris, 128).some((a) => a.es.includes("color")));

console.log("[3b] Imagenes uniformes y duplicados");
let semilla = 5; const azar = (n, amp = 255, base = 0) => { const o = new Uint8Array(n); for (let i = 0; i < n; i++) { semilla = (Math.imul(semilla, 1664525) + 1013904223) >>> 0; o[i] = Math.min(255, base + (semilla >>> 24) % (amp + 1)); } return o; };
comprobar("imagen blanca: se rechaza por uniforme", lanza(() => rechazarSiUniforme(new Uint8Array(4096).fill(255)), "uniforme"));
comprobar("imagen negra: se rechaza por uniforme", lanza(() => rechazarSiUniforme(new Uint8Array(4096)), "uniforme"));
comprobar("casi uniforme (ruido de +-3): se rechaza", lanza(() => rechazarSiUniforme(azar(4096, 6, 125)), "uniforme"));
comprobar("con contenido (ruido amplio): no se rechaza", !lanza(() => rechazarSiUniforme(azar(4096)), "uniforme") && desviacionGris(azar(4096)) > 50);
const A = azar(4096), B = azar(4096);
const A2 = Uint8Array.from(A, (v, i) => Math.max(0, Math.min(255, v + ((i * 7) % 3) - 1)));      // la misma +-1
const previos = [{ archivo: "uno.png", sha256_archivo: "aaa", gris: A }, { archivo: "rechazada.png", sha256_archivo: "zzz", gris: null }];
comprobar("duplicado exacto (mismo SHA-256)", buscarDuplicado("aaa", B, previos)?.tipo === "exacto" && buscarDuplicado("aaa", B, previos).archivo === "uno.png");
const cerca = buscarDuplicado("bbb", A2, previos);
comprobar("muy parecida (otra codificacion): se detecta", cerca?.tipo === "parecida" && cerca.diferencia <= 3, JSON.stringify(cerca));
comprobar("imagen distinta: no se marca como duplicado", buscarDuplicado("ccc", B, previos) === null);
comprobar("se ignoran las rechazadas y las de otro tamano", buscarDuplicado("zzz", A, [previos[1], { archivo: "x", sha256_archivo: "q", gris: new Uint8Array(10) }]) === null);
comprobar("diferenciaMedia", diferenciaMedia(new Uint8Array([0, 10]), new Uint8Array([4, 6])) === 4);

const p = softmax([2, 0]);
comprobar("softmax suma 1 y ordena", Math.abs(p[0] + p[1] - 1) < 1e-12 && p[0] > p[1]);
comprobar("softmax estable con logits grandes", softmax([1000, 0])[0] === 1 && Number.isFinite(softmax([-1000, 1000])[0]));
const cl = ["normal", "neumonia"];
comprobar("0.70 exacto es concluyente", decidir([0.30, 0.70], cl).concluyente === true);
comprobar("0.69 es no concluyente", decidir([0.31, 0.69], cl).concluyente === false);
comprobar("0.55 normal -> no concluyente pero con clase", decidir([0.55, 0.45], cl).clase === "normal" && !decidir([0.55, 0.45], cl).concluyente);
comprobar("seguroCsv neutraliza formulas", seguroCsv("=cmd") === "'=cmd" && seguroCsv("+1") === "'+1" && seguroCsv("@x") === "'@x" && seguroCsv("-2") === "'-2");
comprobar("seguroCsv respeta nombres normales", seguroCsv("normal_1.jpg") === "normal_1.jpg");
const csv = aCsv([{ a: 'x,"y"', b: "=1+1" }], ["a", "b"]);
comprobar("CSV con BOM, comillas escapadas y formula neutralizada", csv.startsWith("\ufeff") && csv.includes('"x,""y"""') && csv.includes("'=1+1"));
comprobar("configuracion congelada", Object.isFrozen(CFG) && CFG.umbral === 0.70);

console.log(`\nRESULTADO: ${ok} OK, ${fallos} fallas`);
process.exit(fallos ? 1 : 0);
