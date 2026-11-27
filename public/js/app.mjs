// app.mjs - interfaz bilingue (espanol / ingles). Todo se ejecuta en el navegador: no hay envios de imagenes ni de datos.
// Seguridad: nada de innerHTML con datos del usuario (solo textContent/createElement), sin eval, sin scripts de terceros.
import * as ort from "../vendor/ort-1.31.1/ort.wasm.min.mjs";
import {
  CFG, ErrorEntrada, validarBytes, aGris, hayTransparencia, avisosImagen,
  reducirBilineal, aTensor, softmax, decidir, hex, aCsv, rechazarSiColor, rechazarSiUniforme, buscarDuplicado,
} from "./core.mjs";

const $ = (id) => document.getElementById(id);
const MAX_ARCHIVOS = 50;
const RUTA_MODELO = "model/modelo.json";
const NOMBRE_CLASE = { normal: ["normal", "normal"], neumonia: ["neumonía", "pneumonia"] };
const nombreClase = (c) => NOMBRE_CLASE[c] ?? [c, c];
const pct = () => Math.round(CFG.umbral * 100);

let sesion = null;
let meta = null;
const registros = [];            // una entrada por archivo procesado (tabla, CSV y panel de detalle)

// ------------------------------------------------------------------ texto bilingue (siempre con textContent)
function llenarBi(el, es, en) {
  const a = document.createElement("span"); a.className = "es"; a.textContent = es;
  const b = document.createElement("span"); b.className = "en"; b.lang = "en"; b.textContent = en;
  el.replaceChildren(a, document.createTextNode(" / "), b);
}
const setBi = (id, es, en) => llenarBi($(id), es, en);
function bi(es, en) { const s = document.createElement("span"); llenarBi(s, es, en); return s; }

class ErrorModelo extends Error {
  constructor(es, en) { super(es); this.en = en; }
}

function pildora(estado, es, en) {
  const p = $("pildora");
  p.classList.toggle("listo", estado === "listo");
  p.classList.toggle("error", estado === "error");
  llenarBi($("pildora-texto"), es, en);
}

// ------------------------------------------------------------------ carga del modelo
function validarMeta(m) {
  const ok = m && typeof m === "object" &&
    /^blobs\/modelo-[0-9a-f]{12}\.onnx$/.test(m.archivo) &&
    /^[0-9a-f]{64}$/.test(m.sha256) &&
    Number.isInteger(m.bytes) && m.bytes > 0 && m.bytes < 90 * 1048576 &&
    Array.isArray(m.clases) && m.clases.length >= 2 && m.clases.length <= 20 &&
    m.clases.every((c) => typeof c === "string" && c.length > 0 && c.length < 40) &&
    Number.isInteger(m.size) && m.size >= 28 && m.size <= 512 &&
    typeof m.entrada === "string" && typeof m.salida === "string";
  if (!ok) throw new ErrorModelo("modelo.json no es válido", "modelo.json is not valid");
  return m;
}

async function descargarModelo(m, alProgreso) {
  const r = await fetch(`model/${m.archivo}`, { credentials: "omit", referrerPolicy: "no-referrer" });
  if (!r.ok || !r.body) {
    throw new ErrorModelo(`descarga fallida (HTTP ${r.status})`, `download failed (HTTP ${r.status})`);
  }
  const lector = r.body.getReader(), partes = [];
  let leidos = 0;
  for (;;) {
    const { done, value } = await lector.read();
    if (done) break;
    partes.push(value); leidos += value.length;
    if (leidos > m.bytes) throw new ErrorModelo("tamaño mayor al declarado", "larger than declared");
    alProgreso(Math.min(1, leidos / m.bytes));
  }
  if (leidos !== m.bytes) {
    throw new ErrorModelo("tamaño distinto del declarado", "size differs from declared");
  }
  const buf = new Uint8Array(leidos);
  let o = 0;
  for (const p of partes) { buf.set(p, o); o += p.length; }
  const sha = hex(await crypto.subtle.digest("SHA-256", buf));
  if (sha !== m.sha256) {
    throw new ErrorModelo("huella SHA-256 distinta (el archivo pudo alterarse o dañarse)",
      "SHA-256 fingerprint mismatch (the file may be altered or damaged)");
  }
  return buf;
}

async function iniciar() {
  try {
    const r = await fetch(RUTA_MODELO, { cache: "no-cache", credentials: "omit", referrerPolicy: "no-referrer" });
    if (!r.ok) {
      throw new ErrorModelo("sin model/modelo.json: ejecuta tools/exportar_onnx.py y sube el proyecto",
        "model/modelo.json not found: run tools/exportar_onnx.py, then redeploy");
    }
    meta = validarMeta(await r.json());
    const bytes = await descargarModelo(meta, (f) => { $("prog-modelo").value = f; });

    ort.env.wasm.wasmPaths = new URL("../vendor/ort-1.31.1/", import.meta.url).href;
    ort.env.wasm.numThreads = 1;          // sin hilos: no exige aislamiento entre origenes
    ort.env.wasm.proxy = false;
    sesion = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    if (sesion.inputNames[0] !== meta.entrada || sesion.outputNames[0] !== meta.salida) {
      throw new ErrorModelo("entradas/salidas distintas de las de modelo.json",
        "inputs/outputs differ from modelo.json");
    }
    setBi("estado-texto", "Modelo listo. Elige tus imágenes.", "Model ready. Pick your images.");
    pildora("listo", `Modelo listo · ${meta.size} px`, `Model ready · ${meta.size} px`);
    $("prog-modelo").classList.add("oculto");
    llenarBi($("pie"), `Modelo: ${meta.archivo.split("/").pop()} · SHA-256 ${meta.sha256.slice(0, 12)}… · entrada ${meta.size} px · ` +
      `«no concluyente» < ${pct()} % (orientativo)`,
      `Model: ${meta.archivo.split("/").pop()} · SHA-256 ${meta.sha256.slice(0, 12)}… · input ${meta.size} px · ` +
      `"inconclusive" < ${pct()} % (rough guide)`);
    crearCabecera();
    habilitar(true);
  } catch (e) {
    console.error(e);
    const es = e instanceof ErrorModelo ? e.message : (e instanceof Error ? e.message : "error desconocido");
    const en = e instanceof ErrorModelo ? e.en : (e instanceof Error ? e.message : "unknown error");
    setBi("estado-texto", `Modelo no cargado: ${es}.`, `Model not loaded: ${en}.`);
    pildora("error", "Sin modelo", "No model");
    $("prog-modelo").classList.add("oculto");
  }
}

function habilitar(si) {
  $("btn-abrir").disabled = !si;
  $("btn-limpiar").disabled = !si;
  $("btn-exportar").disabled = !si;
  $("zona").setAttribute("aria-disabled", String(!si));
}

// ------------------------------------------------------------------ procesamiento de una imagen
async function procesarArchivo(file) {
  const base = {
    fecha_hora: new Date().toISOString().slice(0, 19) + "Z", archivo: file.name,
    sha256_archivo: "", salida_modelo: "(sin resultado)", concluyente: "",
    probs: null, avisos: [], url: null, gris: null, motivo: null,
  };
  try {
    if (file.size > CFG.maxBytes) {
      throw new ErrorEntrada(`supera los ${CFG.maxBytes / 1048576} MB`, `larger than ${CFG.maxBytes / 1048576} MB`);
    }
    let bytes;
    try { bytes = new Uint8Array(await file.arrayBuffer()); }
    catch {
      throw new ErrorEntrada("no se pudo leer (¿es una carpeta o está en uso?)",
        "unreadable (a folder, or open in another program?)");
    }
    const info = validarBytes(file.name, bytes);
    base.sha256_archivo = hex(await crypto.subtle.digest("SHA-256", bytes));

    const blob = new Blob([bytes], { type: info.formato === "png" ? "image/png" : "image/jpeg" });
    const bitmap = await createImageBitmap(blob, {
      imageOrientation: "none", colorSpaceConversion: "none", premultiplyAlpha: "none",
    });
    if (bitmap.width !== info.ancho || bitmap.height !== info.alto) {
      bitmap.close();
      throw new ErrorEntrada("dimensiones distintas de las que indica el archivo", "dimensions differ from those in the file");
    }
    const lado = Math.min(bitmap.width, bitmap.height);
    const sx = (bitmap.width - lado) >> 1, sy = (bitmap.height - lado) >> 1;
    const lienzo = document.createElement("canvas");
    lienzo.width = lienzo.height = lado;
    const ctx = lienzo.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(bitmap, sx, sy, lado, lado, 0, 0, lado, lado);
    bitmap.close();
    const rgba = ctx.getImageData(0, 0, lado, lado).data;
    if (hayTransparencia(rgba)) {
      throw new ErrorEntrada("tiene transparencia: expórtala sin canal alfa",
        "has transparency: export without an alpha channel");
    }
    rechazarSiColor(rgba);                       // una radiografia es en escala de grises

    const gris = reducirBilineal(aGris(rgba, lado * lado), lado, lado, meta.size, meta.size);
    rechazarSiUniforme(gris);                    // vacia, toda negra o toda blanca
    base.avisos = avisosImagen(info.ancho, info.alto, rgba, meta.size);
    const dup = buscarDuplicado(base.sha256_archivo, gris, registros);
    if (dup) {
      base.avisos.push(dup.tipo === "exacto"
        ? { es: `Duplicada: idéntica a «${dup.archivo}», ya incluida en la lista.`,
            en: `Duplicate: identical to "${dup.archivo}", already in the list.` }
        : { es: `Muy parecida a «${dup.archivo}» (dif. media ${dup.diferencia.toFixed(1)} niveles de gris); quizá sea la misma imagen.`,
            en: `Very similar to "${dup.archivo}" (avg. difference ${dup.diferencia.toFixed(1)} gray levels); may be the same image.` });
    }
    const entrada = new ort.Tensor("float32", aTensor(gris, meta.size), [1, 3, meta.size, meta.size]);
    const salida = await sesion.run({ [meta.entrada]: entrada });
    const logits = Array.from(salida[meta.salida].data);
    if (logits.length !== meta.clases.length || logits.some((v) => !Number.isFinite(v))) {
      throw new Error("invalid model output");
    }
    const prob = softmax(logits);
    const d = decidir(prob, meta.clases);
    base.probs = prob; base.gris = gris;
    base.salida_modelo = d.concluyente ? d.clase : "no concluyente";
    base.concluyente = String(d.concluyente);
    base.clase = d.clase; base.esConcluyente = d.concluyente;
    base.url = URL.createObjectURL(blob);
  } catch (e) {
    if (e instanceof ErrorEntrada) {
      base.motivo = { es: e.message, en: e.en };
      base.avisos = [{ es: `Archivo no usado: ${e.message}.`, en: `File not used: ${e.en}.` }];
    } else {
      console.error(e);
      const nombre = e && e.name ? e.name : "desconocido";
      base.motivo = { es: "problema inesperado al procesar el archivo", en: "unexpected problem while processing the file" };
      base.avisos = [{ es: `No se pudo procesar (${nombre}).`, en: `Could not process image (${nombre}).` }];
    }
  }
  registros.push(base);
  agregarFila(registros.length - 1);
  seleccionar(registros.length - 1);
  return base.motivo ? { archivo: file.name, motivo: base.motivo } : null;
}

function mostrarAlerta(rechazados) {
  const caja = $("alerta");
  if (!rechazados.length) { caja.classList.add("oculto"); return; }
  const n = rechazados.length;
  setBi("alerta-texto", n === 1 ? "1 archivo sin procesar:" : `${n} archivos sin procesar:`,
    n === 1 ? "1 file not processed:" : `${n} files not processed:`);
  const ul = $("alerta-lista");
  ul.replaceChildren();
  for (const r of rechazados.slice(0, 10)) {
    const li = document.createElement("li");
    li.append(document.createTextNode(`«${r.archivo}»: `), bi(`${r.motivo.es}.`, `${r.motivo.en}.`));
    ul.appendChild(li);
  }
  if (n > 10) {
    const li = document.createElement("li");
    li.appendChild(bi(`… y ${n - 10} más (ver tabla).`, `… and ${n - 10} more (see table).`));
    ul.appendChild(li);
  }
  caja.classList.remove("oculto");
}

async function procesarLista(lista) {
  if (!sesion) return;
  const archivos = Array.from(lista);
  if (archivos.length > MAX_ARCHIVOS) {
    setBi("estado-texto", `Se procesarán los primeros ${MAX_ARCHIVOS} de ${archivos.length}.`,
      `Only the first ${MAX_ARCHIVOS} of ${archivos.length} are processed.`);
  }
  const rechazados = [];
  habilitar(false);
  try {
    for (const f of archivos.slice(0, MAX_ARCHIVOS)) {
      const r = await procesarArchivo(f);
      if (r) rechazados.push(r);
    }
  } finally {
    habilitar(true);
  }
  mostrarAlerta(rechazados);
}

// ------------------------------------------------------------------ tabla y detalle
function crearCabecera() {
  const tr = document.createElement("tr");
  const cab = [["Archivo", "File"], ["Salida del modelo", "Model output"],
    ...meta.clases.map((c) => { const [es, en] = nombreClase(c); return [`${es} %`, `${en} %`]; }),
    ["Avisos", "Warnings"]];
  for (const [es, en] of cab) {
    const th = document.createElement("th");
    th.scope = "col";
    if (es === en) th.textContent = es; else th.appendChild(bi(es, en));
    tr.appendChild(th);
  }
  $("tabla-cabecera").replaceChildren(tr);
}

function salidaVisible(r) {
  if (!r.probs) return ["(sin resultado)", "(no result)"];
  if (!r.esConcluyente) return ["no concluyente", "inconclusive"];
  return nombreClase(r.clase);
}

function agregarFila(i) {
  const r = registros[i];
  const tr = document.createElement("tr");
  tr.dataset.indice = String(i);
  const [sEs, sEn] = salidaVisible(r);
  const celdas = [r.archivo, null,
    ...meta.clases.map((_, k) => (r.probs ? (100 * r.probs[k]).toFixed(1) : "-")), String(r.avisos.length)];
  celdas.forEach((t, k) => {
    const td = document.createElement("td");
    if (k === 0) {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = t; b.title = t;
      b.addEventListener("click", () => seleccionar(i));
      td.appendChild(b);
    } else if (k === 1) {
      td.appendChild(sEs === sEn ? document.createTextNode(sEs) : bi(sEs, sEn));
    } else td.textContent = t;
    tr.appendChild(td);
  });
  $("tabla-cuerpo").appendChild(tr);
}

function seleccionar(i) {
  for (const tr of $("tabla-cuerpo").children) {
    tr.setAttribute("aria-selected", String(Number(tr.dataset.indice) === i));
  }
  const r = registros[i];
  const nombre = $("nombre-archivo");
  if (r) {
    nombre.replaceChildren(bi("Archivo", "File"),
      document.createTextNode(`: ${r.archivo}` + (r.sha256_archivo ? ` · SHA-256 ${r.sha256_archivo.slice(0, 12)}…` : "")));
  } else nombre.textContent = "";
  const hayImagen = !!(r && r.url && r.gris);
  $("sin-imagen").classList.toggle("oculto", hayImagen);
  $("vista-original").classList.toggle("oculto", !hayImagen);
  $("fig-modelo").classList.toggle("oculto", !hayImagen);
  if (hayImagen) {
    $("vista-original").src = r.url;
    const cv = $("vista-modelo"), ctx = cv.getContext("2d");
    cv.width = cv.height = meta.size;
    const datos = ctx.createImageData(meta.size, meta.size);
    for (let p = 0; p < r.gris.length; p++) {
      datos.data[p * 4] = datos.data[p * 4 + 1] = datos.data[p * 4 + 2] = r.gris[p];
      datos.data[p * 4 + 3] = 255;
    }
    ctx.putImageData(datos, 0, 0);
    setBi("leyenda-modelo", `Así ve el modelo (${meta.size} px)`, `Model's view (${meta.size} px)`);
  } else if (r) setBi("sin-imagen", "Sin imagen para mostrar.", "No image to show.");
  else setBi("sin-imagen", "Aún no hay imagen.", "No image yet.");

  const res = $("resultado");
  res.className = "resultado";
  const barras = $("barras");
  barras.replaceChildren();
  if (!r || !r.probs) {
    if (r) { llenarBi(res, "Sin resultado", "No result"); setBi("nota", "No hay predicción para este archivo.", "No prediction for this file."); }
    else { res.textContent = "-"; $("nota").textContent = ""; }
  } else {
    const [cEs, cEn] = nombreClase(r.clase);
    if (r.esConcluyente) llenarBi(res, `Salida del modelo: ${cEs}`, `Model output: ${cEn}`);
    else llenarBi(res, `No concluyente (ninguna ≥ ${pct()} %)`, `Inconclusive (none ≥ ${pct()} %)`);
    res.classList.add(r.esConcluyente ? "concluyente" : "duda");
    setBi("nota", "Es la clase con mayor puntuación del modelo; no es un diagnóstico. Un porcentaje alto no implica acierto.",
      "The model's top-scoring class; not a diagnosis. A high percentage does not mean it is correct.");
    meta.clases.forEach((c, k) => {
      const [es, en] = nombreClase(c);
      const fila = document.createElement("div");
      fila.className = "fila-barra";
      const nom = document.createElement("span");
      nom.appendChild(es === en ? document.createTextNode(es) : bi(es, en));
      const barra = document.createElement("progress"); barra.max = 100; barra.value = 100 * r.probs[k];
      barra.setAttribute("aria-label", `Probabilidad de ${es} / Probability of ${en}`);
      const num = document.createElement("span"); num.textContent = `${(100 * r.probs[k]).toFixed(1)} %`;
      fila.append(nom, barra, num);
      barras.appendChild(fila);
    });
  }
  const ul = $("avisos");
  ul.replaceChildren();
  const avisos = r && r.avisos.length ? r.avisos : [{ es: "Sin avisos.", en: "No warnings." }];
  for (const a of avisos) { const li = document.createElement("li"); li.appendChild(bi(a.es, a.en)); ul.appendChild(li); }
}

function limpiar() {
  for (const r of registros) if (r.url) URL.revokeObjectURL(r.url);
  registros.length = 0;
  $("tabla-cuerpo").replaceChildren();
  $("vista-original").removeAttribute("src");
  mostrarAlerta([]);
  seleccionar(-1);
}

function exportar() {
  if (!registros.length) {
    setBi("estado-texto", "Nada que exportar todavía.", "Nothing to export yet.");
    return;
  }
  const campos = ["fecha_hora", "archivo", "sha256_archivo", "salida_modelo", "concluyente",
    ...meta.clases.map((c) => `prob_${c}`), "avisos", "modelo", "sha256_modelo", "entrada_px", "umbral_no_concluyente"];
  const filas = registros.map((r) => {
    const f = {
      fecha_hora: r.fecha_hora, archivo: r.archivo, sha256_archivo: r.sha256_archivo,
      salida_modelo: r.salida_modelo, concluyente: r.concluyente, avisos: r.avisos.map((a) => `${a.es} / ${a.en}`).join(" | "),
      modelo: meta.archivo.split("/").pop(), sha256_modelo: meta.sha256, entrada_px: meta.size,
      umbral_no_concluyente: CFG.umbral,
    };
    meta.clases.forEach((c, k) => { f[`prob_${c}`] = r.probs ? r.probs[k].toFixed(4) : ""; });
    return f;
  });
  const blob = new Blob([aCsv(filas, campos)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = "resultados.csv";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ------------------------------------------------------------------ eventos
const entrada = $("archivos"), zona = $("zona");
$("btn-abrir").addEventListener("click", () => entrada.click());
$("btn-exportar").addEventListener("click", exportar);
$("btn-limpiar").addEventListener("click", limpiar);
$("btn-otra").addEventListener("click", () => entrada.click());
entrada.addEventListener("change", () => { const l = Array.from(entrada.files); entrada.value = ""; procesarLista(l); });
zona.addEventListener("click", () => { if (sesion) entrada.click(); });
zona.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && sesion) { e.preventDefault(); entrada.click(); } });
for (const ev of ["dragenter", "dragover"]) {
  zona.addEventListener(ev, (e) => { e.preventDefault(); if (sesion) zona.classList.add("activa"); });
}
for (const ev of ["dragleave", "drop"]) zona.addEventListener(ev, () => zona.classList.remove("activa"));
zona.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer) procesarLista(e.dataTransfer.files); });
// Un archivo soltado fuera de la zona no debe abrirse en la pestana (navegar a el).
for (const ev of ["dragover", "drop"]) window.addEventListener(ev, (e) => e.preventDefault());

iniciar();
