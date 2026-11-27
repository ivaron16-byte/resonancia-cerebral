import os
import uuid
import math
from collections import deque
from flask import Flask, request, jsonify, render_template, url_for
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image, ImageFilter

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def fast_box_filter(img: np.ndarray, k: int) -> np.ndarray:
    h, w = img.shape
    r = k // 2
    k = 2 * r + 1
    padded = np.pad(img, pad_width=r, mode="edge")
    integral = np.zeros((h + 2 * r + 1, w + 2 * r + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    box_sum = (
        integral[k:, k:]
        - integral[:-k, k:]
        - integral[k:, :-k]
        + integral[:-k, :-k]
    )
    return box_sum / float(k * k)


def calcular_umbral_otsu(img_norm: np.ndarray) -> float:
    counts, _ = np.histogram(img_norm.ravel(), bins=256, range=(0.0, 1.0))
    total = counts.sum()
    if total == 0:
        return 0.1
    p = counts.astype(np.float64) / total
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega) + 1e-12
    sigma_b_sq = ((mu_t * omega - mu) ** 2) / denom
    return int(np.argmax(sigma_b_sq)) / 255.0


def fill_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    pad = np.zeros((h + 2, w + 2), dtype=bool)
    pad[1:-1, 1:-1] = mask
    bg = (~pad).tolist()
    ph, pw = h + 2, w + 2
    visited = [[False] * pw for _ in range(ph)]

    q = deque([(0, 0)])
    visited[0][0] = True
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while q:
        r, c = q.popleft()
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ph and 0 <= nc < pw:
                if bg[nr][nc] and not visited[nr][nc]:
                    visited[nr][nc] = True
                    q.append((nr, nc))

    vis_arr = np.array(visited, dtype=bool)
    return ~vis_arr[1:-1, 1:-1]


def extraer_componentes(mask: np.ndarray, min_area: int):
    h, w = mask.shape
    m_list = mask.tolist()
    visited = [[False] * w for _ in range(h)]
    mask_limpia = np.zeros((h, w), dtype=bool)
    comps = []

    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    r_indices, c_indices = np.nonzero(mask)

    for r0, c0 in zip(r_indices.tolist(), c_indices.tolist()):
        if visited[r0][c0]:
            continue
        visited[r0][c0] = True
        q = deque([(r0, c0)])
        rows_comp = []
        cols_comp = []

        while q:
            r, c = q.popleft()
            rows_comp.append(r)
            cols_comp.append(c)
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    if m_list[nr][nc] and not visited[nr][nc]:
                        visited[nr][nc] = True
                        q.append((nr, nc))

        if len(rows_comp) >= min_area:
            r_arr = np.array(rows_comp, dtype=np.int32)
            c_arr = np.array(cols_comp, dtype=np.int32)
            mask_limpia[r_arr, c_arr] = True
            comps.append({"rows": r_arr, "cols": c_arr, "area": len(rows_comp)})

    return mask_limpia, comps


def erode_mask(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    if steps <= 0 or not np.any(mask):
        return mask.copy()
    pil_img = Image.fromarray((mask.astype(np.uint8)) * 255)
    for _ in range(steps):
        pil_img = pil_img.filter(ImageFilter.MinFilter(3))
    return np.array(pil_img) > 0


def dilate_mask(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    if steps <= 0 or not np.any(mask):
        return mask.copy()
    pil_img = Image.fromarray((mask.astype(np.uint8)) * 255)
    for _ in range(steps):
        pil_img = pil_img.filter(ImageFilter.MaxFilter(3))
    return np.array(pil_img) > 0


def max_inscribed_radius(mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    pil_img = Image.fromarray((mask.astype(np.uint8)) * 255)
    radius = 0
    while True:
        pil_img = pil_img.filter(ImageFilter.MinFilter(3))
        if not np.any(np.array(pil_img) > 0):
            break
        radius += 1
        if radius > 300:
            break
    return float(radius)


def convex_hull_mask(rows: np.ndarray, cols: np.ndarray, h: int, w: int) -> np.ndarray:
    hull_mask = np.zeros((h, w), dtype=bool)
    pts = np.unique(np.column_stack((cols, rows)), axis=0)
    if len(pts) < 3:
        return hull_mask

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    m = len(hull)
    if m < 3:
        return hull_mask

    min_c = np.full(h, np.inf)
    max_c = np.full(h, -np.inf)

    for i in range(m):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % m]
        r_start = max(0, min(y1, y2))
        r_end = min(h - 1, max(y1, y2))
        if y1 == y2:
            if 0 <= y1 < h:
                min_c[y1] = min(min_c[y1], min(x1, x2))
                max_c[y1] = max(max_c[y1], max(x1, x2))
        else:
            for r in range(r_start, r_end + 1):
                x_int = x1 + (r - y1) * (x2 - x1) / float(y2 - y1)
                min_c[r] = min(min_c[r], x_int)
                max_c[r] = max(max_c[r], x_int)

    for r in range(h):
        if min_c[r] <= max_c[r]:
            c_a = max(0, int(math.floor(min_c[r])))
            c_b = min(w - 1, int(math.ceil(max_c[r])))
            if c_a <= c_b:
                hull_mask[r, c_a : c_b + 1] = True

    return hull_mask


def desplazar_columnas(mat: np.ndarray, shift: int) -> np.ndarray:
    out = np.zeros_like(mat)
    if shift == 0:
        return mat.copy()
    elif shift > 0:
        out[:, shift:] = mat[:, :-shift]
    else:
        s = abs(shift)
        out[:, :-s] = mat[:, s:]
    return out


def obtener_contorno(mask: np.ndarray) -> np.ndarray:
    erosion = erode_mask(mask, 1)
    perim = mask & ~erosion
    return fast_box_filter(perim.astype(np.float64), 3) > 0


def analizar_resonancia_axial(ruta_imagen: str) -> dict:
    if not os.path.isfile(ruta_imagen):
        return {"error": "Archivo no encontrado en la ruta enviada por XAMPP."}

    carpeta = os.path.dirname(ruta_imagen)
    nombre_base = os.path.splitext(os.path.basename(ruta_imagen))[0]

    # 1. Lectura y normalización
    pil_gray = Image.open(ruta_imagen).convert("L")
    img_d = np.array(pil_gray, dtype=np.float64)
    h, w = img_d.shape

    img_norm = (img_d - img_d.min()) / (img_d.max() - img_d.min() + 1e-12)
    img_suave = fast_box_filter(img_norm, 5)

    # 2. Segmentación intracraneal (excluye cráneo)
    umbral_otsu = calcular_umbral_otsu(img_suave)
    raw_head = img_suave > max(0.07, umbral_otsu * 0.38)
    _, comp_head = extraer_componentes(raw_head, round(0.05 * h * w))

    if not comp_head:
        return {"error": "No se detectó una estructura craneal/cerebral válida en la imagen."}

    cabeza = max(comp_head, key=lambda c: c["area"])
    head_mask = np.zeros((h, w), dtype=bool)
    head_mask[cabeza["rows"], cabeza["cols"]] = True
    filled_head = fill_holes(head_mask)

    radio_head = max_inscribed_radius(filled_head)
    thin_scalp = filled_head & ~erode_mask(filled_head, max(4, round(0.065 * radio_head)))
    outer_band = filled_head & ~erode_mask(filled_head, max(6, round(0.13 * radio_head)))
    dark_skull = outer_band & (img_suave < max(0.12, umbral_otsu * 0.72))

    intracranial_cand = filled_head & ~thin_scalp & ~dark_skull
    _, comp_brain = extraer_componentes(intracranial_cand, round(0.04 * h * w))

    if not comp_brain:
        mask_cerebro = erode_mask(filled_head, max(8, round(0.10 * radio_head)))
    else:
        cerebro_max = max(comp_brain, key=lambda c: c["area"])
        brain_core = np.zeros((h, w), dtype=bool)
        brain_core[cerebro_max["rows"], cerebro_max["cols"]] = True
        mask_cerebro = fill_holes(brain_core)

    area_cerebro = int(np.sum(mask_cerebro))
    if area_cerebro < 500:
        return {"error": "El área cerebral segmentada es insuficiente para el análisis."}

    # 3. Análisis de intensidad y simetría bilateral
    rows_c, cols_c = np.nonzero(mask_cerebro)
    r1, r2 = int(rows_c.min()), int(rows_c.max())
    c1, c2 = int(cols_c.min()), int(cols_c.max())

    sub_brain = img_suave[r1 : r2 + 1, c1 : c2 + 1]
    sub_mask = mask_cerebro[r1 : r2 + 1, c1 : c2 + 1]
    sub_h, sub_w = sub_brain.shape

    vals_all = sub_brain[sub_mask]
    p25 = np.percentile(vals_all, 25)
    vals_parenchyma = vals_all[vals_all >= p25] if np.sum(vals_all >= p25) >= 50 else vals_all

    med_normal = float(np.median(vals_parenchyma))
    mad_normal = 1.4826 * float(np.median(np.abs(vals_parenchyma - med_normal))) + 1e-12
    z_score = (sub_brain - med_normal) / mad_normal

    mejor_shift = 0
    menor_diff = float("inf")
    sub_brain_suave = fast_box_filter(sub_brain, 9)

    for shift in range(-12, 13, 2):
        flipped = desplazar_columnas(sub_brain_suave[:, ::-1], shift)
        mask_flip = desplazar_columnas(sub_mask[:, ::-1], shift)
        inter = sub_mask & mask_flip
        if np.sum(inter) > 0.65 * area_cerebro:
            diff_val = float(np.median(np.abs(sub_brain_suave[inter] - flipped[inter])))
            if diff_val < menor_diff:
                menor_diff = diff_val
                mejor_shift = shift

    sub_brain_flip = desplazar_columnas(sub_brain_suave[:, ::-1], mejor_shift)
    sub_mask_flip = desplazar_columnas(sub_mask[:, ::-1], mejor_shift)
    mascara_simetria = sub_mask & sub_mask_flip
    dif_asim = np.maximum(0.0, sub_brain_suave - sub_brain_flip) * mascara_simetria

    # 4. Detección unificada (Foco hiperintenso + Masa sólida con halo/media luna)
    foco_brillante = mascara_simetria & (z_score > 1.7) & (dif_asim > 0.075)
    cuerpo_brillante = mascara_simetria & (z_score > 0.55) & (dif_asim > 0.055)

    # Capturar también masas sólidas homogéneas rodeadas por media luna brillante
    media_local = fast_box_filter(sub_brain, 9)
    std_local = np.sqrt(np.maximum(0.0, fast_box_filter(sub_brain ** 2, 9) - media_local ** 2))
    region_solida = sub_mask & ~foco_brillante & (std_local < 0.055) & (z_score > 0.05) & (z_score < 2.2)

    pasos_ap = max(3, round(0.03 * radio_head))
    nodulos_solidos = dilate_mask(erode_mask(region_solida, pasos_ap), pasos_ap) & sub_mask
    _, comp_nod = extraer_componentes(nodulos_solidos, max(150, round(0.015 * area_cerebro)))

    halo_dilatado = dilate_mask(foco_brillante, 5)
    masas_con_halo = np.zeros((sub_h, sub_w), dtype=bool)

    for nod in comp_nod:
        if nod["area"] > 0.45 * area_cerebro:
            continue
        sub_nod = np.zeros((sub_h, sub_w), dtype=bool)
        sub_nod[nod["rows"], nod["cols"]] = True
        sub_nod = fill_holes(sub_nod)

        borde = dilate_mask(sub_nod, 4) & ~sub_nod
        solape_halo = np.sum(borde & halo_dilatado) / (np.sum(borde) + 1e-12)
        if solape_halo >= 0.18:
            halo_local = foco_brillante & dilate_mask(sub_nod, 6)
            union_nod = fill_holes(sub_nod | halo_local) & sub_mask
            r_u, c_u = np.nonzero(union_nod)
            hull_u = convex_hull_mask(r_u, c_u, sub_h, sub_w) & sub_mask
            masas_con_halo = masas_con_halo | hull_u

    lesion_total = foco_brillante | cuerpo_brillante | masas_con_halo
    lesion_total = dilate_mask(erode_mask(lesion_total, 2), 2) & sub_mask
    lesion_total = fill_holes(lesion_total) & sub_mask

    # 5. Selección de lesiones válidas (sin descartar por forma de media luna)
    min_area_tumor = max(120, round(0.012 * area_cerebro))
    max_area_tumor = round(0.45 * area_cerebro)
    _, cand_comp = extraer_componentes(lesion_total, min_area_tumor)

    validos = []
    min_bright_pixels = max(40, round(0.0025 * area_cerebro))
    radio_minimo = max(6.0, 0.055 * radio_head)

    for cand in cand_comp:
        if cand["area"] > max_area_tumor:
            continue
        if np.sum(foco_brillante[cand["rows"], cand["cols"]]) < min_bright_pixels:
            continue
        sub_cand = np.zeros((sub_h, sub_w), dtype=bool)
        sub_cand[cand["rows"], cand["cols"]] = True
        if max_inscribed_radius(sub_cand) < radio_minimo:
            continue
        validos.append(cand)

    if validos:
        max_area_valid = max(v["area"] for v in validos)
        if max_area_valid > 0.03 * area_cerebro:
            validos = [v for v in validos if v["area"] >= 0.25 * max_area_valid]

    mascara_tumor = np.zeros((h, w), dtype=bool)
    cajas_alerta = []
    hallazgos_texto = []
    centro_col = sub_w / 2.0
    centro_row = sub_h / 2.0

    for v in validos:
        rows_g = v["rows"] + r1
        cols_g = v["cols"] + c1
        mascara_tumor[rows_g, cols_g] = True

        mean_c = float(np.mean(v["cols"]))
        mean_r = float(np.mean(v["rows"]))

        if mean_c < centro_col - 0.08 * sub_w:
            hemisferio = "hemisferio derecho"
        elif mean_c > centro_col + 0.08 * sub_w:
            hemisferio = "hemisferio izquierdo"
        else:
            hemisferio = "línea media / región central"

        if mean_r < centro_row - 0.08 * sub_h:
            region = "anterior (frontal)"
        elif mean_r > centro_row + 0.08 * sub_h:
            region = "posterior (parieto-occipital)"
        else:
            region = "media (temporo-parietal)"

        porcentaje_masa = (v["area"] / float(area_cerebro)) * 100.0
        hallazgos_texto.append(
            f"masa focal en {hemisferio}, región {region} ({porcentaje_masa:.2f}% del área cerebral)"
        )

        cajas_alerta.append(
            (
                max(0, int(rows_g.min()) - 6),
                min(h - 1, int(rows_g.max()) + 6),
                max(0, int(cols_g.min()) - 6),
                min(w - 1, int(cols_g.max()) + 6),
            )
        )

    # 6. Diagnóstico técnico
    asimetria_media = float(
        np.mean(np.abs(sub_brain_suave[mascara_simetria] - sub_brain_flip[mascara_simetria]))
    ) * 100.0

    if hallazgos_texto:
        estado = "POSIBLE ANOMALÍA / MASA CEREBRAL DETECTADA"
        es_normal = False
        detalle = (
            f"Se identificó {len(hallazgos_texto)} lesión(es) compatible(s) con masa ocupante de espacio: "
            f"{'; '.join(hallazgos_texto)}. Índice de asimetría hemisférica: {asimetria_media:.1f}%."
        )
    elif asimetria_media >= 11.5:
        estado = "ASIMETRÍA HEMISFÉRICA SIGNIFICATIVA"
        es_normal = False
        detalle = (
            f"Se detecta asimetría estructural elevada ({asimetria_media:.1f}% > 8.5%) o desplazamiento "
            f"de línea media sin foco hiperintenso delimitado. Se recomienda correlación clínica."
        )
    else:
        estado = "CEREBRO DENTRO DE PARÁMETROS NORMALES"
        es_normal = True
        detalle = (
            f"Parénquima cerebral simétrico sin masas focales ni desviación de línea media. "
            f"Índice de asimetría hemisférica: {asimetria_media:.1f}% (dentro del rango normal < 8.5%)."
        )

    # 7. Renderizado visual (Cian = cerebro, Rojo = tumor y recuadro)
    v_min = max(0.0, med_normal - 2.6 * mad_normal)
    v_max = min(1.0, med_normal + 3.4 * mad_normal)
    img_vis = np.clip((img_suave - v_min) / (v_max - v_min + 1e-12), 0.0, 1.0)
    img_gris8 = np.round(img_vis * 255.0).astype(np.uint8)
    img_salida = np.stack([img_gris8, img_gris8, img_gris8], axis=-1)

    contorno_cerebro = obtener_contorno(mask_cerebro)
    contorno_tumor = obtener_contorno(mascara_tumor)

    img_salida[contorno_cerebro, 0] = 0
    img_salida[contorno_cerebro, 1] = np.maximum(img_salida[contorno_cerebro, 1], 220)
    img_salida[contorno_cerebro, 2] = 255

    r_ch = img_salida[:, :, 0].astype(np.float64)
    g_ch = img_salida[:, :, 1].astype(np.float64)
    b_ch = img_salida[:, :, 2].astype(np.float64)

    r_ch[mascara_tumor] = np.minimum(255.0, r_ch[mascara_tumor] * 0.55 + 130.0)
    g_ch[mascara_tumor] *= 0.55
    b_ch[mascara_tumor] *= 0.55

    img_salida[:, :, 0] = r_ch.astype(np.uint8)
    img_salida[:, :, 1] = g_ch.astype(np.uint8)
    img_salida[:, :, 2] = b_ch.astype(np.uint8)

    img_salida[contorno_tumor, 0] = 255
    img_salida[contorno_tumor, 1] = 0
    img_salida[contorno_tumor, 2] = 0

    grosor = 2
    for r1b, r2b, c1b, c2b in cajas_alerta:
        img_salida[r1b : min(h, r1b + grosor + 1), c1b : c2b + 1] = [255, 40, 40]
        img_salida[max(0, r2b - grosor) : r2b + 1, c1b : c2b + 1] = [255, 40, 40]
        img_salida[r1b : r2b + 1, c1b : min(w, c1b + grosor + 1)] = [255, 40, 40]
        img_salida[r1b : r2b + 1, max(0, c2b - grosor) : c2b + 1] = [255, 40, 40]

    nombre_salida = f"{nombre_base}_cerebro_analizado.png"
    Image.fromarray(img_salida).save(os.path.join(carpeta, nombre_salida))

    return {
        "estado": estado,
        "es_normal": es_normal,
        "detalle": detalle,
        "imagen_salida": nombre_salida,
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/analizar", methods=["POST"])
def analizar():
    if "imagen_resonancia" not in request.files:
        return jsonify({"error": "No se recibió ninguna imagen válida."}), 400

    archivo = request.files["imagen_resonancia"]
    if archivo.filename == "":
        return jsonify({"error": "No se seleccionó ningún archivo."}), 400

    try:
        nombre_limpio = secure_filename(archivo.filename)
        nombre_unico = f"rm_{uuid.uuid4().hex[:10]}_{nombre_limpio}"
        ruta_guardado = os.path.join(app.config["UPLOAD_FOLDER"], nombre_unico)
        archivo.save(ruta_guardado)

        resultado = analizar_resonancia_axial(ruta_guardado)
        if "error" in resultado:
            return jsonify(resultado), 400

        resultado["url_original"] = url_for("static", filename=f"uploads/{nombre_unico}")
        resultado["url_procesada"] = url_for("static", filename=f"uploads/{resultado['imagen_salida']}")
        return jsonify(resultado), 200
    except Exception as e:
        return jsonify({"error": f"Error al procesar la resonancia en Python: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)