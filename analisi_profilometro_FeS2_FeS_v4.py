# -*- coding: utf-8 -*-
"""
Analisi automatica dei profili Veeco Dektak 8 - campioni di FeS2 (pirite) e di FeS.

Il programma:
- legge tutti i CSV nelle cartelle profilometro_1 e profilometro_2;
- considera le tracce principale e perpendicolare dello stesso codice come un unico campione;
- riconosce le ripetizioni nominate, ad esempio, "C6.csv" / "C6_2.csv" e
  "B4 perpendicolare.csv" / "B4 perpendicolare_2.csv";
- abbina i file usando il codice del campione, anche se sono in cartelle diverse;
- sfrutta il verso di scansione dichiarato: la punta parte sopra il campione e
  termina sul piano del portacampione;
- rileva bordo e intervallo utile in modo adattivo per ciascun profilo;
- riconosce piu' profili concatenati nello stesso CSV quando la coordinata X si azzera;
- analizza ogni profilo separatamente, mantenendo il riferimento al CSV di origine;
- NON usa l'intero profilo se non riesce a riconoscere il bordo: segnala il profilo;
- normalizza la componente dovuta alla pendenza su una lunghezza di riferimento
  media, calcolata dando lo stesso peso a ciascun campione;
- aggrega le ripetizioni della stessa direzione con la mediana degli IDN;
- conserva anche massimo e dispersione delle ripetizioni per controllare la ripetibilita';
- classifica ogni campione una sola volta. L'indice del campione e' il peggiore
  (massimo) tra gli IDN mediani delle direzioni disponibili; se e' presente una
  sola direzione, usa quella e segnala che la valutazione e' monodirezionale.

Assunzioni fisiche ricavate dalle informazioni dell'utente:
- la scansione inizia sulla superficie della FeS2 (pirite) e di FeS;
- la scansione procede fino al bordo del campione e poi sul portacampione;
- il profilo Z e' espresso in micrometri;
- il raggio nominale della punta e' 2.5 micrometri (viene letto dai metadati
  se disponibile; altrimenti si usa questo valore dichiarato dall'utente).

NOTA: il rilevamento e' automatico ma deve essere verificato sui grafici prodotti.
Se il profilo non rispetta le assunzioni (ad esempio il bordo non e' visibile o
il piano del portacampione non compare alla fine), il file viene segnalato e non
viene usato silenziosamente per la classifica.
"""

from pathlib import Path
import csv
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.stats import theilslopes


# =============================================================================
# 1. CONFIGURAZIONE ESSENZIALE
# =============================================================================

# Avviare Jupyter dalla cartella che contiene queste due cartelle.
ROOT_DIR = Path.cwd()
FOLDERS_TO_READ = ["profilometro_1", "profilometro_2"]
OUTPUT_DIR = ROOT_DIR / "risultati_profilometro"

# Valore dichiarato dall'utente; il programma prova prima a leggerlo dal CSV.
STYLUS_RADIUS_FALLBACK_UM = 2.5

# Non ci sono intervalli manuali da impostare: riconoscimento, smoothing e
# margine del bordo si adattano automaticamente a ciascuna traccia.


# =============================================================================
# 2. LETTURA CSV DEKTAK
# =============================================================================

def _to_float(value):
    try:
        return float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return np.nan


def read_dektak_csv(file_path):
    """Estrae metadati e uno o piu' profili x-z da un CSV Dektak.

    Alcuni export contengono piu' scansioni consecutive nello stesso file:
    ogni scansione ha NumPts punti e la coordinata X riparte da zero. Questi
    reset grandi di X separano profili distinti, non sono inversioni del verso.
    """
    file_path = Path(file_path)
    with file_path.open("r", newline="", encoding="latin1") as f:
        rows = list(csv.reader(f))

    header_index = None
    for i, row in enumerate(rows):
        if row and row[0].strip().lower() == "horizontal distance":
            header_index = i
            break
    if header_index is None:
        raise ValueError("intestazione 'Horizontal Distance' non trovata")

    metadata = {}
    for row in rows[:header_index]:
        if len(row) >= 2 and row[0].strip():
            metadata[row[0].strip()] = row[1].strip()

    units_row = rows[header_index + 1] if header_index + 1 < len(rows) else []
    x_unit = units_row[0].strip() if len(units_row) else ""
    z_unit = units_row[1].strip() if len(units_row) > 1 else ""

    data = []
    for row in rows[header_index + 2:]:
        if len(row) < 2:
            continue
        x = _to_float(row[0])
        z = _to_float(row[1])
        if np.isfinite(x) and np.isfinite(z):
            data.append((x, z))

    arr = np.asarray(data, dtype=float)
    if len(arr) < 100:
        raise ValueError(f"numero insufficiente di punti validi: {len(arr)}")

    # Un nuovo profilo e' identificato da un salto negativo molto piu' grande
    # del normale passo X (tipicamente 2000 -> 0 um). Un piccolo difetto locale
    # di monotonia NON viene scambiato per un nuovo profilo.
    dx_all = np.diff(arr[:, 0])
    positive_steps = dx_all[dx_all > 0]
    if len(positive_steps) == 0:
        raise ValueError("coordinate X prive di incremento: impossibile identificare i profili")
    nominal_dx = float(np.median(positive_steps))
    x_span = float(np.ptp(arr[:, 0]))
    reset_threshold = max(10.0 * nominal_dx, 0.10 * x_span)
    reset_positions = np.where(dx_all < -reset_threshold)[0] + 1
    bounds = np.r_[0, reset_positions, len(arr)]

    profiles = []
    for profile_index, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]), start=1):
        segment = arr[a:b].copy()
        if len(segment) < 100:
            continue

        raw_x = segment[:, 0]
        raw_z = segment[:, 1]
        dx = np.diff(raw_x)

        if np.all(dx > 0):
            x_oriented = raw_x - raw_x[0]
            scan_direction = "crescente"
        elif np.all(dx < 0):
            # Mantiene l'ordine fisico dei punti e orienta la distanza da zero.
            x_oriented = raw_x[0] - raw_x
            scan_direction = "decrescente"
        else:
            # Corregge esclusivamente piccoli ritorni/duplicati locali della X:
            # accumulata monotona + rimozione dei punti con la stessa X corretta.
            # Se il difetto e' esteso, il profilo viene rifiutato, non deformato.
            median_signed_dx = float(np.median(dx))
            if median_signed_dx == 0:
                raise ValueError(
                    f"profilo {profile_index}: coordinate X non monotone e verso ambiguo"
                )
            if median_signed_dx > 0:
                x_temp = raw_x - raw_x[0]
                scan_direction = "crescente (correzione locale X)"
            else:
                x_temp = raw_x[0] - raw_x
                scan_direction = "decrescente (correzione locale X)"
            x_mono = np.maximum.accumulate(x_temp)
            keep = np.r_[True, np.diff(x_mono) > max(nominal_dx * 1e-5, 1e-10)]
            loss_fraction = 1.0 - float(keep.mean())
            if loss_fraction > 0.01:
                raise ValueError(
                    f"profilo {profile_index}: coordinate X non monotone in modo esteso "
                    f"({loss_fraction:.1%} dei punti da correggere)"
                )
            x_oriented = x_mono[keep]
            raw_z = raw_z[keep]

        if len(x_oriented) < 100 or np.any(np.diff(x_oriented) <= 0):
            raise ValueError(f"profilo {profile_index}: coordinate X non ricostruibili")

        profiles.append({
            "x_um": x_oriented,
            "z_um": raw_z,
            "segmento_csv": profile_index,
            "indice_iniziale_csv": int(a),
            "indice_finale_csv_esclusivo": int(b),
            "numero_punti_originali": int(b - a),
            "direzione_coordinate_originale": scan_direction,
        })

    if not profiles:
        raise ValueError("nessun profilo valido trovato nel CSV")

    if x_unit.lower() not in ("um", "µm", "micron", "micrometer", "micrometers"):
        warnings.warn(f"{file_path.name}: unita' X inattesa ({x_unit!r}); verificare i metadati")

    # Avviso se il numero di profili rilevato non coincide con NumPts dichiarato.
    expected_points = _to_float(metadata.get("NumPts", np.nan))
    if np.isfinite(expected_points) and expected_points > 0:
        expected_profiles = len(arr) / expected_points
        if abs(expected_profiles - round(expected_profiles)) > 0.05:
            warnings.warn(
                f"{file_path.name}: {len(arr)} punti letti, NumPts={expected_points:g}; "
                "il numero di segmenti X rilevati e' stato usato come riferimento."
            )

    return {
        "profiles": profiles,
        "metadata": metadata,
        "x_unit": x_unit,
        "z_label": z_unit,
        "numero_profili": len(profiles),
        "punti_totali": int(len(arr)),
        "soglia_reset_x_um": float(reset_threshold),
    }


# =============================================================================
# 3. IDENTIFICAZIONE CAMPIONE / DIREZIONE
# =============================================================================

_PERP_SUFFIX = re.compile(r"[\s_-]*perpendicolare$", flags=re.IGNORECASE)
# Suffisso di ripetizione finale: _2, -2, " 2" oppure " (2)".
# Esempi: C6_2 -> campione C6, replica 2;
#         B4 perpendicolare_2 -> campione B4, direzione perpendicolare, replica 2.
_REPLICATE_SUFFIX = re.compile(r"(?:[\s_-]+(\d+)|\s*\((\d+)\))$")


def parse_file_identity(file_path):
    """Restituisce (codice_campione, direzione, numero_replica) dal nome file."""
    stem = Path(file_path).stem.strip()
    replicate = 1
    repeat_match = _REPLICATE_SUFFIX.search(stem)
    if repeat_match:
        replicate = int(repeat_match.group(1) or repeat_match.group(2))
        stem = stem[:repeat_match.start()].strip(" _-")

    if _PERP_SUFFIX.search(stem):
        sample_id = _PERP_SUFFIX.sub("", stem).strip(" _-")
        orientation = "perpendicolare"
    else:
        sample_id = stem.strip(" _-")
        orientation = "principale"

    if not sample_id:
        raise ValueError(f"codice campione non riconosciuto dal nome file: {Path(file_path).name}")
    return sample_id, orientation, replicate


def identify_sample_and_orientation(file_path):
    """Compatibilita': restituisce solo (campione, direzione)."""
    sample_id, orientation, _ = parse_file_identity(file_path)
    return sample_id, orientation


def _stylus_radius_um(metadata):
    """Legge il raggio dal campo Stylus Type, con fallback a 2.5 um."""
    label = metadata.get("Stylus Type", "")
    match = re.search(r"([0-9]+(?:[.,][0-9]+)?)\s*um", label, flags=re.IGNORECASE)
    if match:
        value = _to_float(match.group(1))
        if np.isfinite(value) and value > 0:
            return float(value), "metadati"
    return float(STYLUS_RADIUS_FALLBACK_UM), "valore dichiarato dall'utente"


# =============================================================================
# 4. RICONOSCIMENTO AUTOMATICO DEL BORDO
# =============================================================================

def _odd_window_points(window_um, dx, n):
    pts = max(5, int(round(window_um / dx)))
    if pts % 2 == 0:
        pts += 1
    max_pts = n if n % 2 else n - 1
    return max(5, min(pts, max_pts))


def detect_sample_surface(x, z, stylus_radius_um):
    """Trova automaticamente il bordo campione-portacampione.

    Vincolo fisico: la scansione comincia sul campione e termina sul portacampione.
    Il bordo corrisponde quindi a una caduta di quota (gradiente negativo).

    Tutte le finestre sono ricavate dalla risoluzione dx e dalla lunghezza della
    scansione; non vanno modificate dall'utente.
    """
    n = len(x)
    dx = float(np.median(np.diff(x)))
    scan_length = float(x[-1] - x[0])
    if n < 100 or dx <= 0 or scan_length <= 0:
        raise ValueError("profilo troppo corto o passo X non valido")

    # Finestre adattive: dipendono dalla lunghezza totale e dalla spaziatura.
    smooth_width_um = min(20.0, max(5.0, 0.004 * scan_length))
    smooth_pts = _odd_window_points(smooth_width_um, dx, n)
    z_smooth = savgol_filter(z, window_length=smooth_pts, polyorder=2, mode="interp")

    # Stima robusta della quota del campione all'inizio e del portacampione alla fine.
    # Usa una finestra finale corta (2% della scansione, tra 20 e 100 um):
    # consente di stimare il portacampione anche quando il bordo e' vicino
    # alla fine della traccia e il tratto di substrato disponibile e' breve.
    end_window_um = min(100.0, max(20.0, 0.02 * scan_length))
    end_pts = min(max(20, int(round(end_window_um / dx))), max(20, n // 5))
    start_level = float(np.median(z[:end_pts]))
    substrate_level = float(np.median(z[-end_pts:]))
    total_drop = start_level - substrate_level

    # Rumore di fondo stimato sull'ultimo tratto, che dovrebbe essere il portacampione.
    tail = z[-end_pts:]
    tail_mad = float(1.4826 * np.median(np.abs(tail - np.median(tail))))

    # Se il profilo non scende dal campione al portacampione, non si forza una scelta.
    min_global_drop = max(8.0 * tail_mad, 3.0)
    if total_drop <= min_global_drop:
        raise ValueError(
            "profilo non coerente con il verso di scansione atteso: la quota iniziale "
            "non risulta sufficientemente maggiore di quella finale"
        )

    derivative = np.gradient(z_smooth, x)
    band_um = max(20.0, 0.01 * scan_length)

    # I candidati sono ordinati dal salto negativo piu' intenso al meno intenso.
    # Un candidato e' accettato soltanto se dopo il salto il profilo resta vicino
    # alla quota di fondo misurata alla fine della scansione.
    candidate_order = np.argsort(derivative)[:min(300, n)]
    selected = None
    lower_idx = int(0.02 * n)
    upper_idx = int(0.98 * n)

    for idx in candidate_order:
        if idx < lower_idx or idx > upper_idx:
            continue
        edge_x = float(x[idx])
        before_start = int(np.searchsorted(x, edge_x - 4.0 * band_um, side="left"))
        before_end = int(np.searchsorted(x, edge_x - band_um, side="right"))
        after_start = int(np.searchsorted(x, edge_x + band_um, side="left"))
        after_end = int(np.searchsorted(x, edge_x + 4.0 * band_um, side="right"))
        if before_end - before_start < 10 or after_end - after_start < 10:
            continue

        level_before = float(np.median(z_smooth[before_start:before_end]))
        level_after = float(np.median(z_smooth[after_start:after_end]))
        local_drop = level_before - level_after

        drop_threshold = max(0.35 * total_drop, 6.0 * tail_mad, 3.0)
        end_agreement = max(0.30 * total_drop, 3.0 * tail_mad, 1.0)
        if local_drop >= drop_threshold and abs(level_after - substrate_level) <= end_agreement:
            selected = (int(idx), edge_x, level_before, level_after, local_drop)
            break

    if selected is None:
        raise ValueError(
            "bordo di caduta non riconosciuto con sufficiente affidabilita'; "
            "il profilo non viene usato per evitare di includere il portacampione"
        )

    edge_idx, edge_x, level_before, level_after, local_drop = selected

    # Ampiezza della zona di transizione: si misura dove il gradiente mantiene
    # almeno il 10% del gradiente negativo massimo in corrispondenza del bordo.
    edge_gradient = float(derivative[edge_idx])
    derivative_threshold = 0.10 * abs(edge_gradient)
    left = edge_idx
    right = edge_idx
    while left > 1 and derivative[left - 1] <= -derivative_threshold:
        left -= 1
    while right < n - 2 and derivative[right + 1] <= -derivative_threshold:
        right += 1
    transition_width_um = float(x[right] - x[left])

    # Margine automatico: almeno due raggi della punta, oppure meta' della
    # larghezza della transizione piu' due passi di campionamento.
    edge_margin_um = max(2.0 * stylus_radius_um, 0.5 * transition_width_um + 2.0 * dx)
    edge_margin_um = min(edge_margin_um, 0.02 * scan_length)

    sample_end_x = edge_x - edge_margin_um
    mask = x <= sample_end_x
    if mask.sum() < 100 or float(x[mask][-1] - x[mask][0]) < 100.0:
        raise ValueError("superficie utile troppo corta dopo l'esclusione automatica del bordo")

    # Riferimento del portacampione: mediana dell'ultimo tratto, robusta agli spike.
    return {
        "mask": mask,
        "baseline_um": substrate_level,
        "edge_x_um": edge_x,
        "edge_margin_um": float(edge_margin_um),
        "transition_width_um": transition_width_um,
        "edge_step_um": float(local_drop),
        "start_level_um": start_level,
        "substrate_level_um": substrate_level,
        "smooth_window_um": float(smooth_pts * dx),
        "edge_side": "campione all'inizio; portacampione alla fine",
        "warning": "",
        "z_smooth": z_smooth,
    }


# =============================================================================
# 5. ANALISI DI UNA TRACCIA
# =============================================================================

def robust_linear_fit(x, z, max_points=500):
    """Pendenza robusta Theil-Sen, stimata su punti distribuiti lungo la traccia."""
    if len(x) < 10:
        raise ValueError("troppi pochi punti per stimare la pendenza")
    idx = np.linspace(0, len(x) - 1, min(max_points, len(x))).astype(int)
    idx = np.unique(idx)
    slope, intercept, _, _ = theilslopes(z[idx], x[idx], method="joint")
    return float(slope), float(intercept)


def analyze_trace(file_path, root_dir, parsed_profile, metadata,
                  profile_index=1, profile_count=1):
    """Analizza un singolo profilo, anche quando e' contenuto in un CSV multi-profilo."""
    x = parsed_profile["x_um"]
    z = parsed_profile["z_um"]
    radius_um, radius_source = _stylus_radius_um(metadata)
    selection = detect_sample_surface(x, z, radius_um)

    mask = selection["mask"]
    xs = x[mask]
    zs_raw = z[mask]
    # Spessore locale riferito al piano del portacampione.
    zs = zs_raw - selection["baseline_um"]

    slope, intercept = robust_linear_fit(xs, zs)
    residuals = zs - (intercept + slope * xs)
    rq = float(np.sqrt(np.mean(residuals ** 2)))
    sigma_mad = float(1.4826 * np.median(np.abs(residuals - np.median(residuals))))

    sample_id, orientation, replicate = parse_file_identity(file_path)
    try:
        folder_name = Path(file_path).relative_to(root_dir).parts[0]
    except ValueError:
        folder_name = Path(file_path).parent.name

    force_text = metadata.get("Force", "")
    stylus_text = metadata.get("Stylus Type", "")

    record = {
        "campione": sample_id,
        "traccia": orientation,
        "replica": replicate,
        "segmento_csv": int(profile_index),
        "numero_profili_nel_csv": int(profile_count),
        "file": Path(file_path).name,
        "cartella": folder_name,
        "percorso": str(Path(file_path).resolve()),
        "indice_iniziale_csv": parsed_profile["indice_iniziale_csv"],
        "indice_finale_csv_esclusivo": parsed_profile["indice_finale_csv_esclusivo"],
        "direzione_coordinate_originale": parsed_profile["direzione_coordinate_originale"],
        "lunghezza_scansione_um": float(x[-1] - x[0]),
        "numero_punti": int(len(x)),
        "lunghezza_superficie_um": float(xs[-1] - xs[0]),
        "spessore_mediano_um": float(np.median(zs)),
        "spessore_p05_um": float(np.percentile(zs, 5)),
        "spessore_p95_um": float(np.percentile(zs, 95)),
        "intervallo_p95_p05_um": float(np.percentile(zs, 95) - np.percentile(zs, 5)),
        "pendenza_um_mm": float(slope * 1000.0),
        "Rq_residuo_um": rq,
        "sigma_MAD_residuo_um": sigma_mad,
        "bordo_x_um": selection["edge_x_um"],
        "margine_bordo_auto_um": selection["edge_margin_um"],
        "larghezza_transizione_um": selection["transition_width_um"],
        "salto_bordo_locale_um": selection["edge_step_um"],
        "quota_portacampione_um": selection["baseline_um"],
        "finestra_smoothing_auto_um": selection["smooth_window_um"],
        "finestra_riferimento_finale_um": min(100.0, max(20.0, 0.02 * float(x[-1] - x[0]))),
        "raggio_punta_um": radius_um,
        "origine_raggio_punta": radius_source,
        "forza_metadati": force_text,
        "punta_metadati": stylus_text,
        "Sclen_metadati_um": _to_float(metadata.get("Sclen", np.nan)),
        "NumPts_metadati": _to_float(metadata.get("NumPts", np.nan)),
        "avviso": "",
    }

    profile = {
        "x": x,
        "z": z,
        "mask": mask,
        "x_surface": xs,
        "z_surface": zs,
        "baseline": selection["baseline_um"],
        "slope": slope,
        "intercept": intercept,
        "edge_x": selection["edge_x_um"],
        "transition_left_x": selection["edge_x_um"] - selection["transition_width_um"] / 2.0,
        "transition_right_x": selection["edge_x_um"] + selection["transition_width_um"] / 2.0,
        "smooth": selection["z_smooth"],
    }
    return record, profile


# =============================================================================
# 6. SCANSIONE CARTELLE E ANALISI COMPLESSIVA
# =============================================================================

def discover_csv_files(root_dir=ROOT_DIR, folder_names=FOLDERS_TO_READ):
    files = []
    missing = []
    for folder_name in folder_names:
        folder = Path(root_dir) / folder_name
        if not folder.is_dir():
            missing.append(str(folder))
        else:
            files.extend(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".csv")
    if missing:
        print("ATTENZIONE - cartelle non trovate:")
        for item in missing:
            print("  -", item)
    return sorted(files)


def run_analysis(root_dir=ROOT_DIR, folder_names=FOLDERS_TO_READ):
    root_dir = Path(root_dir).resolve()
    files = discover_csv_files(root_dir, folder_names)
    if not files:
        raise FileNotFoundError(
            "Nessun CSV trovato: controlla che ROOT_DIR contenga le cartelle "
            "'profilometro_1' e 'profilometro_2'."
        )

    records = []
    profiles = []
    errors = []
    file_inventory = []

    for file_path in files:
        try:
            sample_id, orientation, replicate = parse_file_identity(file_path)
            parse_name_error = ""
        except Exception as exc:
            sample_id, orientation, replicate = "", "", np.nan
            parse_name_error = str(exc)

        n_profiles = 0
        n_analysed = 0
        n_failed = 0
        file_errors = []
        try:
            if parse_name_error:
                raise ValueError(parse_name_error)
            parsed = read_dektak_csv(file_path)
            profile_list = parsed["profiles"]
            n_profiles = len(profile_list)
            metadata = parsed["metadata"]

            for profile_index, parsed_profile in enumerate(profile_list, start=1):
                try:
                    record, profile = analyze_trace(
                        file_path, root_dir, parsed_profile, metadata,
                        profile_index=profile_index, profile_count=n_profiles
                    )
                    records.append(record)
                    profiles.append(profile)
                    n_analysed += 1
                except Exception as exc:
                    n_failed += 1
                    message = f"profilo {profile_index}/{n_profiles}: {exc}"
                    file_errors.append(message)
                    errors.append({
                        "campione": sample_id,
                        "traccia": orientation,
                        "file": str(file_path),
                        "segmento_csv": profile_index,
                        "errore": str(exc),
                    })
                    print(f"PROFILO NON ANALIZZATO: {file_path.name} [{profile_index}/{n_profiles}] -> {exc}")

            if n_analysed == n_profiles and n_profiles > 0:
                status = "analizzato"
            elif n_analysed > 0:
                status = "parzialmente analizzato"
            else:
                status = "non analizzato"
                if n_profiles == 0:
                    file_errors.append("nessun profilo valido trovato nel CSV")
        except Exception as exc:
            status = "non analizzato"
            n_failed = max(n_failed, 1)
            file_errors.append(str(exc))
            errors.append({
                "campione": sample_id,
                "traccia": orientation,
                "file": str(file_path),
                "segmento_csv": np.nan,
                "errore": str(exc),
            })
            print(f"FILE NON ANALIZZATO: {file_path.name} -> {exc}")

        try:
            folder_name = file_path.relative_to(root_dir).parts[0]
        except ValueError:
            folder_name = file_path.parent.name
        file_inventory.append({
            "campione": sample_id,
            "traccia": orientation,
            "replica_nome_file": replicate,
            "file": file_path.name,
            "cartella": folder_name,
            "percorso": str(file_path.resolve()),
            "numero_profili_csv": n_profiles,
            "profili_analizzati": n_analysed,
            "profili_non_analizzati": n_failed,
            "stato": status,
            "errore": " | ".join(file_errors),
        })

    if not records:
        raise RuntimeError("Nessun profilo e' stato analizzato correttamente. Controlla i file e i grafici.")

    traces = pd.DataFrame(records)
    inventory = pd.DataFrame(file_inventory)

    # Lunghezza di riferimento: media dei profili per ciascuna direzione,
    # poi media delle direzioni disponibili per campione e infine media tra
    # campioni. Ogni campione pesa una volta, non ogni segmento del CSV.
    length_per_direction = traces.groupby(["campione", "traccia"])["lunghezza_superficie_um"].mean()
    length_per_sample = length_per_direction.groupby(level="campione").mean()
    mean_reference_length = float(length_per_sample.mean())
    traces["lunghezza_riferimento_media_um"] = mean_reference_length

    traces["componente_pendenza_normalizzata_um"] = (
        traces["pendenza_um_mm"].abs() * mean_reference_length / 1000.0 / np.sqrt(12.0)
    )
    traces["IDN_um"] = np.sqrt(
        traces["Rq_residuo_um"] ** 2 + traces["componente_pendenza_normalizzata_um"] ** 2
    )
    traces["IDN_robusto_um"] = np.sqrt(
        traces["sigma_MAD_residuo_um"] ** 2 + traces["componente_pendenza_normalizzata_um"] ** 2
    )

    sample_records = []
    all_sample_ids = sorted(set(inventory["campione"].dropna()) - {""})

    def _values(series):
        return pd.to_numeric(series, errors="coerce").dropna()

    def _median_or_nan(series):
        values = _values(series)
        return float(values.median()) if len(values) else np.nan

    def _max_or_nan(series):
        values = _values(series)
        return float(values.max()) if len(values) else np.nan

    def _min_or_nan(series):
        values = _values(series)
        return float(values.min()) if len(values) else np.nan

    def _range_or_nan(series):
        values = _values(series)
        return float(values.max() - values.min()) if len(values) > 1 else np.nan

    for sample_id in all_sample_ids:
        found = inventory[inventory["campione"] == sample_id]
        good = traces[traces["campione"] == sample_id]
        main = good[good["traccia"] == "principale"]
        perp = good[good["traccia"] == "perpendicolare"]
        found_main = found[found["traccia"] == "principale"]
        found_perp = found[found["traccia"] == "perpendicolare"]

        # Ogni profilo interno al CSV e ogni file di replica sono misurazioni
        # distinte; le mediane vengono calcolate separatamente per orientamento.
        idn_main = _median_or_nan(main["IDN_um"])
        idn_perp = _median_or_nan(perp["IDN_um"])
        robust_main = _median_or_nan(main["IDN_robusto_um"])
        robust_perp = _median_or_nan(perp["IDN_robusto_um"])
        available_direction_ids = [v for v in (idn_main, idn_perp) if np.isfinite(v)]
        available_robust_ids = [v for v in (robust_main, robust_perp) if np.isfinite(v)]

        if available_direction_ids:
            idn_sample = float(max(available_direction_ids))
            worst_orientation = (
                "principale"
                if np.isfinite(idn_main) and (not np.isfinite(idn_perp) or idn_main >= idn_perp)
                else "perpendicolare"
            )
            idn_mean = float(np.mean(available_direction_ids))
            idn_single_scan_max = _max_or_nan(good["IDN_um"])
        else:
            idn_sample = np.nan
            worst_orientation = "non disponibile"
            idn_mean = np.nan
            idn_single_scan_max = np.nan

        idn_robust_sample = float(max(available_robust_ids)) if available_robust_ids else np.nan

        if np.isfinite(idn_main) and np.isfinite(idn_perp):
            coverage = "due direzioni"
        elif np.isfinite(idn_main):
            coverage = "solo principale"
        elif np.isfinite(idn_perp):
            coverage = "solo perpendicolare"
        else:
            coverage = "nessuna traccia analizzata"

        sample_error_text = " | ".join(
            f"{Path(e['file']).name}"
            + (f" profilo {int(e['segmento_csv'])}" if np.isfinite(e.get("segmento_csv", np.nan)) else "")
            + f": {e['errore']}"
            for e in errors if e["campione"] == sample_id
        )

        sample_records.append({
            "campione": sample_id,
            "classificazione_direzioni": coverage,
            "numero_file_trovati": int(len(found)),
            "file_principali_trovati": int(len(found_main)),
            "file_perpendicolari_trovati": int(len(found_perp)),
            "profili_principali_nel_csv": int(found_main["numero_profili_csv"].sum()) if len(found_main) else 0,
            "profili_perpendicolari_nel_csv": int(found_perp["numero_profili_csv"].sum()) if len(found_perp) else 0,
            "profili_principali_analizzati": int(len(main)),
            "profili_perpendicolari_analizzati": int(len(perp)),
            "coppia_ortogonale_completa": bool(np.isfinite(idn_main) and np.isfinite(idn_perp)),
            "IDN_principale_um": idn_main,
            "IDN_perpendicolare_um": idn_perp,
            "IDN_principale_min_profili_um": _min_or_nan(main["IDN_um"]),
            "IDN_principale_max_profili_um": _max_or_nan(main["IDN_um"]),
            "IDN_principale_range_profili_um": _range_or_nan(main["IDN_um"]),
            "IDN_perpendicolare_min_profili_um": _min_or_nan(perp["IDN_um"]),
            "IDN_perpendicolare_max_profili_um": _max_or_nan(perp["IDN_um"]),
            "IDN_perpendicolare_range_profili_um": _range_or_nan(perp["IDN_um"]),
            "IDN_medio_direzioni_um": idn_mean,
            "IDN_campione_um": idn_sample,
            "IDN_massimo_singolo_profilo_um": idn_single_scan_max,
            "direzione_determinante_IDN": worst_orientation,
            "IDN_robusto_campione_um": idn_robust_sample,
            "spessore_mediano_medio_um": float(good["spessore_mediano_um"].median()) if len(good) else np.nan,
            "differenza_spessori_mediani_um": float(good["spessore_mediano_um"].max() - good["spessore_mediano_um"].min()) if len(good) > 1 else np.nan,
            "lunghezza_media_tracce_um": float(good["lunghezza_superficie_um"].mean()) if len(good) else np.nan,
            "cartelle_origine": "; ".join(sorted(found["cartella"].unique())),
            "piu_profili_stessa_direzione": bool(len(main) > 1 or len(perp) > 1),
            "errori_analisi": sample_error_text,
        })

    samples = pd.DataFrame(sample_records)
    samples = samples.sort_values("IDN_campione_um", ascending=True, na_position="last").reset_index(drop=True)
    valid_rank = samples["IDN_campione_um"].notna()
    samples["posizione_classifica"] = np.nan
    samples.loc[valid_rank, "posizione_classifica"] = np.arange(1, int(valid_rank.sum()) + 1)
    samples["avvertenza_classifica"] = np.where(
        samples["classificazione_direzioni"].isin(["solo principale", "solo perpendicolare"]),
        "indice basato su una sola direzione: confronto meno completo",
        "",
    )
    samples.loc[samples["piu_profili_stessa_direzione"], "avvertenza_classifica"] += (
        " | piu' profili nella stessa direzione: IDN direzionale calcolato come mediana; "
        "range disponibile nelle colonne dedicate"
    )
    samples.loc[samples["errori_analisi"].astype(str).str.len() > 0, "avvertenza_classifica"] += (
        " | almeno un profilo associato al campione non e' stato analizzato"
    )

    errors_df = pd.DataFrame(errors, columns=["campione", "traccia", "file", "segmento_csv", "errore"])
    return traces, samples, profiles, errors_df, inventory, mean_reference_length


# =============================================================================
# 7. GRAFICI ED ESPORTAZIONE
# =============================================================================

def save_profile_control_plots(traces, profiles, output_dir=OUTPUT_DIR):
    profile_dir = Path(output_dir) / "controllo_profili"
    profile_dir.mkdir(parents=True, exist_ok=True)

    for record, prof in zip(traces.to_dict("records"), profiles):
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(prof["x"], prof["z"], linewidth=0.65, label="Profilo misurato")
        ax.plot(prof["x_surface"], prof["z_surface"] + prof["baseline"],
                linewidth=1.05, label="Superficie usata per l'analisi")
        ax.axvline(prof["edge_x"], linestyle="--", linewidth=1.0, label="Bordo riconosciuto")
        ax.axhline(prof["baseline"], linestyle=":", linewidth=1.0, label="Quota portacampione")
        trend = prof["intercept"] + prof["slope"] * prof["x_surface"] + prof["baseline"]
        ax.plot(prof["x_surface"], trend, linestyle="--", linewidth=1.0, label="Trend lineare robusto")
        ax.set_title(
            f"{record['campione']} - {record['traccia']} | {record['file']} "
            f"(profilo {record['segmento_csv']}/{record['numero_profili_nel_csv']}) | "
            f"IDN = {record['IDN_um']:.2f} µm"
        )
        ax.set_xlabel("Distanza dall'inizio della scansione (µm)")
        ax.set_ylabel("Quota profilometrica (µm)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{Path(record['file']).stem}_{record['cartella']}")
        fig.savefig(profile_dir / f"{safe}_profilo{record['segmento_csv']}.png", dpi=160)
        plt.close(fig)
    return profile_dir


def save_ranking_plot(samples, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = samples[samples["IDN_campione_um"].notna()].sort_values("IDN_campione_um", ascending=True)
    if valid.empty:
        return None
    fig_h = max(4.0, 0.42 * len(valid) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_h))
    y = np.arange(len(valid))
    ax.barh(y, valid["IDN_campione_um"].to_numpy())
    ax.set_yticks(y)
    labels = [f"{r.campione} ({r.classificazione_direzioni})" for r in valid.itertuples()]
    ax.set_yticklabels(labels)
    ax.set_xlabel("IDN del campione (µm) - valore piu' basso = maggiore uniformita'")
    ax.set_title(f"Classifica dei campioni analizzati (n={len(valid)}) - mediana profili, peggiore direzione")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = output_dir / "classifica_campioni.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def export_results(traces, samples, errors, inventory, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    traces.to_csv(output_dir / "risultati_tracce.csv", index=False, encoding="utf-8-sig")
    samples.to_csv(output_dir / "classifica_campioni.csv", index=False, encoding="utf-8-sig")
    inventory.to_csv(output_dir / "inventario_file.csv", index=False, encoding="utf-8-sig")
    if not errors.empty:
        errors.to_csv(output_dir / "file_non_analizzati.csv", index=False, encoding="utf-8-sig")
    return output_dir


# =============================================================================
# 8. ESECUZIONE SCRIPT (nel notebook si eseguono le celle corrispondenti)
# =============================================================================

if __name__ == "__main__":
    traces_df, samples_df, profiles_data, errors_df, inventory_df, mean_length_um = run_analysis(ROOT_DIR)
    export_results(traces_df, samples_df, errors_df, inventory_df, OUTPUT_DIR)
    save_profile_control_plots(traces_df, profiles_data, OUTPUT_DIR)
    save_ranking_plot(samples_df, OUTPUT_DIR)

    print(f"\nLunghezza media di riferimento (una media per campione): {mean_length_um:.1f} µm")
    print(f"Campioni con almeno una traccia analizzata: {int(samples_df['IDN_campione_um'].notna().sum())} / {len(samples_df)}")
    print("\nCLASSIFICA DEI CAMPIONI (mediana dei profili per direzione; peggiore direzione):")
    cols = [
        "posizione_classifica", "campione", "classificazione_direzioni",
        "profili_principali_analizzati", "profili_perpendicolari_analizzati",
        "IDN_principale_um", "IDN_perpendicolare_um", "IDN_campione_um",
        "IDN_massimo_singolo_profilo_um", "direzione_determinante_IDN",
        "avvertenza_classifica"
    ]
    print(samples_df[cols].to_string(index=False))
    if not errors_df.empty:
        print("\nFILE NON ANALIZZATI:")
        print(errors_df.to_string(index=False))
    print(f"\nRisultati salvati in: {OUTPUT_DIR.resolve()}")
