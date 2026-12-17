import streamlit as st
import sqlite3
import json
import csv
import hashlib
import secrets
import hmac
import random
import time
import os
import gzip
import tempfile
import threading
from contextlib import contextmanager
from io import BytesIO, StringIO
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import boto3
from botocore.config import Config

try:
    import cv2
    OPENCV_AVAILABLE = True
except Exception:
    cv2 = None
    OPENCV_AVAILABLE = False
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ============================================================
# MICRO-SCOPE360 | Integrated microbiology, research and AI platform
# ============================================================
st.set_page_config(
    page_title="MICRO-SCOPE360",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- SITE-WIDE INTERFACE TRANSLATION --------------------
# Google Translate is applied at the Streamlit display layer across every
# dashboard/module. Internal keys, database records, calculations and option
# values remain in their original language so existing logic is not changed.
_LANGUAGE_NAMES = {"English": "en", "Русский": "ru", "Қазақша": "kk"}

@st.cache_data(show_spinner=False, ttl=86400)
def _translate_interface_text(text, target_language):
    if not isinstance(text, str) or not text or target_language == "en":
        return text
    try:
        params = urlencode({"client": "gtx", "sl": "auto", "tl": target_language, "dt": "t", "q": text[:4500]})
        request = Request("https://translate.googleapis.com/translate_a/single?" + params,
                          headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=6) as response:
            payload = json.loads(response.read().decode("utf-8"))
        translated = "".join(part[0] for part in payload[0] if part and part[0])
        return translated or text
    except Exception:
        return text

def _translate_visible_argument(value):
    language = st.session_state.get("microscope360_language", "English")
    target = _LANGUAGE_NAMES.get(language, "en")
    if isinstance(value, str):
        return _translate_interface_text(value, target)
    if isinstance(value, list):
        return [_translate_visible_argument(x) if isinstance(x, str) else x for x in value]
    if isinstance(value, tuple):
        return tuple(_translate_visible_argument(x) if isinstance(x, str) else x for x in value)
    return value

# Wrap visible Streamlit text APIs centrally. This covers every page/module,
# including widgets, navigation labels, expanders, tabs and form controls.
try:
    from streamlit.delta_generator import DeltaGenerator
    _TRANSLATED_TEXT_METHODS = (
        "title", "header", "subheader", "caption", "text", "write", "markdown",
        "info", "warning", "error", "success", "exception", "metric",
        "button", "link_button", "download_button", "selectbox", "multiselect",
        "radio", "checkbox", "toggle", "text_input", "text_area", "number_input",
        "date_input", "time_input", "file_uploader", "camera_input", "color_picker",
        "slider", "select_slider", "form_submit_button", "tabs", "expander",
        "popover", "segmented_control", "page_link", "chat_input", "badge", "dataframe", "table",
    )
    for _method_name in _TRANSLATED_TEXT_METHODS:
        if not hasattr(DeltaGenerator, _method_name):
            continue
        _original_method = getattr(DeltaGenerator, _method_name)
        def _make_translation_wrapper(original, method_name):
            def _wrapped(self, *args, **kwargs):
                # Translate the visible label/content only. Choices, keys,
                # values, callbacks and returned values remain unchanged.
                if args and isinstance(args[0], str):
                    args = (_translate_visible_argument(args[0]),) + args[1:]
                elif args and method_name == "tabs" and isinstance(args[0], (list, tuple)):
                    args = (_translate_visible_argument(args[0]),) + args[1:]
                for _label_key in ("label", "help", "placeholder", "caption", "title"):
                    if isinstance(kwargs.get(_label_key), str):
                        kwargs[_label_key] = _translate_visible_argument(kwargs[_label_key])
                # Translate table headers on a display-only copy; preserve the
                # source dataframe and all underlying research values.
                if method_name in ("dataframe", "table") and args and isinstance(args[0], pd.DataFrame):
                    _shown_df = args[0].copy()
                    _shown_df.columns = [_translate_visible_argument(str(c)) for c in _shown_df.columns]
                    args = (_shown_df,) + args[1:]
                # Markdown may contain HTML/CSS/JS; leave those blocks intact
                # to avoid corrupting the layout or interactive components.
                if method_name == "markdown" and args and isinstance(args[0], str):
                    raw = args[0]
                    if any(tag in raw.lower() for tag in ("<style", "<script", "<div", "<iframe", "<svg")):
                        args = (raw,) + args[1:]
                return original(self, *args, **kwargs)
            return _wrapped
        setattr(DeltaGenerator, _method_name, _make_translation_wrapper(_original_method, _method_name))
except Exception:
    pass

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "biofilm360_data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "biofilm360.sqlite3"

st.markdown(""" <style> .stApp { background: #f7faf9; } h1, h2, h3 { color: #17333A; } .block-container { padding-top: 1.4rem; padding-bottom: 3rem; } div[data-testid="stMetric"] { background: white; border: 1px solid #dce7e5; padding: 12px; border-radius: 12px; } .small-note { color: #52666a; font-size: 0.9rem; } </style> """, unsafe_allow_html=True)

ORGANISMS = [
    "Staphylococcus aureus", "Escherichia coli", "Candida albicans",
    "Other / not specified"
]
GROUPS = ["Untreated control", "Probiotic", "Antibiotic", "Other"]
IMAGE_TYPES = ["Crystal Violet", "Bacterial microscopy", "Fungal microscopy", "Other"]

# -------------------- HUGGING FACE PERSISTENT RESEARCH DATABASE --------------------
# The same private Hugging Face S3-compatible bucket already configured under
# [hf_s3] is used for a compressed SQLite backup. No second database service
# or additional secret is required. The database is restored before schema
# initialization and synced after each write transaction.
_DB_REMOTE_KEY_DEFAULT = "microscope360_appdata/microscope360_research.sqlite3.gz"
_DB_SYNC_LOCK = threading.RLock()
_DB_HYDRATED = False
_DB_REMOTE_SAFE = False
_DB_REMOTE_STATE = {
    "mode": "checking", "ok": False, "message": "Checking Hugging Face storage…",
    "key": _DB_REMOTE_KEY_DEFAULT, "last_sync": None, "bytes": 0,
}

def _hf_s3_settings():
    try:
        cfg = st.secrets["hf_s3"]
        required = ("endpoint_url", "aws_access_key_id", "aws_secret_access_key", "bucket_name")
        if not all(cfg.get(k) for k in required):
            return None
        return cfg
    except Exception:
        return None

def _hf_storage_client():
    cfg = _hf_s3_settings()
    if not cfg:
        raise RuntimeError("Hugging Face [hf_s3] storage credentials are not configured.")
    return boto3.client(
        "s3", endpoint_url=cfg["endpoint_url"],
        aws_access_key_id=cfg["aws_access_key_id"],
        aws_secret_access_key=cfg["aws_secret_access_key"],
        config=Config(region_name=cfg.get("region_name", "us-east-1"),
                      s3={"addressing_style": "path"},
                      request_checksum_calculation="when_required",
                      response_checksum_validation="when_required"),
    )

def _remote_db_keys(cfg):
    key = str(cfg.get("database_key") or _DB_REMOTE_KEY_DEFAULT).strip().lstrip("/")
    if key.endswith(".sqlite3.gz"):
        folder, _, filename = key.rpartition("/")
        previous_name = filename[:-len(".sqlite3.gz")] + "_previous.sqlite3.gz"
        previous = f"{folder}/{previous_name}" if folder else previous_name
    else:
        previous = key + ".previous"
    return key, previous

def _is_missing_s3_object(exc):
    code = ""
    try:
        code = str(exc.response.get("Error", {}).get("Code", ""))
    except Exception:
        code = str(exc)
    return code in {"404", "NoSuchKey", "NotFound", "NoSuchObject"}

def _restore_hf_database_locked():
    global _DB_HYDRATED, _DB_REMOTE_SAFE, _DB_REMOTE_STATE
    if _DB_HYDRATED:
        return
    cfg = _hf_s3_settings()
    if not cfg:
        _DB_HYDRATED = True
        _DB_REMOTE_SAFE = False
        _DB_REMOTE_STATE = {"mode": "local only", "ok": False,
            "message": "Hugging Face database backup is not active: [hf_s3] credentials are missing or incomplete.",
            "key": _DB_REMOTE_KEY_DEFAULT, "last_sync": None, "bytes": 0}
        return
    key, previous = _remote_db_keys(cfg)
    _DB_REMOTE_STATE.update({"mode": "connecting", "key": key, "message": "Connecting to Hugging Face storage…"})
    try:
        client = _hf_storage_client()
        bucket = cfg["bucket_name"]
        payload = None
        restored_from = None
        restore_errors = []
        for candidate in (key, previous):
            temp_path = None
            try:
                obj = client.get_object(Bucket=bucket, Key=candidate)
                compressed = obj["Body"].read()
                candidate_payload = gzip.decompress(compressed)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".sqlite3", dir=str(DATA_DIR)) as tmp:
                    tmp.write(candidate_payload)
                    temp_path = Path(tmp.name)
                check = sqlite3.connect(str(temp_path))
                integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
                check.close()
                if integrity != "ok":
                    raise RuntimeError(f"SQLite integrity check failed for {candidate}: {integrity}")
                os.replace(temp_path, DB_PATH)
                payload = candidate_payload
                restored_from = candidate
                break
            except Exception as exc:
                if _is_missing_s3_object(exc):
                    continue
                restore_errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
            finally:
                if temp_path is not None and temp_path.exists():
                    temp_path.unlink(missing_ok=True)
        if payload is not None:
            _DB_REMOTE_STATE = {"mode": "Hugging Face synced", "ok": True,
                "message": f"Research database restored from Hugging Face ({'primary' if restored_from == key else 'previous backup'} copy).",
                "key": key, "last_sync": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "bytes": len(payload)}
            _DB_REMOTE_SAFE = True
        elif restore_errors:
            raise RuntimeError("No valid remote database could be restored. " + " | ".join(restore_errors))
        else:
            _DB_REMOTE_STATE = {"mode": "Hugging Face ready · first backup pending", "ok": True,
                "message": "Hugging Face storage is reachable. The first database backup will be created after initialization.",
                "key": key, "last_sync": None, "bytes": 0}
            _DB_REMOTE_SAFE = True
    except Exception as exc:
        # Do not overwrite a remote database if it could not be read safely.
        _DB_REMOTE_SAFE = False
        _DB_REMOTE_STATE = {"mode": "Hugging Face connection error", "ok": False,
            "message": f"Could not safely restore the Hugging Face research database ({type(exc).__name__}: {exc}). Local writes will not overwrite the remote copy.",
            "key": key, "last_sync": None, "bytes": 0}
    finally:
        _DB_HYDRATED = True

def _sync_hf_database_locked():
    global _DB_REMOTE_STATE
    cfg = _hf_s3_settings()
    if not cfg:
        _DB_REMOTE_STATE.update({"mode": "local only", "ok": False,
            "message": "Hugging Face backup unavailable: configure the existing [hf_s3] credentials."})
        return False
    if not _DB_REMOTE_SAFE:
        _DB_REMOTE_STATE.update({"ok": False,
            "message": "Remote restore was not verified. Automatic upload is blocked to avoid overwriting a possibly newer Hugging Face database."})
        return False
    if not DB_PATH.exists():
        _DB_REMOTE_STATE.update({"ok": False, "message": "Local research database file is not available for backup."})
        return False
    key, previous = _remote_db_keys(cfg)
    try:
        # Ensure SQLite has committed and closed its write transaction before reading the file.
        raw = DB_PATH.read_bytes()
        compressed = gzip.compress(raw, compresslevel=6, mtime=0)
        client = _hf_storage_client()
        bucket = cfg["bucket_name"]
        # Keep one known-good previous backup before replacing the primary object.
        try:
            client.copy_object(Bucket=bucket, Key=previous,
                               CopySource={"Bucket": bucket, "Key": key})
        except Exception:
            # Some S3-compatible endpoints omit server-side CopyObject. Fall back to
            # a read/write copy so the previous database snapshot is still retained.
            try:
                old_obj = client.get_object(Bucket=bucket, Key=key)
                old_body = old_obj["Body"].read()
                client.put_object(Bucket=bucket, Key=previous, Body=old_body,
                                  ContentType="application/gzip",
                                  Metadata={"application": "microscope360", "database-format": "sqlite3-gzip-previous"})
            except Exception:
                # First upload (or an unavailable old primary): the new primary is still attempted.
                pass
        client.put_object(Bucket=bucket, Key=key, Body=compressed,
                          ContentType="application/gzip",
                          Metadata={"application": "microscope360", "database-format": "sqlite3-gzip"})
        stamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        _DB_REMOTE_STATE = {"mode": "Hugging Face synced", "ok": True,
            "message": "Research database backup successfully written to Hugging Face.",
            "key": key, "last_sync": stamp, "bytes": len(raw)}
        return True
    except Exception as exc:
        _DB_REMOTE_STATE.update({"mode": "Hugging Face sync error", "ok": False,
            "message": f"Local transaction committed, but Hugging Face backup failed ({type(exc).__name__}: {exc}). Retry the sync from Data Management.",
            "key": key})
        return False

@contextmanager
def db():
    """Serialized SQLite transaction with write-through backup to the existing HF bucket."""
    with _DB_SYNC_LOCK:
        _restore_hf_database_locked()
        con = sqlite3.connect(DB_PATH, timeout=45)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA busy_timeout = 45000")
        changes_before = con.total_changes
        schema_before = con.execute("PRAGMA schema_version").fetchone()[0]
        should_sync = False
        try:
            yield con
            con.commit()
            schema_after = con.execute("PRAGMA schema_version").fetchone()[0]
            should_sync = (con.total_changes > changes_before) or (schema_after != schema_before)
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
            if should_sync:
                _sync_hf_database_locked()

def hf_database_status():
    with _DB_SYNC_LOCK:
        return dict(_DB_REMOTE_STATE)

def force_hf_database_sync():
    """Retry cloud sync safely; never overwrite an existing remote database after an unverified restore."""
    global _DB_REMOTE_SAFE, _DB_REMOTE_STATE
    with _DB_SYNC_LOCK:
        _restore_hf_database_locked()
        if not _DB_REMOTE_SAFE:
            cfg = _hf_s3_settings()
            if not cfg:
                return False
            try:
                client = _hf_storage_client()
                key, previous = _remote_db_keys(cfg)
                # If either remote snapshot exists, restart is required so startup can
                # restore it first. Do not guess which copy is newer and overwrite it.
                for candidate in (key, previous):
                    try:
                        obj = client.get_object(Bucket=cfg["bucket_name"], Key=candidate)
                        body = obj["Body"].read()
                        if candidate == key or body:
                            _DB_REMOTE_STATE.update({
                                "mode": "Hugging Face restore required", "ok": False,
                                "message": "A remote database snapshot exists. To protect it, this app will not overwrite it after an unverified startup restore. Restart/redeploy the app so it restores the remote database before syncing.",
                                "key": key
                            })
                            return False
                    except Exception as exc:
                        if not _is_missing_s3_object(exc):
                            raise
                # Both primary and previous are confirmed absent: first upload is safe.
                _DB_REMOTE_SAFE = True
                _DB_REMOTE_STATE.update({"mode":"Hugging Face reachable · first backup pending", "ok":True,
                    "message":"Hugging Face bucket is reachable and contains no database snapshot. The current local database can safely create the first backup.",
                    "key":key})
            except Exception as exc:
                _DB_REMOTE_STATE.update({"mode":"Hugging Face connection error", "ok":False,
                    "message":f"Could not verify Hugging Face database objects ({type(exc).__name__}: {exc}). Local database was not uploaded.",
                    "key":_DB_REMOTE_KEY_DEFAULT})
                return False
        return _sync_hf_database_locked()

def init_db():
    with db() as con:
        con.executescript(""" CREATE TABLE IF NOT EXISTS samples ( id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL UNIQUE COLLATE NOCASE, experiment_id TEXT, sample_date TEXT, organism TEXT, strain TEXT, replicate TEXT, treatment_group TEXT, treatment_details TEXT, image_type TEXT, notes TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS treatments ( id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, category TEXT, concentration TEXT, duration TEXT, details TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS microscopy ( id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT, filename TEXT, organism TEXT, stain TEXT, morphology TEXT, arrangement TEXT, gram_result TEXT, notes TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS analyses ( id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT, filename TEXT, image_hash TEXT, analysis_date TEXT, organism TEXT, treatment_group TEXT, roi_label TEXT, image_width INTEGER, image_height INTEGER, roi_pixels INTEGER, stained_pixels INTEGER, background_pixels INTEGER, coverage REAL, hue_low INTEGER, hue_high INTEGER, min_saturation INTEGER, max_value INTEGER, mean_r REAL, mean_g REAL, mean_b REAL, mean_hue REAL, mean_saturation REAL, mean_value REAL, mean_gray REAL, um_per_pixel REAL, roi_area_um2 REAL, stained_area_um2 REAL, notes TEXT, original_blob BLOB, mask_blob BLOB, overlay_blob BLOB ); CREATE INDEX IF NOT EXISTS idx_analysis_sample ON analyses(sample_id); CREATE INDEX IF NOT EXISTS idx_analysis_group ON analyses(treatment_group); CREATE TABLE IF NOT EXISTS ai_images ( id INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT NOT NULL, label TEXT NOT NULL, filename TEXT, image_blob BLOB NOT NULL, sample_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE INDEX IF NOT EXISTS idx_ai_images_task ON ai_images(task); CREATE TABLE IF NOT EXISTS ai_models ( task TEXT PRIMARY KEY, model_file TEXT NOT NULL, metrics_json TEXT, class_names TEXT, model_blob BLOB, trained_at TEXT DEFAULT CURRENT_TIMESTAMP ); """)
        # Upgrade databases created by earlier app versions.
        model_cols = [r[1] for r in con.execute("PRAGMA table_info(ai_models)").fetchall()]
        if "model_blob" not in model_cols:
            con.execute("ALTER TABLE ai_models ADD COLUMN model_blob BLOB")
        con.executescript(""" CREATE TABLE IF NOT EXISTS image_library ( id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, image_type TEXT, sample_id TEXT, notes TEXT, width INTEGER, height INTEGER, image_blob BLOB NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS ai_segmentation_pairs ( id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, sample_id TEXT, image_blob BLOB NOT NULL, mask_blob BLOB NOT NULL, notes TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS simulation_runs ( id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, velocity REAL, diffusivity REAL, permeability REAL, steps INTEGER, notes TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); """)
        micro_cols = [r[1] for r in con.execute("PRAGMA table_info(microscopy)").fetchall()]
        if "image_blob" not in micro_cols:
            con.execute("ALTER TABLE microscopy ADD COLUMN image_blob BLOB")
        # Seed organism reference records once.
        count = con.execute("SELECT COUNT(*) FROM organism_reference").fetchone()[0] if _table_exists(con, "organism_reference") else 0
        if not _table_exists(con, "organism_reference"):
            con.execute("""CREATE TABLE organism_reference ( name TEXT PRIMARY KEY, broad_group TEXT, morphology TEXT, staining TEXT, notes TEXT )""")
            seed = [
                ("Staphylococcus aureus","Bacterium","Cocci; commonly clusters","Gram-positive","Morphology is supportive only; confirm identity with validated methods."),
                ("Escherichia coli","Bacterium","Bacilli","Gram-negative","Morphology and Gram reaction do not establish species identity."),
                ("Candida albicans","Fungus","Budding yeast; pseudohyphae; hyphae","Not classified by Gram reaction alone","Morphological forms vary with conditions; confirm using validated fungal identification.")
            ]
            con.executemany("INSERT INTO organism_reference VALUES (?,?,?,?,?)", seed)

def _table_exists(con, name):
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None

init_db()


# -------------------- ANTIBIOTIC–BIOFILM RESEARCH DATA --------------------
TREATMENT_LITERATURE_SEED = [
    {"record_id":"AB-001","organism":"Staphylococcus aureus","study_type":"Primary study","agents":"Penicillin G; ciprofloxacin","biofilm_context":"18-hour preformed biofilms; S. aureus ATCC 25923 (other species also examined)","readouts":"Crystal Violet biomass; resazurin viability; fluorescent matrix staining","finding":"Both agents reduced S. aureus biomass and viability. Penicillin G increased matrix signal, whereas ciprofloxacin did not change it. This illustrates why biomass, viability and matrix should be considered separately.","data_readiness":"Qualitative abstract-level result; numerical dose-response data not transcribed","reference":"Skogman et al. (2012), Journal of Antibiotics 65:453–459. DOI: 10.1038/ja.2012.49","url":"https://pubmed.ncbi.nlm.nih.gov/22739537/","pmid":"22739537","doi":"10.1038/ja.2012.49"},
    {"record_id":"AB-002","organism":"Staphylococcus aureus (MRSA)","study_type":"Primary study","agents":"Nafcillin; vancomycin; ciprofloxacin; rifampin","biofilm_context":"Sub-MIC exposure during biofilm formation; 107 clinical MRSA isolates; tested 1/256–1/2 × MIC","readouts":"Crystal Violet biomass","finding":"Biofilm formation was promoted in 75/107 isolates with nafcillin (70.1%), 49/107 with vancomycin (45.8%), 89/107 with ciprofloxacin (83.2%) and 89/107 with rifampin (83.2%). These are proportions of isolates with induction, not mean biomass increases. Strain and resistance background influenced responses.","data_readiness":"Quantitative isolate-frequency summaries available; not a mature-biofilm treatment dose-response curve","reference":"Park et al. (2024), Microbiology Spectrum 12(6):e0341223. DOI: 10.1128/spectrum.03412-23","url":"https://pubmed.ncbi.nlm.nih.gov/38651875/","pmid":"38651875","doi":"10.1128/spectrum.03412-23"},
    {"record_id":"AB-003","organism":"Escherichia coli (also tested in a multi-species study)","study_type":"Primary study","agents":"Penicillin G; ciprofloxacin","biofilm_context":"18-hour biofilms in a multi-species susceptibility study","readouts":"Crystal Violet biomass; resazurin viability; matrix staining","finding":"The study reports the same broad pattern in E. coli among other organisms: biomass and viability responses differed from matrix responses. The abstract does not provide an isolated quantitative E. coli dose-response series.","data_readiness":"Qualitative species-level evidence only; do not fit a standalone E. coli curve","reference":"Skogman et al. (2012), Journal of Antibiotics 65:453–459. DOI: 10.1038/ja.2012.49","url":"https://pubmed.ncbi.nlm.nih.gov/22739537/","pmid":"22739537","doi":"10.1038/ja.2012.49"},
    {"record_id":"AB-004","organism":"Escherichia coli","study_type":"Primary study","agents":"Ciprofloxacin","biofilm_context":"Sub-MIC exposure during biofilm formation; clinical isolates and ATCC 25922; 1/4 MIC for 24 hours","readouts":"Crystal Violet biomass; SEM; biofilm/virulence gene expression","finding":"Ciprofloxacin at 1/4 MIC for 24 hours significantly inhibited biofilm formation in the studied E. coli clinical isolates and ATCC 25922 (p < 0.01). The abstract does not state a numerical percentage reduction, so no effect size is imputed.","data_readiness":"Exposure ratio and significance reported; numerical biomass effect size not transcribed","reference":"Dong et al. (2019), Brazilian Journal of Infectious Diseases 23(1):15–21. DOI: 10.1016/j.bjid.2019.01.004","url":"https://pubmed.ncbi.nlm.nih.gov/30796889/","pmid":"30796889","doi":"10.1016/j.bjid.2019.01.004"},
    {"record_id":"AB-005","organism":"Candida albicans","study_type":"Primary study","agents":"Amphotericin B; caspofungin; posaconazole","biofilm_context":"24-, 48- and 72-hour biofilms; treatment for 48 hours; 1–128 × planktonic MIC","readouts":"XTT metabolic activity; recovery culture","finding":"Amphotericin B and caspofungin showed ≥50% OD reduction in 24- and 72-hour biofilms, with lower activity against 48-hour biofilms. Posaconazole showed ≤50% reduction across phases. None of the antifungals was fungicidal across all phases in this model.","data_readiness":"Published threshold and exposure range; XTT is metabolic activity, not Crystal Violet biomass","reference":"Tobudic et al. (2010), Mycoses 53:208–214. DOI: 10.1111/j.1439-0507.2009.01690.x","url":"https://pubmed.ncbi.nlm.nih.gov/19298353/","pmid":"19298353","doi":"10.1111/j.1439-0507.2009.01690.x"},
    {"record_id":"AB-006","organism":"Candida albicans","study_type":"Primary study","agents":"Fluconazole; amphotericin B; caspofungin","biofilm_context":"Preformed biofilms under continuous-flow conditions; dispersion assessed","readouts":"Biofilm response; viability of dispersed cells; dispersion","finding":"Fluconazole had minor effects on dispersion and biofilms showed high resistance in this flow model. Amphotericin B reduced biofilm-cell viability at high concentrations; caspofungin showed potent activity and reduced dispersion. These flow findings are not directly interchangeable with static microplate assays.","data_readiness":"Qualitative flow-model evidence; conditions must remain explicit","reference":"Uppuluri et al. (2011), Antimicrobial Agents and Chemotherapy 55:3591–3593. DOI: 10.1128/AAC.01701-10","url":"https://pmc.ncbi.nlm.nih.gov/articles/PMC3122381/","pmid":"21518839","doi":"10.1128/AAC.01701-10"},
    {"record_id":"AB-007","organism":"Candida albicans (also C. glabrata)","study_type":"Primary study","agents":"Fluconazole","biofilm_context":"Fluconazole-susceptible and -resistant strains; 5 × MIC exposure for 48 hours","readouts":"CFU; biomass; extracellular matrix polysaccharides, eDNA and proteins; SEM","finding":"The study reports effects on biomass and extracellular-matrix components, with CFU and matrix-component responses not moving uniformly across strains/components. This is a multi-endpoint source, not a single Crystal Violet effect estimate.","data_readiness":"Multi-endpoint finding; quantitative values require extraction from full text before fitting","reference":"Panariello et al. (2018), Journal of Oral Microbiology 10:1476644. DOI: 10.1080/20002297.2018.1476644","url":"https://pubmed.ncbi.nlm.nih.gov/29887974/","pmid":"29887974","doi":"10.1080/20002297.2018.1476644"},
    {"record_id":"AB-008","organism":"All three focus organisms","study_type":"Review","agents":"Multiple antimicrobial classes","biofilm_context":"Biofilm antimicrobial susceptibility testing and interpretation","readouts":"Review of biomass, viability and susceptibility endpoints","finding":"Biofilm susceptibility testing uses diverse methods and endpoints; interpretation depends on model and assay. Biomass, viability and matrix should not be treated as interchangeable outcomes.","data_readiness":"Methods/interpretation reference; not a source of pooled treatment effect sizes","reference":"Coenye (2023), Clinical Microbiology Reviews 36(4):e00024-23. DOI: 10.1128/cmr.00024-23","url":"https://pubmed.ncbi.nlm.nih.gov/37812003/","pmid":"37812003","doi":"10.1128/cmr.00024-23"},
    {"record_id":"AB-009","organism":"Escherichia coli (UPEC DL82)","study_type":"Primary study","agents":"Ciprofloxacin","biofilm_context":"Uropathogenic E. coli strain DL82; ciprofloxacin present during 24-hour biofilm formation in static microplate conditions; 0, 0.002, 0.004 and 0.008 mg/L","readouts":"Crystal Violet-stained biomass read at OD580; planktonic growth OD600; microscopy; MBEC testing","finding":"Pre-sub-MIC and sub-MIC ciprofloxacin increased the plotted biofilm biomass signal (OD580) over untreated control, while the MIC condition reduced it. The four OD580 values in the numeric register are approximate digitizations from Figure 1, not raw table data; figure error bars were not digitized. The paper separately reports MBEC 0.062 mg/L for DL82.","data_readiness":"Four approximate Figure 1 OD580 points available for exploratory within-study interpolation only; not an established-biofilm treatment curve","reference":"Maslennikova et al. (2025), International Journal of Molecular Sciences 26:9484. DOI: 10.3390/ijms26199484","url":"https://doi.org/10.3390/ijms26199484","pmid":None,"doi":"10.3390/ijms26199484"},
    {"record_id":"AB-010","organism":"Staphylococcus aureus (MSSA and MRSA clinical isolates)","study_type":"Primary study","agents":"Ciprofloxacin","biofilm_context":"Five clinical isolates (two MSSA, three MRSA); ciprofloxacin 0.03125–2 µg/mL present during 24-hour biofilm formation; TSB with glucose","readouts":"Crystal Violet biomass (OD600); confocal microscopy; initial attachment and microscopy","finding":"Ciprofloxacin stimulated biofilm formation across tested S. aureus backgrounds. The abstract reports a 12.46–15.19-fold increase in biomass. This is a formation/prevention-context study, not evidence that ciprofloxacin treats preformed biofilms. Full concentration-specific values remain in the source figures and have not been transcribed here.","data_readiness":"Qualitative finding plus abstract-reported fold range; concentration-specific numerical extraction pending","reference":"Luo et al. (2023), Frontiers in Microbiology 14:1328947. DOI: 10.3389/fmicb.2023.1328947","url":"https://doi.org/10.3389/fmicb.2023.1328947","pmid":None,"doi":"10.3389/fmicb.2023.1328947"},
    {"record_id":"AB-011","organism":"Candida albicans (strains 3153A and SC5314)","study_type":"Primary study","agents":"Fluconazole; amphotericin B; caspofungin","biofilm_context":"Preformed C. albicans biofilms; time-kill challenge through 48 hours; strains 3153A and SC5314","readouts":"XTT absorbance reduction as a biofilm metabolic activity/viability proxy; viable-count validation","finding":"Fluconazole showed limited activity (maximum 30% decrease after 48 hours). Amphotericin B showed rapid concentration-dependent activity: 36% and 64% XTT reduction at 0.125 and 64 µg/mL after 2 hours in strain 3153A. Caspofungin showed 60% and 95% killing at 0.125 µg/mL after 12 hours in 3153A and SC5314, respectively; >99% killing was reported at later times/concentrations. These are XTT/viability endpoints, not Crystal Violet biomass.","data_readiness":"Several reported numeric time-kill points available; concentration/time/strain/endpoint are preserved separately","reference":"Ramage et al. (2002), Antimicrobial Agents and Chemotherapy 46(11):3634–3636. DOI: 10.1128/AAC.46.11.3634-3636.2002","url":"https://pmc.ncbi.nlm.nih.gov/articles/PMC128738/","pmid":"12384379","doi":"10.1128/AAC.46.11.3634-3636.2002"},
    {"record_id":"AB-012","organism":"Candida albicans (SC5314)","study_type":"Primary study","agents":"Fluconazole; amphotericin B; caspofungin","biofilm_context":"Preformed 16-hour C. albicans SC5314 flow biofilms; continuous antifungal perfusion for 24 hours","readouts":"Metabolic activity of attached biofilm cells; biofilm dispersion; viability of dispersed cells by plate counts","finding":"Under continuous flow, fluconazole showed little effect on attached biofilm activity; amphotericin B reduced attached-biofilm viability mainly at higher concentrations; caspofungin showed activity at lower concentrations. Caspofungin also reduced dispersion, and the proportion of nonviable dispersed cells increased with concentration. The numerical points stored here refer only to nonviable dispersed cells, not killing of the attached biofilm.","data_readiness":"Four exact 24-hour caspofungin values for nonviable dispersed cells are available from Table 1; this is a flow-model viability endpoint, not CV biomass or attached-biofilm viability","reference":"Uppuluri et al. (2011), Antimicrobial Agents and Chemotherapy 55(7):3591–3593. DOI: 10.1128/AAC.01701-10","url":"https://pmc.ncbi.nlm.nih.gov/articles/PMC3122381/","pmid":"21518839","doi":"10.1128/AAC.01701-10"},
]

def init_treatment_research_tables():
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS treatment_literature (
            record_id TEXT PRIMARY KEY, organism TEXT, study_type TEXT, agents TEXT,
            biofilm_context TEXT, readouts TEXT, finding TEXT, data_readiness TEXT,
            reference TEXT, url TEXT, pmid TEXT, doi TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS treatment_literature_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT, record_id TEXT NOT NULL, organism TEXT,
            agent TEXT, endpoint TEXT, exposure TEXT, numeric_value REAL, comparator TEXT,
            value_unit TEXT, denominator_n INTEGER, p_value TEXT, interpretation TEXT,
            concentration_value REAL, concentration_unit TEXT, exposure_hours REAL,
            biofilm_age_hours REAL, source_locator TEXT, strain_model TEXT, assay_method TEXT,
            standard_deviation REAL,
            FOREIGN KEY(record_id) REFERENCES treatment_literature(record_id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS antibiotic_experiments (
            experiment_code TEXT PRIMARY KEY, organism TEXT NOT NULL, strain TEXT,
            study_design TEXT NOT NULL, biofilm_stage TEXT, biofilm_age_hours REAL,
            medium TEXT, started_on TEXT, protocol_reference TEXT, notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS antibiotic_effect_measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_code TEXT NOT NULL, arm TEXT NOT NULL, agent TEXT,
            concentration_value REAL, concentration_unit TEXT, exposure_hours REAL,
            replicate TEXT NOT NULL, sample_id TEXT, cv_analysis_id INTEGER,
            cv_coverage REAL, cv_source TEXT, viability_method TEXT,
            viability_value REAL, viability_unit TEXT, viability_notes TEXT,
            notes TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(experiment_code) REFERENCES antibiotic_experiments(experiment_code) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_treatment_lit_org ON treatment_literature(organism);
        CREATE INDEX IF NOT EXISTS idx_ab_effect_exp ON antibiotic_effect_measurements(experiment_code);
        CREATE INDEX IF NOT EXISTS idx_ab_effect_cv ON antibiotic_effect_measurements(cv_analysis_id);
        """)
        for rec in TREATMENT_LITERATURE_SEED:
            con.execute("""INSERT OR IGNORE INTO treatment_literature
                (record_id,organism,study_type,agents,biofilm_context,readouts,finding,data_readiness,reference,url,pmid,doi)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""", tuple(rec[k] for k in (
                    "record_id","organism","study_type","agents","biofilm_context","readouts","finding","data_readiness","reference","url","pmid","doi")))
        # Repair the known early-build PMID typo without overwriting user-curated changes.
        con.execute("""UPDATE treatment_literature SET pmid='29887974', doi='10.1080/20002297.2018.1476644',
                      url='https://pubmed.ncbi.nlm.nih.gov/29887974/'
                      WHERE record_id='AB-007' AND pmid='29764882'""")
        # Add columns when upgrading an older installation that already had evidence points.
        point_cols = {r[1] for r in con.execute("PRAGMA table_info(treatment_literature_points)").fetchall()}
        for col, sqltype in [("concentration_value","REAL"),("concentration_unit","TEXT"),("exposure_hours","REAL"),("biofilm_age_hours","REAL"),("source_locator","TEXT"),("strain_model","TEXT"),("assay_method","TEXT"),("standard_deviation","REAL")]:
            if col not in point_cols:
                con.execute(f"ALTER TABLE treatment_literature_points ADD COLUMN {col} {sqltype}")
        # Add numeric literature summaries once. They are not dose-response measurements.
        if con.execute("SELECT COUNT(*) FROM treatment_literature_points WHERE record_id='AB-002'").fetchone()[0] == 0:
            for agent, value, numerator in [
                ("Nafcillin",70.1,75),("Vancomycin",45.8,49),
                ("Ciprofloxacin",83.2,89),("Rifampin",83.2,89)]:
                con.execute("""INSERT INTO treatment_literature_points
                    (record_id,organism,agent,endpoint,exposure,numeric_value,comparator,value_unit,denominator_n,p_value,interpretation)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    ("AB-002","Staphylococcus aureus (MRSA)",agent,
                     "Clinical isolates in which sub-MIC exposure increased biofilm formation",
                     "Sub-MIC range 1/256–1/2 × MIC",value,"=","% of isolates",107,None,
                     f"{numerator}/107 isolates; this is induction frequency, not mean biomass increase."))
        if con.execute("SELECT COUNT(*) FROM treatment_literature_points WHERE record_id='AB-004'").fetchone()[0] == 0:
            con.execute("""INSERT INTO treatment_literature_points
                (record_id,organism,agent,endpoint,exposure,numeric_value,comparator,value_unit,denominator_n,p_value,interpretation,concentration_value,concentration_unit,exposure_hours)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                ("AB-004","Escherichia coli","Ciprofloxacin",
                 "Biofilm formation inhibition reported", "0.25 × MIC for 24 hours",
                 None,"reported significant","effect size not reported",None,"p < 0.01",
                 "Crystal Violet assay; abstract reports significance but not a numerical percent reduction.",
                 0.25,"× MIC",24.0))
        if con.execute("SELECT COUNT(*) FROM treatment_literature_points WHERE record_id='AB-009'").fetchone()[0] == 0:
            # Approximate OD580 values digitized from Figure 1 of Maslennikova et al. (2025).
            # These are not raw table values; error bars were not transcribed.
            for conc, od in [(0.0,0.76),(0.002,0.97),(0.004,0.86),(0.008,0.25)]:
                con.execute("""INSERT INTO treatment_literature_points
                    (record_id,organism,agent,endpoint,exposure,numeric_value,comparator,value_unit,
                     denominator_n,p_value,interpretation,concentration_value,concentration_unit,
                     exposure_hours,biofilm_age_hours,source_locator,strain_model,assay_method)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    ("AB-009","Escherichia coli (UPEC DL82)","Ciprofloxacin",
                     "Crystal Violet biofilm biomass signal (OD580)","Present during biofilm formation; 24-hour incubation",
                     od,"approximately","OD580",None,None,
                     "Approximate digitization from Figure 1 OD580 bars; not raw data. Original error bars were not digitized.",
                     conc,"mg/L",24.0,None,"Figure 1; OD580 biomass bars; approximate digitization",
                     "UPEC DL82","Crystal Violet staining; OD580 (digitized approximate values)"))
        if con.execute("SELECT COUNT(*) FROM treatment_literature_points WHERE record_id='AB-011'").fetchone()[0] == 0:
            candida_points = [
                ("Amphotericin B","XTT absorbance reduction after 2-hour challenge",0.125,36.0,"=","% reduction in XTT absorbance",2.0,"C. albicans 3153A","XTT colorimetric assay","Figure 2C; 2-hour text-reported point"),
                ("Amphotericin B","XTT absorbance reduction after 2-hour challenge",64.0,64.0,"=","% reduction in XTT absorbance",2.0,"C. albicans 3153A","XTT colorimetric assay","Figure 2C; 2-hour text-reported point"),
                ("Caspofungin","XTT-based killing after 12-hour challenge",0.125,60.0,"=","% killing / XTT reduction",12.0,"C. albicans 3153A","XTT colorimetric assay","Figure 2E; 12-hour text-reported point"),
                ("Caspofungin","XTT-based killing after 12-hour challenge",0.125,95.0,"=","% killing / XTT reduction",12.0,"C. albicans SC5314","XTT colorimetric assay","Figure 2F; 12-hour text-reported point"),
                ("Caspofungin","XTT-based killing after 24-hour challenge",0.125,99.0,">","% killing / XTT reduction",24.0,"Both strains 3153A and SC5314","XTT colorimetric assay","Figure 2E-F; >99% at 24 h; threshold not an exact value"),
                ("Caspofungin","XTT-based killing after 48-hour challenge",1.0,99.0,">","% killing / XTT reduction",48.0,"Both strains 3153A and SC5314","XTT colorimetric assay","Figure 2E-F; >99% at 48 h; threshold not an exact value"),
            ]
            for agent, endpoint, conc, value, comparator, vunit, hours, strain, assay, locator in candida_points:
                con.execute("""INSERT INTO treatment_literature_points
                    (record_id,organism,agent,endpoint,exposure,numeric_value,comparator,value_unit,
                     denominator_n,p_value,interpretation,concentration_value,concentration_unit,
                     exposure_hours,biofilm_age_hours,source_locator,strain_model,assay_method)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    ("AB-011","Candida albicans",agent,endpoint,f"{conc:g} µg/mL; {hours:g} h",
                     value,comparator,vunit,8,None,
                     "Mean of eight replicate biofilms per condition reported in the paper. Comparator '>' is a threshold, not an exact measurement.",
                     conc,"µg/mL",hours,None,locator,strain,assay))
        if con.execute("SELECT COUNT(*) FROM treatment_literature_points WHERE record_id='AB-012'").fetchone()[0] == 0:
            # Table 1, 24-hour values: nonviable cells in the dispersed fraction after flow exposure.
            # Duplicate measurements in a single experiment; similar experiment was repeated.
            for conc, mean, sd in [(0.25,98.2,0.1),(0.125,81.4,1.9),(0.06,46.7,2.3),(0.03,17.4,2.2)]:
                con.execute("""INSERT INTO treatment_literature_points
                    (record_id,organism,agent,endpoint,exposure,numeric_value,comparator,value_unit,
                     denominator_n,p_value,interpretation,concentration_value,concentration_unit,
                     exposure_hours,biofilm_age_hours,source_locator,strain_model,assay_method,standard_deviation)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    ("AB-012","Candida albicans","Caspofungin",
                     "Nonviable cells among dispersed biofilm cells after 24-hour flow exposure",
                     "Continuous flow; 24-hour challenge",mean,"=","% nonviable dispersed cells (mean)",2,None,
                     f"Table 1 mean ± SD = {mean:.1f} ± {sd:.1f}%; duplicate measurements in one experiment, with similar experiment repeated. This is the dispersed fraction, not attached-biofilm viability.",
                     conc,"µg/mL",24.0,16.0,"Table 1; 24-hour column", "C. albicans SC5314",
                     "Continuous-flow biofilm model; plate counts of dispersed cells",sd))

init_treatment_research_tables()

# Additive schema for MICRO-SCOPE360 learning, authentication and assessment.
def init_platform_tables():
    with db() as con:
        con.executescript(""" CREATE TABLE IF NOT EXISTS platform_users ( username TEXT PRIMARY KEY COLLATE NOCASE, password_hash TEXT NOT NULL, salt TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('teacher','student')), display_name TEXT, active INTEGER NOT NULL DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS exam_questions ( id INTEGER PRIMARY KEY AUTOINCREMENT, qtype TEXT NOT NULL, category TEXT NOT NULL, prompt TEXT NOT NULL, options_json TEXT, correct_answer TEXT, explanation TEXT, points REAL NOT NULL DEFAULT 1, active INTEGER NOT NULL DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS exam_practicals ( id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, prompt TEXT NOT NULL, rubric_json TEXT, points REAL NOT NULL DEFAULT 10, active INTEGER NOT NULL DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS exam_attempts ( id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL, exam_title TEXT NOT NULL, question_ids_json TEXT NOT NULL, practical_id INTEGER, answers_json TEXT, practical_answer TEXT, objective_score REAL DEFAULT 0, objective_max REAL DEFAULT 0, practical_score REAL, status TEXT DEFAULT 'submitted', started_at TEXT DEFAULT CURRENT_TIMESTAMP, submitted_at TEXT ); """)
init_platform_tables()

# Syllabus-based midterm question bank and ticket settings (additive; preserves prior records).
def init_syllabus_assessment_tables():
    with db() as con:
        con.executescript(""" CREATE TABLE IF NOT EXISTS syllabus_topics ( topic_code TEXT PRIMARY KEY, module_no INTEGER NOT NULL, serial_no INTEGER NOT NULL, title TEXT NOT NULL, description TEXT NOT NULL ); CREATE TABLE IF NOT EXISTS midterm_settings ( module_no INTEGER PRIMARY KEY, is_open INTEGER NOT NULL DEFAULT 0, ticket_count INTEGER NOT NULL DEFAULT 30, updated_at TEXT DEFAULT CURRENT_TIMESTAMP ); CREATE TABLE IF NOT EXISTS midterm_ticket_attempts ( id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL, module_no INTEGER NOT NULL, ticket_no INTEGER NOT NULL, question_ids_json TEXT NOT NULL, answers_json TEXT, status TEXT NOT NULL DEFAULT 'submitted', created_at TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(username,module_no) ); CREATE TABLE IF NOT EXISTS midterm_ticket_sets ( username TEXT NOT NULL, module_no INTEGER NOT NULL, tickets_json TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(username,module_no) ); """)
init_syllabus_assessment_tables()


def _password_hash(password, salt_hex):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 240000).hex()

def _verify_user(username, password):
    found = rows("SELECT * FROM platform_users WHERE username=? AND active=1", (username.strip(),))
    if not found:
        return None
    record = found[0]
    candidate = _password_hash(password, record["salt"])
    return record if hmac.compare_digest(candidate, record["password_hash"]) else None

def _create_user(username, password, role, display_name=""):
    salt = secrets.token_hex(16)
    digest = _password_hash(password, salt)
    with db() as con:
        con.execute(
            "INSERT INTO platform_users(username,password_hash,salt,role,display_name) VALUES(?,?,?,?,?)",
            (username.strip(), digest, salt, role, display_name.strip())
        )

def _admin_credentials():
    try:
        return st.secrets.get("TEACHER_USERNAME", ""), st.secrets.get("TEACHER_PASSWORD", "")
    except Exception:
        return "", ""

def _teacher_login(username, password):
    admin_user, admin_password = _admin_credentials()
    if admin_user and admin_password and username.strip() == admin_user and hmac.compare_digest(password, admin_password):
        return {"username": admin_user, "role": "teacher", "display_name": "Teacher / Administrator"}
    return _verify_user(username, password)

def _question_bank():
    return rows("SELECT * FROM exam_questions WHERE active=1 ORDER BY id")

SYLLABUS_WEEKS = [
 (1,1,"Modern Medical Microbiology: Research Methods, Biosafety and AI","Organization of Bacteriological and Digital Laboratories. Laboratory rules and regulations. Microbiological research methods and the use of AI in diagnostics. Classification and morphology of bacteria. Techniques for preparing bacterial smear specimens. Principles of simple and differential staining methods. Gram staining. Microscopic examination of bacterial specimens.",["bacteriological laboratory organization","digital laboratory organization","laboratory rules and regulations","microbiological research methods","AI in microbiological diagnostics","bacterial classification","bacterial morphology","bacterial smear preparation","simple staining","differential staining and Gram staining"]),
 (1,2,"Bacterial Cell Structure and Modern Imaging Methods: Opportunities of AI","Structure of Microorganisms and Modern Visualization Methods. Structure of the bacterial cell. Essential and additional components of the bacterial cell. Methods for their detection. Methods for studying bacteria in the living state.",["bacterial cell plan","cell wall","cytoplasmic membrane","cytoplasm and ribosomes","nucleoid","capsule and slime layer","flagella","fimbriae and pili","endospores","visualization of living bacteria"]),
 (1,3,"Bacterial Physiology: Nutrition and Respiration. Isolation of pure cultures of aerobic and anaerobic microorganisms, Days 1–2","Nutrition and Respiration of Microorganisms. Culture media: definition and classification. Isolation of pure cultures of aerobic and anaerobic microorganisms (Days 1–2 of the study).",["nutritional requirements of bacteria","autotrophic and heterotrophic nutrition","nutritional factors and growth factors","bacterial respiration","aerobes and anaerobes","facultative and microaerophilic organisms","culture media definition","classification by consistency","classification by purpose","principles of pure culture isolation"]),
 (1,4,"Bacterial Physiology: Growth and Reproduction. Isolation of Pure Cultures, Days 3–4. Cultivation and AI-Based Prediction of Microbial Growth","Growth and Reproduction of Microorganisms. Bacterial Enzymes. Bacterial Identification. Methods for Cultivation of Anaerobic Bacteria. AI-Based Prediction of Bacterial Growth.",["bacterial growth and reproduction","binary fission","growth curve phases","factors affecting bacterial growth","exot enzymes and endoenzymes","constitutive and inducible enzymes","principles of bacterial identification","phenotypic identification","anaerobic cultivation principles","AI-based growth prediction and its limitations"]),
 (1,5,"Microbial Genetics, Molecular Technologies and Artificial Intelligence in Genome Analysis","Microbial Genetics and Modern Molecular Technologies. Specific Features of Microbial Genetics. Extrachromosomal Factors of Heredity. Mutations, Modifications, and Recombination. Artificial Intelligence in Microbial Genome Analysis.",["features of microbial genomes","bacterial chromosome","plasmids and extrachromosomal heredity","transposons and mobile genetic elements","spontaneous mutations","induced mutations","genotypic variation versus modification","transformation","transduction","conjugation and AI genome analysis"]),
 (1,6,"Antimicrobial Agents, Antimicrobial Resistance and Microbiological Foundations of Infection Control","Antimicrobial Agents and the Global Challenge of Antimicrobial Resistance. WHO Priority Pathogens. One Health. AMR. AI-Prediction of Antimicrobial Resistance. Microbiological Principles of Disinfection, Sterilization, Asepsis, and Antisepsis. Quality Control of Disinfection and Sterilization Procedures.",["antimicrobial agent classes","mechanisms of antimicrobial action","antimicrobial susceptibility testing","mechanisms of antimicrobial resistance","WHO priority pathogens","One Health approach","AI prediction of antimicrobial resistance","disinfection","sterilization, asepsis and antisepsis","quality control of disinfection and sterilization"]),
 (2,8,"General Medical Mycology: Fungal Biology, Mycoses and Modern Diagnostic Methods","General medical mycology. Fungal structure. Classification. Yeasts. Molds. Dimorphic fungi. AI in the diagnosis of mycoses. Fungal biofilms. Antifungal resistance.",["general features of fungi","fungal cell structure","classification of medically important fungi","yeast morphology","mould morphology","dimorphic fungi","superficial and systemic mycoses","laboratory diagnosis of mycoses","fungal biofilms","antifungal resistance and AI support"]),
 (2,9,"Fundamentals of Medical Parasitology: Parasite–Host Interaction and Modern Diagnostic Methods","Fundamentals of medical parasitology. Life cycles, routes of transmission, and parasite–host interaction. Migration syndromes in helminthiases. Modern diagnostic methods.",["medical parasitology concepts","parasite life cycles","definitive and intermediate hosts","routes of parasite transmission","parasite–host interactions","host immune responses to parasites","helminth migration syndromes","intestinal protozoa","microscopy and parasitological diagnosis","modern molecular and antigen tests"]),
 (2,10,"General Medical Virology: Viral Biology and Modern Technologies of Virological Diagnosis. Bacteriophages and Phage Typing","Virus classification. Viral structure. Viral life cycle. Virological research methods: virus cultivation, methods of virus detection and identification. Phage typing. Prediction of the emergence of new viral variants.",["principles of virus classification","viral capsid and envelope","viral genome types","viral attachment and entry","viral replication cycle","virus cultivation concepts","viral detection methods","viral identification and interpretation","bacteriophage biology and phage typing","prediction of viral variants"]),
 (2,11,"Microbial Ecology and the Human Microbiota: From Normobiosis to Dysbiosis","Human microbiota and dysbiosis. Normobiota of different biotopes of the human body. Dysbiosis. Fundamentals of laboratory diagnosis of dysbiotic conditions and opportunities for correction.",["human microbiota definition","normal microbiota of skin","oral and respiratory microbiota","intestinal microbiota","urogenital microbiota","colonization resistance","dysbiosis and its causes","laboratory diagnosis of dysbiosis","microbiota and host health","principles and limits of microbiota correction"]),
 (2,12,"The Infectious Process and HAIs: Laboratory Monitoring and Opportunities of AI","Infection. Classification of Infectious Diseases. Laboratory Investigation of Healthcare-Associated Infections (HAIs). AI-Based Clinical Decision Support Systems. Application of AI in Infection Surveillance.",["infection and infectious process","classification of infectious diseases","stages and outcomes of infection","routes of infection transmission","healthcare-associated infections","risk factors for HAIs","laboratory investigation of HAIs","infection surveillance","AI-based clinical decision support","limitations and governance of AI surveillance"]),
 (2,13,"Microbial Virulence Factors and Methods for Their Study","Biological research method. Virulence factors.",["pathogenicity and virulence","adhesins","invasins","toxins","exotoxins and endotoxin","capsules and immune evasion","enzymes contributing to virulence","biofilm-associated virulence","biological research methods for virulence","interpretation and limitations of virulence evidence"]),
 (2,14,"Antigens and Antibodies: Structure, Properties and Significance in Infectious Diseases","General characteristics of antigens and antibodies. Types and properties. Structure. Microbial antigens.",["antigen definition and properties","epitopes and antigenic determinants","hapten and carrier concepts","immunogenicity and antigenicity","antibody basic structure","immunoglobulin classes","antigen–antibody specificity","microbial surface antigens","antigenic variation","diagnostic use of antigen–antibody reactions"]),
 (2,15,"Immune Response in Infectious Diseases: Mechanisms and Formation Features","Concept of immunity. Types and mechanisms of immunity. Forms of immune response. Features of the immune response in various infectious diseases.",["concept and types of immunity","innate immune response","adaptive humoral response","adaptive cellular response","antigen presentation","T lymphocyte functions","B lymphocyte and antibody responses","immune memory","immune responses to bacterial infections","immune responses to viral fungal and parasitic infections"]),
 (2,16,"Non-Specific Resistance Factors of the Body and Specific Immune Protection in Infections","Factors of non-specific resistance of the body and methods for their determination. Principles of immunodiagnosis, immunoprophylaxis and immunotherapy.",["physical barriers","chemical barriers and antimicrobial factors","phagocytosis","complement system","inflammation and acute-phase response","natural killer cells","methods for assessing non-specific resistance","principles of immunodiagnosis","immunoprophylaxis and vaccines","principles of immunotherapy"]),
 (2,17,"Modern Laboratory Diagnosis of Infectious Diseases: From Classical Methods to Digital Technologies and AI","Modern laboratory diagnosis of infectious diseases (serological reactions, rapid tests, PCR, sequencing and automated analyzers).",["specimen selection and pre-analytical quality","microscopy and staining in diagnosis","culture-based diagnosis","agglutination and precipitation reactions","ELISA and other serological tests","rapid diagnostic tests","PCR principles and interpretation","sequencing in pathogen diagnosis","automated microbiology analyzers","AI and digital tools in laboratory diagnosis"]),
]

def _seed_syllabus_question_bank():
    """Create 30 open-response prompts per teaching week once; teachers may edit/add/deactivate them."""
    with db() as con:
        for module_no, serial_no, title, description, concepts in SYLLABUS_WEEKS:
            code = f"M{module_no}-W{serial_no}"
            con.execute("INSERT OR IGNORE INTO syllabus_topics(topic_code,module_no,serial_no,title,description) VALUES(?,?,?,?,?)", (code,module_no,serial_no,title,description))
            existing = con.execute("SELECT COUNT(*) FROM exam_questions WHERE category=?", (code,)).fetchone()[0]
            if existing >= 30:
                continue
            prompts = []
            for concept in concepts:
                prompts.extend([
                    f"Define and describe {concept}. Include its key characteristics and relevant microbiological terminology.",
                    f"Explain the biological or clinical significance of {concept}. How does it relate to the broader topic of {title.lower()}?",
                    f"A student is given a case or laboratory finding involving {concept}. Explain how you would interpret the finding, what evidence is relevant, and what limitations should be considered."
                ])
            for idx, prompt in enumerate(prompts[:30], start=1):
                con.execute("INSERT INTO exam_questions(qtype,category,prompt,options_json,correct_answer,explanation,points,active) VALUES(?,?,?,?,?,?,?,1)",
                            ("short_answer",code,prompt,None,None,"Teacher-marked written response. Use the syllabus topic description and accepted scientific terminology when grading.",5.0))
        for module_no in (1,2):
            con.execute("INSERT OR IGNORE INTO midterm_settings(module_no,is_open,ticket_count) VALUES(?,0,30)", (module_no,))

_seed_syllabus_question_bank()

def _exam_attempt_for_user(username):
    return rows("SELECT * FROM exam_attempts WHERE username=? ORDER BY id DESC", (username,))


def rows(query, params=()):
    with db() as con:
        return [dict(r) for r in con.execute(query, params).fetchall()]

def execute(query, params=()):
    with db() as con:
        cur = con.execute(query, params)
        return cur.lastrowid

def df_query(query, params=()):
    return pd.DataFrame(rows(query, params))

def image_bytes(image, fmt="PNG"):
    b = BytesIO()
    image.save(b, format=fmt)
    return b.getvalue()

def csv_download(dataframe):
    return dataframe.to_csv(index=False).encode("utf-8-sig")

def fmt_num(value, digits=3):
    try:
        return f"{float(value):,.{digits}f}"
    except Exception:
        return "—"

def sample_options():
    return ["Not linked"] + [r["sample_id"] for r in rows("SELECT sample_id FROM samples ORDER BY sample_id")]

# -------------------- AI UTILITIES --------------------
def ai_feature_vector(image):
    """Simple, reproducible baseline features; not a substitute for deep learning."""
    im = ImageOps.exif_transpose(image).convert("RGB").resize((32, 32))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    flat = arr.reshape(-1)
    gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    # Basic texture and colour summaries supplement resized pixel values.
    features = [
        float(gray.mean()), float(gray.std()),
        float(np.mean(np.abs(np.diff(gray, axis=0)))),
        float(np.mean(np.abs(np.diff(gray, axis=1)))),
    ]
    for channel in range(3):
        hist, _ = np.histogram(arr[:, :, channel], bins=16, range=(0, 1), density=True)
        features.extend(hist.astype(float).tolist())
    return np.concatenate([flat, np.asarray(features, dtype=np.float32)])

AI_TASKS = {
    "Morphology classification": "Predict a labelled image category such as cocci, bacilli, budding yeast, pseudohyphae or hyphae.",
    "Biofilm maturity classification": "Predict user-defined maturity classes from standardised microscopy images.",
    "Organism image classification": "Learn labels from your reference images. Results are experimental and do not confirm species identity.",
}
MODEL_DIR = DATA_DIR / "ai_models"
MODEL_DIR.mkdir(exist_ok=True)

def load_ai_model(task):
    rec = rows("SELECT * FROM ai_models WHERE task=?", (task,))
    if not rec:
        return None, None
    try:
        if rec[0].get("model_blob"):
            return joblib.load(BytesIO(rec[0]["model_blob"])), rec[0]
        model_path = MODEL_DIR / rec[0]["model_file"]
        if model_path.exists():
            return joblib.load(model_path), rec[0]
        return None, rec[0]
    except Exception:
        return None, rec[0]





# -------------------- CLOUD DATASET + REFERENCE COMPARISON --------------------
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
MAIN_ORGANISMS = ["Staphylococcus aureus", "Escherichia coli", "Candida albicans"]

# Strict study whitelist for the Microscopy & Morphology comparison pathway.
# Other organism classes may remain in Hugging Face storage, but are never
# indexed or compared by this module unless deliberately added here later.
MORPHOLOGY_FOCUS_ORGANISMS = [
    "Staphylococcus",
    "Streptococcus",
    "Streptococcus pneumoniae",
    "Escherichia coli",
    "Neisseria gonorrhoeae",
    "Candida albicans",
]

MORPHOLOGY_CLASS_PROFILE = {
    "Staphylococcus": "Staphylococcus aureus",
    "Streptococcus": "Streptococcus spp.",
    "Streptococcus pneumoniae": "Streptococcus pneumoniae",
    "Escherichia coli": "Escherichia coli",
    "Neisseria gonorrhoeae": "Neisseria gonorrhoeae",
    "Candida albicans": "Candida albicans",
}


# Offline teaching profiles for the six organisms in the focused morphology pathway.
# Genus-level entries are deliberately labelled as groups: species within a genus
# can differ in virulence, disease and prevention. This is educational content,
# not a clinical decision-support or species-confirmation system.
MORPHOLOGY_STUDY_PROFILES = {
 "Staphylococcus": {
  "heading":"Staphylococcus (focus: S. aureus)", "taxon":"Bacteria · Bacillota (Firmicutes)", "genus":"Staphylococcus", "family":"Staphylococcaceae",
  "morphology":"Gram-positive cocci, commonly in irregular grape-like clusters; may also occur singly, in pairs or short groups. Non-spore-forming; generally non-motile. Facultative anaerobes; catalase-positive genus-level laboratory clue.",
  "characteristics":"S. aureus is commonly coagulase-positive and may produce golden colonies and beta-haemolysis, but these are not universal or sufficient alone. Many staphylococci colonise skin and anterior nares. S. aureus can produce adhesins, enzymes, toxins and biofilm; coagulase-negative species such as S. epidermidis are important device-associated organisms.",
  "pathogenesis":["Colonisation of skin or mucosal surfaces, or entry through a break in the skin / device site.","Adherence to host tissues or implanted material using surface adhesins; biofilm may develop on devices.","Immune evasion and local tissue damage through factors such as protein A, capsule, enzymes and cytotoxins (factor repertoire varies by strain).","Invasion and spread can produce local suppuration or, in severe cases, bloodstream dissemination and metastatic infection."],
  "diseases":"Skin and soft-tissue infections (folliculitis, boils, abscesses, impetigo, wound infection); pneumonia; bacteraemia / sepsis; endocarditis; osteomyelitis; septic arthritis; and toxin-mediated syndromes such as food poisoning, toxic shock syndrome and scalded-skin syndrome. These are especially associated with S. aureus; not all Staphylococcus species cause the same disease.",
  "transmission":"Direct contact with colonised or infected skin, contaminated hands / equipment, wound drainage, and sometimes contaminated food (for toxin-mediated food poisoning). Asymptomatic carriage is common.",
  "prevention":"Hand hygiene; wound covering and appropriate wound care; cleaning and sterilisation of reusable equipment; infection-control precautions for draining lesions; safe food handling; and device-care bundles. Antibiotic choice must follow susceptibility results and local guidance; antimicrobial resistance, including MRSA, is important.",
  "diagnosis":"Gram stain is a clue only. Culture with validated identification and susceptibility testing is used as appropriate; coagulase / other biochemical tests or MALDI-TOF may assist. Do not distinguish S. aureus from other staphylococci by cluster morphology alone.",
  "caution":"Your study label is genus-level. The clinical profile above emphasises S. aureus, but a Staphylococcus-like image cannot prove S. aureus or distinguish it from S. epidermidis and other staphylococci."
 },
 "Streptococcus": {
  "heading":"Streptococcus (genus-level group)", "taxon":"Bacteria · Bacillota (Firmicutes)", "genus":"Streptococcus", "family":"Streptococcaceae",
  "morphology":"Gram-positive cocci, classically in chains or pairs; chain length varies with species, growth and smear preparation. Non-spore-forming, generally non-motile, catalase-negative; many are facultative anaerobes or aerotolerant.",
  "characteristics":"A diverse genus. Clinical classification may use haemolysis pattern, Lancefield group antigens (where applicable), and species-specific laboratory tests. Virulence factors differ substantially: examples include M protein and streptolysins in S. pyogenes, and capsule in several pathogenic species. Do not assume every Streptococcus species has the same disease profile.",
  "pathogenesis":["Colonisation of a relevant mucosal surface or skin, depending on species.","Adherence to epithelial cells using surface adhesins and other binding proteins.","Evasion of host defences and local injury through species-specific factors such as capsule, M protein, enzymes or toxins.","Local infection may remain at the entry site or spread to deeper tissues / blood; immune-mediated sequelae can follow some infections."],
  "diseases":"Species-dependent: S. pyogenes can cause pharyngitis, impetigo, cellulitis, erysipelas, scarlet fever, invasive soft-tissue disease and post-infectious rheumatic fever or glomerulonephritis. S. agalactiae can cause neonatal sepsis / meningitis and maternal infections. Other streptococci can cause dental caries, endocarditis or other infections. This genus-level label does not identify which disease profile applies.",
  "transmission":"Varies by species: respiratory droplets / close contact, direct contact with skin lesions, maternal-to-newborn transmission during childbirth, or endogenous spread from oral / gastrointestinal flora.",
  "prevention":"Respiratory hygiene and handwashing; avoid sharing items contaminated by respiratory secretions; prompt assessment and appropriate treatment of suspected infections; antenatal screening / intrapartum prevention for group B streptococcus according to local guidelines; dental hygiene for oral streptococci. Vaccines exist for selected species, not the genus as a whole.",
  "diagnosis":"Culture and species / group identification are needed. Depending on the suspected species, tests may include antigen grouping, haemolysis, rapid antigen or molecular assays. Cocci in chains support a broad morphology description only.",
  "caution":"This is a broad genus-level branch. The app must not equate generic Streptococcus with S. pyogenes or any single species. S. pneumoniae is a separate branch in your algorithm."
 },
 "Streptococcus pneumoniae": {
  "heading":"Streptococcus pneumoniae (pneumococcus)", "taxon":"Bacteria · Bacillota (Firmicutes)", "genus":"Streptococcus", "family":"Streptococcaceae",
  "morphology":"Gram-positive, lancet-shaped diplococci; may occur in short chains. Encapsulated strains often show a clear capsule halo with appropriate methods. Non-motile and non-spore-forming; alpha-haemolysis is typical on blood agar.",
  "characteristics":"Polysaccharide capsule is a major virulence factor; numerous serotypes exist. Other factors include pneumolysin, autolysin and surface adhesins. It may colonise the nasopharynx asymptomatically, especially in children. Optochin susceptibility and bile solubility are classical laboratory clues, with modern confirmatory methods as appropriate.",
  "pathogenesis":["Nasopharyngeal colonisation, often without symptoms.","Viral respiratory infection or impaired host defence may facilitate movement into the middle ear, sinuses or lower respiratory tract.","Capsule helps resist phagocytosis; pneumolysin and other factors contribute to inflammation and tissue injury.","Invasion into blood or across the blood–brain barrier can cause invasive disease such as bacteraemia or meningitis."],
  "diseases":"Community-acquired pneumonia; otitis media; sinusitis; meningitis; bacteraemia and sepsis. Risk of invasive disease is higher in young children, older adults and people with certain underlying conditions or absent / impaired splenic function.",
  "transmission":"Respiratory droplets and close contact with respiratory secretions; asymptomatic nasopharyngeal carriage contributes to spread.",
  "prevention":"Pneumococcal vaccination according to age and risk-group schedules; hand hygiene and respiratory etiquette; reduce exposure to tobacco smoke; manage underlying risk factors. Vaccine products cover selected serotypes and do not prevent every pneumococcal infection.",
  "diagnosis":"Appropriate specimen culture / molecular testing and validated identification. Lancet-shaped diplococci are suggestive, not confirmatory; distinguish from other Gram-positive cocci using laboratory methods.",
  "caution":"The app keeps pneumococcus separate from generic Streptococcus as requested. A diplococcal image alone cannot confirm pneumococcus."
 },
 "Escherichia coli": {
  "heading":"Escherichia coli (E. coli)", "taxon":"Bacteria · Pseudomonadota (Proteobacteria)", "genus":"Escherichia", "family":"Enterobacteriaceae",
  "morphology":"Gram-negative short rods (bacilli), usually occurring singly; non-spore-forming. Most strains are motile by peritrichous flagella, though non-motile variants exist. Facultative anaerobe; typically oxidase-negative and lactose-fermenting, but these are laboratory characteristics rather than image features.",
  "characteristics":"A normal member of the intestinal microbiota in humans and many animals, but some lineages carry virulence genes and cause disease. Pathotypes include diarrhoeagenic groups (for example ETEC, EPEC, EHEC/STEC, EIEC and EAEC) and extraintestinal pathogenic E. coli (ExPEC). Virulence traits vary by pathotype.",
  "pathogenesis":["Exposure and ingestion of a pathogenic strain in contaminated food / water, or transfer of intestinal flora to an extraintestinal site.","Adherence to intestinal epithelium or urinary tract tissues using pathotype-specific adhesins / fimbriae.","Pathotype-specific mechanisms follow: enterotoxins alter intestinal secretion; Shiga toxin damages cells and vessels; attaching-and-effacing lesions disrupt epithelial function; invasive strains enter mucosal cells.","Disease results from secretory diarrhoea, inflammatory / bloody diarrhoea, urinary infection or bloodstream spread depending on strain and site."],
  "diseases":"Urinary tract infection, pyelonephritis, bloodstream infection and neonatal meningitis (often ExPEC); diarrhoeal disease including traveller's diarrhoea, dysentery-like illness and haemorrhagic colitis depending on pathotype. Shiga-toxin-producing strains can cause haemolytic uraemic syndrome.",
  "transmission":"Faecal–oral spread through contaminated food or water, undercooked food, unpasteurised products, contaminated produce, person-to-person spread, and cross-contamination. UTIs commonly arise from the person's own intestinal flora.",
  "prevention":"Safe drinking water and sanitation; handwashing; cook foods thoroughly; prevent raw-to-ready-to-eat cross-contamination; wash produce; use pasteurised products; and follow food-safety advice. Avoid antibiotics / antimotility medicines for suspected STEC unless directed by a clinician because some interventions may increase complication risk.",
  "diagnosis":"Stool, urine, blood or other specimen testing according to syndrome; culture, biochemical / mass-spectrometry identification and pathotype-specific toxin / molecular testing may be needed. Rod shape cannot distinguish pathogenic from harmless E. coli or from other Gram-negative rods.",
  "caution":"The E. coli branch includes many strains with very different clinical behaviour. Microscopy cannot identify a pathotype or determine whether an isolate is harmless or pathogenic."
 },
 "Neisseria gonorrhoeae": {
  "heading":"Neisseria gonorrhoeae (gonococcus)", "taxon":"Bacteria · Pseudomonadota (Proteobacteria)", "genus":"Neisseria", "family":"Neisseriaceae",
  "morphology":"Gram-negative, kidney- or coffee-bean-shaped diplococci, often with adjacent flattened sides. In urethral exudate from symptomatic men they may be seen intracellularly in neutrophils; this appearance is not universally present in all specimens or populations. Non-motile and non-spore-forming; oxidase-positive.",
  "characteristics":"Human-adapted pathogen that infects columnar epithelium of the urogenital tract, rectum, pharynx and conjunctiva. Pili and Opa proteins support attachment and variation; antigenic variation helps immune evasion. Increasing antimicrobial resistance is a major public-health concern.",
  "pathogenesis":["Transmission during sexual contact or perinatally during delivery.","Pili and Opa proteins mediate attachment to mucosal epithelial cells; the organism can enter cells and cross / disrupt epithelial barriers.","Local inflammation recruits neutrophils; gonococci can survive aspects of host defence and vary surface antigens.","Infection may remain local, ascend in the reproductive tract, or disseminate to joints, skin and blood in a minority of cases."],
  "diseases":"Urethritis and cervicitis; pelvic inflammatory disease, infertility and ectopic pregnancy; epididymitis; proctitis and pharyngitis; disseminated gonococcal infection (arthritis / tenosynovitis / skin lesions); and neonatal conjunctivitis. Infection can be asymptomatic, particularly at some anatomical sites.",
  "transmission":"Sexual contact involving infected genital, rectal or pharyngeal mucosa; perinatal transmission during childbirth. Infection at one site does not rule out infection at another site.",
  "prevention":"Consistent condom use reduces risk; regular testing based on exposure and local guidance; prompt treatment; testing and treatment of sexual partners; abstain from sexual contact until treatment guidance is met; and retesting when recommended because reinfection is common. There is no routinely used vaccine. Follow current local / national guidance because resistance patterns change.",
  "diagnosis":"NAAT is widely used and should sample exposed anatomical sites. Culture is important when antimicrobial susceptibility testing is needed. Intracellular Gram-negative diplococci in a suitable symptomatic male urethral specimen can be strongly suggestive, but microscopy is not a reliable rule-out test and is not sufficient for all sites / populations.",
  "caution":"A kidney-shaped diplococcus is a morphology clue, not a diagnosis of gonorrhoea. Never infer sexual history or infection status from an image. Confirm using validated testing."
 },
 "Candida albicans": {
  "heading":"Candida albicans (fungus / yeast)", "taxon":"Fungi · Ascomycota", "genus":"Candida", "family":"Debaryomycetaceae",
  "morphology":"Oval budding yeast cells; may form pseudohyphae and true hyphae depending on conditions. Gram staining may show purple-staining yeast, but it is not classified through the bacterial Gram-positive / Gram-negative decision branch. Germ-tube formation is a classical laboratory feature, not a stand-alone definitive identification.",
  "characteristics":"Common human commensal of mucosal surfaces and gastrointestinal tract. It is polymorphic and can switch between yeast and filamentous forms. Adhesion, biofilm formation, phenotypic switching, secreted aspartyl proteases and candidalysin contribute to pathogenic potential. Colonisation does not automatically mean infection.",
  "pathogenesis":["Colonisation of mucosal surfaces or skin, often as part of the normal microbiota.","Disruption of normal bacterial flora, altered mucosal barriers, moisture, device presence or impaired host immunity can favour overgrowth or invasion.","Adhesion and transition between yeast and hyphal forms support tissue interaction; biofilm can form on indwelling devices.","Local epithelial damage and host inflammatory responses produce mucocutaneous disease; in vulnerable patients organisms may enter blood and disseminate."],
  "diseases":"Oropharyngeal thrush; vulvovaginal candidiasis; intertrigo and other cutaneous candidiasis; oesophagitis; and invasive candidiasis / candidemia, especially in hospitalised or immunocompromised patients and those with central venous catheters. Symptoms and risk depend on site and host.",
  "transmission":"Most mucocutaneous disease reflects overgrowth of the person's own colonising Candida rather than acquisition from another person. Invasive infection often follows endogenous translocation or device-associated entry; healthcare transmission is possible but not the usual explanation for routine thrush.",
  "prevention":"Good oral, skin and device care; keep skin folds dry; minimise unnecessary broad-spectrum antibiotics and invasive devices; manage diabetes and other predisposing factors; and use antifungals only when clinically indicated. There is no general vaccine. Avoid treating asymptomatic colonisation unless a specific clinical guideline indicates it.",
  "diagnosis":"Microscopy / KOH preparation and culture or validated molecular methods according to site; species identification is important in invasive disease. Budding yeast and pseudohyphae support a Candida-like fungal description but do not alone prove C. albicans.",
  "caution":"Candida is handled as a separate fungal pathway. Do not force it into bacterial Gram-positive / Gram-negative logic; morphology alone cannot establish species or distinguish colonisation from disease."
 }
}

def render_morphology_study_profile(name):
    """Render a full offline microbiology teaching profile in the morphology page."""
    profile = MORPHOLOGY_STUDY_PROFILES[name]
    st.markdown(f"#### {profile['heading']}")
    st.markdown(f"**Taxonomic group:** {profile['taxon']} \n**Genus:** {profile['genus']} \n**Family:** {profile['family']}")
    st.markdown(f"**Microscopic morphology** \n{profile['morphology']}")
    st.markdown(f"**Important microbiological characteristics** \n{profile['characteristics']}")
    st.markdown("**Pathogenesis — conceptual sequence**")
    for i, step in enumerate(profile['pathogenesis'], 1):
        with st.expander(f"Stage {i} · {step.split('.')[0][:85]}"):
            st.write(step)
            st.caption("Learning point: connect this stage with the organism's virulence factors and the clinical manifestation that may follow.")
    st.markdown(f"**Diseases caused / associated** \n{profile['diseases']}")
    st.markdown(f"**Transmission** \n{profile['transmission']}")
    st.markdown(f"**Prevention and control** \n{profile['prevention']}")
    st.markdown(f"**Laboratory diagnosis and confirmation** \n{profile['diagnosis']}")
    st.info(profile['caution'])





MORPHOLOGY_COMMONS_TERMS = {
    "Staphylococcus": '"Staphylococcus" microscopy Gram stain',
    "Streptococcus": '"Streptococcus" microscopy Gram stain -pneumoniae',
    "Streptococcus pneumoniae": '"Streptococcus pneumoniae" Gram stain microscopy',
    "Escherichia coli": '"Escherichia coli" Gram stain microscopy',
    "Neisseria gonorrhoeae": '"Neisseria gonorrhoeae" Gram stain microscopy',
    "Candida albicans": '"Candida albicans" microscopy Gram stain yeast',
}

@st.cache_data(ttl=86400, show_spinner=False)
def get_builtin_morphology_reference_index(organism_names):
    """Fetch up to 15 fixed, attribution-linked microscopy references per selected class. Existing curated links are included first; Commons search fills the library where relevant files are available. Returned images are cached for 24 hours. """
    records=[]
    for organism in organism_names:
        seen=set()
        for item in MORPHOLOGY_REFERENCE_ATLAS:
            if item["organism"]==organism and item["url"] not in seen:
                records.append(dict(item)); seen.add(item["url"])
        # Query Commons only for this selected branch; never search unrelated organisms.
        if len(seen)<10:
            params={"action":"query","generator":"search","gsrsearch":"filetype:bitmap "+MORPHOLOGY_COMMONS_TERMS[organism],
                    "gsrnamespace":6,"gsrlimit":30,"prop":"imageinfo","iiprop":"url|extmetadata","iiurlwidth":700,"format":"json"}
            try:
                req=Request("https://commons.wikimedia.org/w/api.php?"+urlencode(params),headers={"User-Agent":"MicroScope360 educational morphology reference/1.0 (Streamlit app)"})
                with urlopen(req,timeout=5) as response:
                    payload=json.loads(response.read().decode("utf-8"))
                pages=(payload.get("query",{}).get("pages",{}) or {}).values()
                for page in sorted(pages,key=lambda x:x.get("title","")):
                    title=page.get("title","")
                    low=title.lower()
                    # Keep the intended organism identity clear; do not mix pneumococcus
                    # into the generic Streptococcus class.
                    if organism=="Streptococcus" and "pneumoniae" in low: continue
                    if organism=="Streptococcus pneumoniae" and "pneumoniae" not in low: continue
                    ii=(page.get("imageinfo") or [{}])[0]
                    url=ii.get("thumburl") or ii.get("url")
                    if not url or url in seen: continue
                    meta=ii.get("extmetadata",{})
                    license_name=(meta.get("LicenseShortName",{}) or {}).get("value","See source page")
                    source="https://commons.wikimedia.org/wiki/"+title.replace(" ","_")
                    records.append({"organism":organism,"caption":title.replace("File:","")+" · Wikimedia Commons",
                                    "url":url,"source":source,"licence":license_name+" · see source page"})
                    seen.add(url)
                    if len(seen)>=10: break
            except Exception:
                # App remains usable offline with its curated starter references.
                pass
    # Extract features only from actual image bytes; failures are skipped, never counted.
    indexed=[]
    for item in records:
        try:
            req=Request(item["url"],headers={"User-Agent":"MicroScope360 educational morphology reference/1.0"})
            with urlopen(req,timeout=5) as response:
                body=response.read(8*1024*1024+1)
            if len(body)>8*1024*1024: continue
            feat=extract_cell_morphology(body)
            if feat.get("vector") is None or feat.get("object_count",0)<3: continue
            indexed.append({**item,"vector":feat["vector"],"shape_label":feat["shape_label"],"object_count":feat["object_count"]})
        except Exception:
            continue
    return indexed

def compare_morphology_to_builtin(upload_bytes, organism_names, group, gram, arrangement):
    refs=get_builtin_morphology_reference_index(tuple(organism_names))
    query=extract_cell_morphology(upload_bytes)
    if query.get("vector") is None:
        return {"error":"OpenCV is unavailable; install opencv-python-headless to compare image morphology.","counts":{},"candidates":[],"reference_count":len(refs)}
    q=np.asarray(query["vector"],dtype=np.float32)
    grouped={}
    for ref in refs: grouped.setdefault(ref["organism"],[]).append(ref)
    candidates=[]
    for name in organism_names:
        profile_name=MORPHOLOGY_CLASS_PROFILE.get(name)
        profile=ORGANISM_PROFILES.get(profile_name) if profile_name else None
        if not profile or not _morphology_compatible(profile,group,gram,arrangement,query["shape_label"]):
            continue
        items=grouped.get(name,[])
        if not items: continue
        distances=[float(np.linalg.norm(q-np.asarray(x["vector"],dtype=np.float32))) for x in items]
        candidates.append({"name":name,"distance":float(np.median(distances)),"reference_count":len(items),
                           "fit":"Closer morphology alignment" if float(np.median(distances))<=0.35 else "Partial morphology alignment" if float(np.median(distances))<=0.70 else "Weak morphology alignment",
                           "examples":items[:3],"morphology":profile.get("morphology","")})
    candidates.sort(key=lambda x:x["distance"])
    return {"counts":{name:len(grouped.get(name,[])) for name in organism_names},"candidates":candidates,
            "reference_count":len(refs),"warnings":["Reference images vary in staining, magnification, preparation and image quality. Similarity is a study aid, not organism confirmation.",
            "The target is 10 images per organism where suitable public images are available. Actual usable counts are displayed; unavailable images are not duplicated or fabricated."]}
# Curated starter teaching images; supplemented by live Wikimedia Commons image discovery.
# CDC PHIL images are public-domain educational material with attribution;
# Commons images retain their individual Creative Commons licence on source page.
MORPHOLOGY_REFERENCE_ATLAS = [
 {"organism":"Staphylococcus","caption":"Staphylococcus aureus Gram stain — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Staphylococcus_aureus_Gram_stain.jpg","source":"https://commons.wikimedia.org/wiki/File:Staphylococcus_aureus_Gram_stain.jpg","licence":"CC BY-SA 4.0 — attribution/share-alike"},
 {"organism":"Staphylococcus","caption":"Staphylococcus aureus Gram-stained cocci — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Staphylococcus_aureus_Gram.jpg","source":"https://commons.wikimedia.org/wiki/File:Staphylococcus_aureus_Gram.jpg","licence":"GFDL / CC BY-SA — see source page"},
 {"organism":"Staphylococcus","caption":"Staphylococcus clusters and arrangements — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Staphylococcus_in_Magnification_of_4000X.jpg","source":"https://commons.wikimedia.org/wiki/File:Staphylococcus_in_Magnification_of_4000X.jpg","licence":"CC BY-SA — see source page"},
 {"organism":"Staphylococcus","caption":"Staphylococcus haemolyticus Gram stain — genus-level comparison","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Staphylococcus_haemolyticus_in_Gram_staining.jpg","source":"https://commons.wikimedia.org/wiki/File:Staphylococcus_haemolyticus_in_Gram_staining.jpg","licence":"Wikimedia Commons — CC licence on source page; different Staphylococcus species"},
 {"organism":"Streptococcus","caption":"Streptococcus pyogenes chains — CDC PHIL 2109","url":"https://wwwn.cdc.gov/phil/PHIL_Images/09132002/00003/PHIL_2109_lores.jpg","source":"https://wwwn.cdc.gov/phil/Details.aspx?pid=2109","licence":"CDC PHIL — public-domain educational use; credit CDC"},
 {"organism":"Streptococcus","caption":"Streptococcus pyogenes chains — CDC PHIL 2110 (Pappenheim stain)","url":"https://wwwn.cdc.gov/phil/PHIL_Images/09132002/00004/PHIL_2110_lores.jpg","source":"https://wwwn.cdc.gov/phil/Details.aspx?pid=2110","licence":"CDC PHIL — public-domain educational use; not a Gram stain"},
 {"organism":"Streptococcus","caption":"Streptococcus pyogenes Gram stain — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Gram_stain_of_Streptococcus_pyogenes.jpg","source":"https://commons.wikimedia.org/wiki/File:Gram_stain_of_Streptococcus_pyogenes.jpg","licence":"CC BY 3.0 — attribution"},
 {"organism":"Streptococcus pneumoniae","caption":"S. pneumoniae reference photomicrograph — CDC PHIL 2111","url":"https://wwwn.cdc.gov/phil/PHIL_Images/09132002/00005/PHIL_2111_lores.jpg","source":"https://wwwn.cdc.gov/phil/Details.aspx?pid=2111","licence":"CDC PHIL — public-domain educational use; credit CDC"},
 {"organism":"Streptococcus pneumoniae","caption":"S. pneumoniae Gram stain — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Gram_stain_of_Streptococcus_pneumoniae.jpg","source":"https://commons.wikimedia.org/wiki/File:Gram_stain_of_Streptococcus_pneumoniae.jpg","licence":"CC0 / public domain dedication on source page"},
 {"organism":"Escherichia coli","caption":"E. coli Gram-stained rods — CDC PHIL 2112","url":"https://wwwn.cdc.gov/phil/PHIL_Images/09132002/00030/PHIL_2112_lores.jpg","source":"https://wwwn.cdc.gov/phil/Details.aspx?pid=2112","licence":"CDC PHIL — public-domain educational use; credit CDC"},
 {"organism":"Escherichia coli","caption":"E. coli Gram-stained rods — CDC PHIL 24573","url":"https://wwwn.cdc.gov/phil/PHIL_Images/24573/24573_lores.jpg","source":"https://wwwn.cdc.gov/phil/Details.aspx?pid=24573","licence":"CDC PHIL — public-domain educational use; credit CDC"},
 {"organism":"Escherichia coli","caption":"E. coli Gram stain — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Escherichia_coli_Gram_Stain.jpg","source":"https://commons.wikimedia.org/wiki/File:Escherichia_coli_Gram_Stain.jpg","licence":"CC BY-SA 4.0 — attribution/share-alike"},
 {"organism":"Neisseria gonorrhoeae","caption":"Intracellular gonococcal diplococci — CDC PHIL 3846","url":"https://wwwn.cdc.gov/phil/PHIL_Images/3846/3846_lores.jpg","source":"https://wwwn.cdc.gov/phil/Details.aspx?pid=3846","licence":"CDC PHIL — public-domain educational use; credit CDC"},
 {"organism":"Neisseria gonorrhoeae","caption":"Gonococcal smear with intracellular diplococci — CDC PHIL 3694","url":"https://wwwn.cdc.gov/phil/PHIL_Images/20041118/78b5f275be13447a8d1a0e365019244f/3694_lores.jpg","source":"https://wwwn.cdc.gov/phil/Details.aspx?pid=3694","licence":"CDC PHIL — public-domain educational use; credit CDC"},
 {"organism":"Neisseria gonorrhoeae","caption":"Gonococcal smear — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Neisseria_gonorrhoeae_and_pus_cells_Gram_stain.jpg","source":"https://commons.wikimedia.org/wiki/File:Neisseria_gonorrhoeae_and_pus_cells_Gram_stain.jpg","licence":"CC BY-SA 4.0 — attribution/share-alike"},
 {"organism":"Candida albicans","caption":"C. albicans germ-tube formation — CDC PHIL 26757","url":"https://wwwn.cdc.gov/phil/PHIL_Images/26757/26757_lores.jpg","source":"https://wwwn.cdc.gov/phil/Details.aspx?pid=26757","licence":"CDC PHIL — public-domain educational use; credit CDC"},
 {"organism":"Candida albicans","caption":"Candida albicans Gram-stained budding yeast and pseudohyphae — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Candida_albicans_-_Gram_stain.jpg","source":"https://commons.wikimedia.org/wiki/File:Candida_albicans_-_Gram_stain.jpg","licence":"CC BY-SA 4.0 — attribution/share-alike"},
 {"organism":"Candida albicans","caption":"Microscopic morphology of C. albicans in Gram-stained sputum — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Microscopic_morphology_of_Candida_albicans_in_Gram_staining_of_sputum.jpg","source":"https://commons.wikimedia.org/wiki/File:Microscopic_morphology_of_Candida_albicans_in_Gram_staining_of_sputum.jpg","licence":"Wikimedia Commons — see individual file licence"},
 {"organism":"Candida albicans","caption":"Budding yeast and pseudohyphae in Gram-stained culture — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Yeast_Cells,_Budding_Forms,_and_Pseudohyphae_in_Gram-Stained_Culture.jpg","source":"https://commons.wikimedia.org/wiki/File:Yeast_Cells,_Budding_Forms,_and_Pseudohyphae_in_Gram-Stained_Culture.jpg","licence":"CC BY-SA 4.0 — attribution/share-alike"},
 {"organism":"Candida albicans","caption":"Candida with pseudohyphae — Wikimedia Commons","url":"https://commons.wikimedia.org/wiki/Special:FilePath/Candida_with_pseudohyphae.jpg","source":"https://commons.wikimedia.org/wiki/File:Candida_with_pseudohyphae.jpg","licence":"Wikimedia Commons — see individual file licence"},
]

def render_morphology_reference_atlas(organism_names=None):
    selected=[x for x in MORPHOLOGY_REFERENCE_ATLAS if organism_names is None or x["organism"] in organism_names]
    st.caption(f"{len(selected)} curated teaching images currently listed for this pathway. These are visual references, not a validated diagnostic training set.")
    cols=st.columns(2)
    for i,item in enumerate(selected):
        with cols[i%2]:
            try:
                st.image(item["url"],caption=item["caption"],use_container_width=True)
            except Exception:
                st.info("Image preview unavailable right now; use the source link below.")
            st.markdown(f"[Open original / attribution]({item['source']})")
            st.caption(item["licence"])

def render_morphology_quiz():
    questions=[
      ("Which arrangement most strongly suggests Staphylococcus?",["Clusters","Long chains","Lancet-shaped diplococci","Budding yeast"],"Clusters"),
      ("Which organism is classically described as lancet-shaped diplococci?",["E. coli","S. pneumoniae","S. aureus","C. albicans"],"S. pneumoniae"),
      ("Which of these is a Gram-negative diplococcus?",["N. gonorrhoeae","Streptococcus spp.","Staphylococcus spp.","Candida albicans"],"N. gonorrhoeae"),
      ("Which morphology is typical of E. coli?",["Short rods","Cocci in clusters","Pseudohyphae","Cocci in chains"],"Short rods"),
      ("Which feature supports a fungal Candida pathway?",["Budding yeast / pseudohyphae","Gram-negative rods","Lancet-shaped diplococci","Cocci in clusters"],"Budding yeast / pseudohyphae"),
    ]
    score=0
    answers=[]
    for i,(q,opts,correct) in enumerate(questions):
        ans=st.radio(q,opts,key=f"morph_quiz_{i}",index=None)
        answers.append((ans,correct))
    if st.button("Check morphology quiz",key="morph_quiz_check"):
        score=sum(1 for a,c in answers if a==c)
        st.success(f"Your score: {score}/{len(questions)}")
        for i,(a,c) in enumerate(answers,1):
            st.write(f"Question {i}: {'Correct' if a==c else 'Correct answer: '+c}")

def morphology_focus_class(organism):
    """Map cloud labels to one of the six permitted morphology study classes."""
    if not organism:
        return None
    name = str(organism).strip().lower().replace("_", " ").replace("-", " ")
    name = " ".join(name.split())
    if name in {"staphylococcus", "staphylococcus spp", "staphylococcus aureus", "staphylococcus epidermidis", "s aureus", "s epidermidis", "staph aureus"}:
        return "Staphylococcus"
    if name in {"streptococcus", "streptococcus spp", "streptococcus pyogenes", "s pyogenes"}:
        return "Streptococcus"
    if name in {"streptococcus pneumoniae", "s pneumoniae", "pneumococcus", "pneumococci"}:
        return "Streptococcus pneumoniae"
    if name in {"escherichia coli", "e coli", "ecoli"}:
        return "Escherichia coli"
    if name in {"neisseria gonorrhoeae", "n gonorrhoeae", "gonococcus", "gonococci"}:
        return "Neisseria gonorrhoeae"
    if name in {"candida albicans", "c albicans"}:
        return "Candida albicans"
    return None

# Recognise common scientific names when they appear in curated folder paths.
_ORGANISM_ALIASES = {
    "staphylococcus aureus": "Staphylococcus aureus", "s aureus": "Staphylococcus aureus", "staph aureus": "Staphylococcus aureus",
    "escherichia coli": "Escherichia coli", "e coli": "Escherichia coli", "ecoli": "Escherichia coli",
    "candida albicans": "Candida albicans", "c albicans": "Candida albicans",
    "neisseria gonorrhoeae": "Neisseria gonorrhoeae", "gonococcus": "Neisseria gonorrhoeae", "gonococci": "Neisseria gonorrhoeae",
    "neisseria meningitidis": "Neisseria meningitidis", "meningococcus": "Neisseria meningitidis", "meningococci": "Neisseria meningitidis",
    "streptococcus pneumoniae": "Streptococcus pneumoniae", "pneumococcus": "Streptococcus pneumoniae", "pneumococci": "Streptococcus pneumoniae",
    "mycobacterium tuberculosis": "Mycobacterium tuberculosis", "tuberculosis": "Mycobacterium tuberculosis", "mycobacterium": "Mycobacterium tuberculosis",
    "pseudomonas aeruginosa": "Pseudomonas aeruginosa", "pseudomonas": "Pseudomonas aeruginosa",
    "bacillus subtilis": "Bacillus subtilis", "bacillus": "Bacillus subtilis",
    "enterococcus faecalis": "Enterococcus faecalis", "enterococcus": "Enterococcus faecalis",
    "klebsiella pneumoniae": "Klebsiella pneumoniae", "klebsiella": "Klebsiella pneumoniae",
    "salmonella enterica": "Salmonella enterica", "salmonella": "Salmonella enterica",
    "vibrio cholerae": "Vibrio cholerae", "vibrio": "Vibrio cholerae",
    "listeria monocytogenes": "Listeria monocytogenes", "listeria": "Listeria monocytogenes",
    "proteus mirabilis": "Proteus mirabilis", "proteus": "Proteus mirabilis",
    "acinetobacter baumannii": "Acinetobacter baumannii", "acinetobacter": "Acinetobacter baumannii",
    "shigella": "Shigella spp.", "shigella flexneri": "Shigella flexneri",
    "streptococcus pyogenes": "Streptococcus pyogenes", "streptococcus": "Streptococcus spp.",
    "staphylococcus epidermidis": "Staphylococcus epidermidis", "s epidermidis": "Staphylococcus epidermidis",
    "candida": "Candida spp.", "aspergillus": "Aspergillus spp.",
}


# Organism phenotype profiles are used only to construct a transparent morphology
# differential. They are not a trained classifier and are never treated as diagnosis.
ORGANISM_PROFILES = {
    "Staphylococcus aureus": {"group":"Bacterium","shape":"cocci","gram":"Gram-positive","arrangement":"clusters","morphology":"Cocci, commonly in irregular clusters","information":"A Gram-positive coccus associated with skin and mucosal colonisation and capable of biofilm formation. Species confirmation requires validated laboratory identification."},
    "Staphylococcus epidermidis": {"group":"Bacterium","shape":"cocci","gram":"Gram-positive","arrangement":"clusters","morphology":"Cocci, often in clusters","information":"A coagulase-negative staphylococcus and common skin commensal; it can form biofilms on medical-device surfaces. Morphology does not distinguish it from other staphylococci."},
    "Streptococcus pneumoniae": {"group":"Bacterium","shape":"cocci","gram":"Gram-positive","arrangement":"pairs / diplococci","morphology":"Lancet-shaped diplococci, sometimes short chains","information":"A Gram-positive, encapsulated diplococcus. Other streptococci can overlap in smear appearance; confirm with validated tests."},
    "Streptococcus pyogenes": {"group":"Bacterium","shape":"cocci","gram":"Gram-positive","arrangement":"chains","morphology":"Cocci in chains or pairs","information":"A beta-haemolytic group A streptococcus. Cell shape and Gram reaction are not species-specific."},
    "Streptococcus spp.": {"group":"Bacterium","shape":"cocci","gram":"Gram-positive","arrangement":"chains","morphology":"Cocci in chains or pairs","information":"Streptococci are Gram-positive cocci commonly arranged in chains or pairs. Genus and species confirmation need additional tests."},
    "Enterococcus faecalis": {"group":"Bacterium","shape":"cocci","gram":"Gram-positive","arrangement":"pairs / diplococci","morphology":"Cocci in pairs or short chains","information":"A Gram-positive coccus that may occur in pairs or short chains. It overlaps morphologically with streptococci."},
    "Neisseria gonorrhoeae": {"group":"Bacterium","shape":"cocci","gram":"Gram-negative","arrangement":"pairs / diplococci","morphology":"Kidney-shaped Gram-negative diplococci","information":"A Neisseria species. A diplococcal appearance is not sufficient for species identification; specimen context and validated confirmatory testing are essential."},
    "Neisseria meningitidis": {"group":"Bacterium","shape":"cocci","gram":"Gram-negative","arrangement":"pairs / diplococci","morphology":"Gram-negative diplococci, sometimes intracellular in clinical specimens","information":"A Neisseria species whose morphology overlaps with other Gram-negative diplococci. Species identity requires confirmatory testing."},
    "Escherichia coli": {"group":"Bacterium","shape":"bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Short Gram-negative rods, usually singly","information":"A Gram-negative bacillus. Its basic morphology is shared by many Enterobacterales and other Gram-negative rods."},
    "Klebsiella pneumoniae": {"group":"Bacterium","shape":"bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Short, plump Gram-negative rods, usually singly or in pairs","information":"A Gram-negative bacillus that may appear encapsulated. Morphology alone cannot distinguish it from related organisms."},
    "Pseudomonas aeruginosa": {"group":"Bacterium","shape":"bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Slender Gram-negative rods, usually singly","information":"A non-fermenting Gram-negative bacillus. Species identification requires validated biochemical or molecular methods."},
    "Acinetobacter baumannii": {"group":"Bacterium","shape":"coccobacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Short plump rods / coccobacilli, often paired","information":"A Gram-negative coccobacillus. It can be difficult to distinguish morphologically from other short Gram-negative rods."},
    "Bacillus subtilis": {"group":"Bacterium","shape":"bacilli","gram":"Gram-positive","arrangement":"chains","morphology":"Large Gram-positive rods, sometimes in chains; spores may be present","information":"A Gram-positive rod-forming bacterium. Spore appearance and culture characteristics may assist description but do not alone establish species."},
    "Bacillus spp.": {"group":"Bacterium","shape":"bacilli","gram":"Gram-positive","arrangement":"chains","morphology":"Large Gram-positive rods, sometimes in chains","information":"Bacillus species are Gram-positive rods; some form endospores. Genus and species require further testing."},
    "Listeria monocytogenes": {"group":"Bacterium","shape":"bacilli","gram":"Gram-positive","arrangement":"single cells","morphology":"Small Gram-positive rods, sometimes in short chains","information":"A small Gram-positive rod. It may be confused with other short rods in stained smears."},
    "Corynebacterium spp.": {"group":"Bacterium","shape":"bacilli","gram":"Gram-positive","arrangement":"palisades","morphology":"Pleomorphic rods, often in palisades or angular arrangements","information":"Corynebacteria are pleomorphic Gram-positive rods. Arrangement can be suggestive but not definitive."},
    "Mycobacterium tuberculosis": {"group":"Bacterium","shape":"bacilli","gram":"Acid-fast / special stain","arrangement":"single cells","morphology":"Slender acid-fast bacilli; often beaded","information":"An acid-fast bacillus. Ziehl–Neelsen or fluorescent staining and validated molecular / culture methods are required; ordinary Gram stain is not an appropriate identification method."},
    "Salmonella enterica": {"group":"Bacterium","shape":"bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Gram-negative rods, usually singly","information":"A Gram-negative bacillus. Morphology overlaps with many enteric bacteria."},
    "Shigella spp.": {"group":"Bacterium","shape":"bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Short Gram-negative rods, usually singly","information":"A Gram-negative enteric bacillus. Species identification requires validated laboratory methods."},
    "Proteus mirabilis": {"group":"Bacterium","shape":"bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Gram-negative rods, usually singly","information":"A Gram-negative bacillus. Its morphology is not distinguishable from several other Gram-negative rods."},
    "Vibrio cholerae": {"group":"Bacterium","shape":"curved bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Curved or comma-shaped Gram-negative rods","information":"A curved Gram-negative bacillus. Curvature is a descriptive clue, not species confirmation."},
    "Candida albicans": {"group":"Fungus / yeast","shape":"yeast","gram":"Not a Gram stain","arrangement":"budding yeast","morphology":"Budding yeast cells; may form pseudohyphae and true hyphae","information":"A yeast that can show budding cells, pseudohyphae and hyphae depending on conditions. It is a fungus, not a bacterium."},
    "Candida spp.": {"group":"Fungus / yeast","shape":"yeast","gram":"Not a Gram stain","arrangement":"budding yeast","morphology":"Budding yeast; some species form pseudohyphae or hyphae","information":"Candida species are yeasts with overlapping microscopic appearances. Species-level identification requires additional methods."},
    "Aspergillus spp.": {"group":"Fungus / yeast","shape":"hyphae","gram":"Not a Gram stain","arrangement":"hyphae","morphology":"Septate hyphae with characteristic branching in suitable preparations","information":"A mould genus. Hyphal morphology may support a broad fungal differential but cannot establish species alone."},
    "Micrococcus luteus": {"group":"Bacterium","shape":"cocci","gram":"Gram-positive","arrangement":"tetrads / packets","morphology":"Gram-positive cocci commonly in tetrads or packets","information":"A Gram-positive coccus. Tetrad arrangement can be suggestive but overlaps with other cocci."},
    "Lactobacillus spp.": {"group":"Bacterium","shape":"bacilli","gram":"Gram-positive","arrangement":"chains","morphology":"Gram-positive rods, sometimes in chains","information":"Lactobacilli are Gram-positive rods with variable length and arrangement; morphology alone is not genus confirmation."},
    "Clostridium spp.": {"group":"Bacterium","shape":"bacilli","gram":"Gram-positive","arrangement":"single cells","morphology":"Gram-positive rods; endospores may be visible in suitable preparations","information":"Clostridia are anaerobic spore-forming rods. A smear appearance alone cannot establish genus or species."},
    "Haemophilus influenzae": {"group":"Bacterium","shape":"coccobacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Small pleomorphic Gram-negative coccobacilli","information":"A small Gram-negative coccobacillus. It can be difficult to distinguish from other short Gram-negative organisms by microscopy alone."},
    "Moraxella catarrhalis": {"group":"Bacterium","shape":"cocci","gram":"Gram-negative","arrangement":"pairs / diplococci","morphology":"Gram-negative diplococci, sometimes in short groups","information":"A Gram-negative diplococcus; its appearance overlaps with Neisseria and other diplococci."},
    "Campylobacter jejuni": {"group":"Bacterium","shape":"curved bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Curved, comma-shaped or gull-wing Gram-negative rods","information":"A curved Gram-negative bacillus. Shape can support a broad differential but is not species confirmation."},
    "Helicobacter pylori": {"group":"Bacterium","shape":"curved bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Curved or spiral Gram-negative rods","information":"A curved Gram-negative organism. Identification requires appropriate specimen and validated testing."},
    "Bordetella pertussis": {"group":"Bacterium","shape":"coccobacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Small Gram-negative coccobacilli","information":"A small Gram-negative coccobacillus. Microscopic appearance is not sufficiently specific for identification."},
    "Yersinia enterocolitica": {"group":"Bacterium","shape":"bacilli","gram":"Gram-negative","arrangement":"single cells","morphology":"Short Gram-negative rods / coccobacilli","information":"A Gram-negative enteric bacillus with overlapping morphology among related organisms."},
    "Streptococcus agalactiae": {"group":"Bacterium","shape":"cocci","gram":"Gram-positive","arrangement":"chains","morphology":"Gram-positive cocci in chains or pairs","information":"A group B streptococcus. Morphology is shared with other streptococci and cannot identify species."},
}

# Extend aliases for the organisms represented in the project's curated dataset.
_ORGANISM_ALIASES.update({
    "staphylococcus epidermidis":"Staphylococcus epidermidis", "s epidermidis":"Staphylococcus epidermidis",
    "streptococcus pneumoniae":"Streptococcus pneumoniae", "pneumococcus":"Streptococcus pneumoniae", "pneumococci":"Streptococcus pneumoniae",
    "streptococcus pyogenes":"Streptococcus pyogenes", "enterococcus faecalis":"Enterococcus faecalis", "enterococcus":"Enterococcus faecalis",
    "neisseria gonorrhoeae":"Neisseria gonorrhoeae", "gonococcus":"Neisseria gonorrhoeae", "gonococci":"Neisseria gonorrhoeae",
    "neisseria meningitidis":"Neisseria meningitidis", "meningococcus":"Neisseria meningitidis", "meningococci":"Neisseria meningitidis",
    "acinetobacter baumannii":"Acinetobacter baumannii", "acinetobacter":"Acinetobacter baumannii",
    "corynebacterium":"Corynebacterium spp.", "corynebacteria":"Corynebacterium spp.",
    "mycobacterium tuberculosis":"Mycobacterium tuberculosis", "mycobacterium":"Mycobacterium tuberculosis", "tuberculosis":"Mycobacterium tuberculosis",
    "klebsiella pneumoniae":"Klebsiella pneumoniae", "klebsiella":"Klebsiella pneumoniae",
    "salmonella enterica":"Salmonella enterica", "salmonella":"Salmonella enterica",
    "shigella flexneri":"Shigella spp.", "shigella":"Shigella spp.",
    "vibrio cholerae":"Vibrio cholerae", "vibrio":"Vibrio cholerae",
    "proteus mirabilis":"Proteus mirabilis", "proteus":"Proteus mirabilis",
    "listeria monocytogenes":"Listeria monocytogenes", "listeria":"Listeria monocytogenes",
    "bacillus subtilis":"Bacillus subtilis", "bacillus":"Bacillus spp.",
    "micrococcus luteus":"Micrococcus luteus", "micrococcus":"Micrococcus luteus",
    "lactobacillus":"Lactobacillus spp.", "lactobacilli":"Lactobacillus spp.",
    "clostridium":"Clostridium spp.", "clostridia":"Clostridium spp.",
    "haemophilus influenzae":"Haemophilus influenzae", "haemophilus":"Haemophilus influenzae",
    "moraxella catarrhalis":"Moraxella catarrhalis", "moraxella":"Moraxella catarrhalis",
    "campylobacter jejuni":"Campylobacter jejuni", "campylobacter":"Campylobacter jejuni",
    "helicobacter pylori":"Helicobacter pylori", "helicobacter":"Helicobacter pylori",
    "bordetella pertussis":"Bordetella pertussis", "bordetella":"Bordetella pertussis",
    "yersinia enterocolitica":"Yersinia enterocolitica", "yersinia":"Yersinia enterocolitica",
    "streptococcus agalactiae":"Streptococcus agalactiae",
    "candida albicans":"Candida albicans", "candida":"Candida spp.", "aspergillus":"Aspergillus spp.",
})

def detect_gram_stain(image_bytes):
    """Estimate purple/blue versus pink/red staining from image colour only."""
    with Image.open(BytesIO(image_bytes)) as im:
        im=ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((900,900))
        rgb=np.asarray(im,dtype=np.uint8)
    hsv=np.asarray(Image.fromarray(rgb).convert("HSV"),dtype=np.uint8)
    hue,sat,val=hsv[:,:,0],hsv[:,:,1],hsv[:,:,2]
    chromatic=(sat>=45)&(val>=35)&(val<=250)
    purple=chromatic&(hue>=145)&(hue<=220)
    pink_red=chromatic&((hue>=221)|(hue<=18))
    # RGB dominance helps reject brown/green background colour and illumination artefacts.
    r,g,b=rgb[:,:,0].astype(np.int16),rgb[:,:,1].astype(np.int16),rgb[:,:,2].astype(np.int16)
    purple &= (b>=g*1.03)&(r>=g*1.02)
    pink_red &= (r>=g*1.08)&(r>=b*1.02)
    p_count=int(purple.sum()); n_count=int(pink_red.sum())
    total=p_count+n_count
    p_share=100.0*p_count/total if total else 0.0
    n_share=100.0*n_count/total if total else 0.0
    colour_fraction=100.0*total/max(1,chromatic.size)
    if total < max(30,int(chromatic.size*0.001)):
        label="Uncertain / insufficient stain-colour signal"
        gram="Not specified"
    elif p_share>=58 and p_count>n_count*1.20:
        label="Gram-positive"
        gram="Gram-positive"
    elif n_share>=58 and n_count>p_count*1.20:
        label="Gram-negative"
        gram="Gram-negative"
    else:
        label="Mixed or ambiguous purple/pink staining"
        gram="Not specified"
    return {"label":label,"gram":gram,"purple_share":p_share,"pink_share":n_share,"coloured_fraction":colour_fraction}


def extract_cell_morphology(image_bytes):
    """Measure cell-like object geometry; descriptors are not species identification."""
    with Image.open(BytesIO(image_bytes)) as im:
        im=ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1100,1100))
        rgb=np.asarray(im)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY) if OPENCV_AVAILABLE else np.asarray(Image.fromarray(rgb).convert("L"))
    if not OPENCV_AVAILABLE:
        return {"shape_label":"Unavailable (OpenCV required)","object_count":0,"quality_label":"Not assessed","round_fraction":0.0,"rod_fraction":0.0,"median_aspect":0.0,"median_circularity":0.0,"vector":None,"mask":None,"arrangement_hint":"Not assessed"}

    # Prefer colour-selective stain segmentation when the slide contains a clear
    # purple/blue or pink/red signal; otherwise use contrast-based segmentation.
    stain=detect_gram_stain(image_bytes)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    hue,sat,val=hsv[:,:,0],hsv[:,:,1],hsv[:,:,2]
    colour_mask=np.zeros(gray.shape,dtype=np.uint8)
    if stain["gram"]=="Gram-positive":
        colour_mask[((hue>=100)&(hue<=155)&(sat>=45)&(val>=35))]=255
    elif stain["gram"]=="Gram-negative":
        colour_mask[(((hue>=156)|(hue<=12))&(sat>=45)&(val>=35))]=255
    colour_fraction=float(np.mean(colour_mask>0))
    if 0.001 < colour_fraction < 0.55:
        mask=colour_mask
    else:
        blurred=cv2.GaussianBlur(gray,(3,3),0)
        _,a=cv2.threshold(blurred,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        _,b=cv2.threshold(blurred,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        plausible=[m for m in (a,b) if 0.003<float(np.mean(m>0))<0.45]
        mask=plausible[0] if plausible else min((a,b),key=lambda m:abs(float(np.mean(m>0))-0.12))

    # Remove isolated noise and gently separate touching objects without
    # aggressively eroding small cocci.
    k=np.ones((3,3),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,k,iterations=1)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,k,iterations=1)
    n,lab,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
    min_area=max(5,int(mask.size*0.000002)); max_area=max(min_area+1,int(mask.size*0.008))
    aspects=[]; circs=[]; areas=[]; centres=[]; eccentricities=[]; accepted_component_ids=[]
    for i in range(1,n):
        x,y,w,h,area=[int(v) for v in stats[i]]
        if not (min_area<=area<=max_area):
            continue
        aspect=max(w,h)/max(1,min(w,h))
        comp=(lab[y:y+h,x:x+w]==i).astype(np.uint8)*255
        contours,_=cv2.findContours(comp,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours: continue
        contour=max(contours,key=cv2.contourArea)
        perimeter=cv2.arcLength(contour,True)
        circularity=min(1.0,(4*np.pi*area/(perimeter*perimeter))) if perimeter>0 else 0.0
        if len(contour)>=5:
            (_, _),(ma,mi),_=cv2.fitEllipse(contour)
            ecc=float(np.sqrt(max(0.0,1.0-(min(ma,mi)/max(ma,mi))**2))) if max(ma,mi)>0 else 0.0
        else:
            ecc=min(1.0,max(0.0,(aspect-1.0)/max(aspect,1.0)))
        aspects.append(float(aspect)); circs.append(float(circularity)); areas.append(float(area)); centres.append(centroids[i]); eccentricities.append(ecc); accepted_component_ids.append(i)

    # Rebuild the preview from accepted cell-sized components only. This prevents
    # large merged background regions / edge bars from appearing as a black strip.
    cleaned_mask=np.zeros_like(mask)
    for component_id in accepted_component_ids:
        cleaned_mask[lab==component_id]=255
    mask=cleaned_mask
    count=len(aspects)
    if count:
        a=np.asarray(aspects); c=np.asarray(circs); e=np.asarray(eccentricities)
        round_fraction=float(np.mean((a<1.45)&(c>=0.45)))
        rod_fraction=float(np.mean(a>=1.75))
        oval_fraction=float(np.mean((a>=1.25)&(a<1.75)&(c>=0.35)))
        median_aspect=float(np.median(a)); median_circularity=float(np.median(c))
        median_eccentricity=float(np.median(e))
        if round_fraction>=0.55: label="Cocci / round-cell predominant"
        elif rod_fraction>=0.50: label="Bacilli / rod-like predominant"
        elif oval_fraction>=0.45: label="Oval / coccobacillary objects"
        else: label="Mixed / pleomorphic or indeterminate objects"
        quality="Usable segmentation" if count>=15 else "Limited segmented objects"
        density=min(1.0,count/500.0)
        # A conservative nearest-neighbour arrangement hint. This is only a
        # suggestion because touching cells can merge into one segmented object.
        pts=np.asarray(centres,dtype=np.float32)
        if len(pts)>250: pts=pts[np.linspace(0,len(pts)-1,250,dtype=int)]
        if len(pts)>=4:
            delta=pts[:,None,:]-pts[None,:,:]
            dist=np.sqrt(np.sum(delta*delta,axis=2)); dist[dist==0]=np.inf
            nn=np.min(dist,axis=1)
            typical_diam=float(np.median(2*np.sqrt(np.asarray(areas)/np.pi)))
            close=float(np.mean(nn<max(typical_diam*2.2,3.0)))
            arrangement_hint="Pairs / small groups may be present" if close>=0.45 else "Mostly separated / single objects" if close<0.20 else "Grouped objects; arrangement uncertain"
        else:
            arrangement_hint="Insufficient objects to estimate arrangement"
    else:
        round_fraction=rod_fraction=oval_fraction=median_aspect=median_circularity=median_eccentricity=density=0.0
        label="Indeterminate — insufficient segmented objects"; quality="Low segmentation yield"
        arrangement_hint="Not assessed"
    # Eight complementary descriptors: round, rod and oval fractions; aspect ratio;
    # circularity; eccentricity; object density; and field contrast.
    vector=np.asarray([round_fraction,rod_fraction,oval_fraction,median_aspect/4.0,
                       median_circularity,median_eccentricity,density,
                       float(np.std(gray))/255.0],dtype=np.float32)
    return {"shape_label":label,"object_count":count,"quality_label":quality,
            "round_fraction":round_fraction,"rod_fraction":rod_fraction,
            "oval_fraction":oval_fraction,"median_aspect":median_aspect,
            "median_circularity":median_circularity,"median_eccentricity":median_eccentricity,
            "vector":vector.tolist(),"mask":mask,"arrangement_hint":arrangement_hint}

def _cloud_manifest_metadata(inventory, s3, bucket):
    """Read the uploaded review CSV and map each image path to its label and modality metadata."""
    manifest=next((r for r in inventory if r["key"].lower().endswith("image_classification_review_labeled.csv") or "classification_review_labeled" in r["key"].lower()),None)
    if not manifest or manifest["size"]>25*1024*1024:
        return {}
    try:
        payload=s3.get_object(Bucket=bucket,Key=manifest["key"])["Body"].read().decode("utf-8-sig",errors="replace")
        reader=csv.DictReader(StringIO(payload))
        if not reader.fieldnames: return {}
        fields={x.lower().strip():x for x in reader.fieldnames}
        path_field=next((fields[x] for x in ("relative_path","image_path","filepath","file_path","path","filename","file","image") if x in fields),None)
        label_field=next((fields[x] for x in ("organism_label","organism","organism_class","class_name","class","label","species") if x in fields),None)
        if not path_field or not label_field: return {}
        meta_fields={}
        for target,aliases in {
            "stain":("stain","staining","stain_type","gram_stain"),
            "modality":("modality","image_type","microscopy_type","technique","method"),
            "dataset":("dataset","source_dataset","source","collection"),
        }.items():
            meta_fields[target]=next((fields[x] for x in aliases if x in fields),None)
        labels={}
        for row in reader:
            raw_path=(row.get(path_field) or "").strip().replace("\\","/").lstrip("./")
            raw_label=(row.get(label_field) or "").strip()
            if not raw_path or not raw_label: continue
            canonical=organism_from_cloud_key(raw_label) or raw_label
            record={"organism":canonical}
            for target,col in meta_fields.items():
                record[target]=(row.get(col) or "").strip() if col else ""
            labels[raw_path.lower()]=record
            labels[Path(raw_path).name.lower()]=record
        return labels
    except Exception:
        return {}

def _cloud_manifest_labels(inventory,s3,bucket):
    """Backward-compatible organism-only view of the review manifest."""
    return {k:v["organism"] for k,v in _cloud_manifest_metadata(inventory,s3,bucket).items()}

@st.cache_data(ttl=3600,show_spinner=False)
def get_cloud_morphology_reference_index():
    """Build a balanced reference index restricted to the six study organisms."""
    cfg=st.secrets["hf_s3"]
    s3=cloud_s3_client()
    inventory=get_cloud_inventory()
    manifest=_cloud_manifest_metadata(inventory,s3,cfg["bucket_name"])
    labelled={}
    for rec in inventory:
        key=rec["key"]
        low=key.lower()
        if not rec["image"] or rec["size"]>8*1024*1024:
            continue
        if any(token in low for token in ("crystal_violet","crystal-violet","crystal violet","crystalviolet","biofilm","confocal","cv_images","cv-images","biovolume")):
            continue
        meta=manifest.get(key.lower()) or manifest.get(Path(key).name.lower()) or {}
        raw_organism=meta.get("organism") or organism_from_cloud_key(key)
        focus_class=morphology_focus_class(raw_organism)
        if not focus_class:
            continue
        modality=(meta.get("modality","")+" "+meta.get("stain","")).lower()
        if any(t in modality for t in ("crystal violet","confocal","biofilm","fluorescence","electron microscopy")):
            continue
        labelled.setdefault(focus_class,[]).append(rec)

    output=[]
    max_per_class=12
    for organism in MORPHOLOGY_FOCUS_ORGANISMS:
        items=sorted(labelled.get(organism,[]),key=lambda x:x["key"])
        if len(items)>max_per_class:
            idx=np.linspace(0,len(items)-1,max_per_class,dtype=int)
            items=[items[int(i)] for i in idx]
        for rec in items:
            try:
                body=s3.get_object(Bucket=cfg["bucket_name"],Key=rec["key"])["Body"].read()
                feat=extract_cell_morphology(body)
                if feat.get("vector") is not None and feat["object_count"]>=5:
                    output.append({"organism":organism,"vector":feat["vector"],"shape_label":feat["shape_label"]})
            except Exception:
                continue
    found_classes=[name for name in MORPHOLOGY_FOCUS_ORGANISMS if labelled.get(name)]
    return output,found_classes

def _morphology_compatible(profile,group,gram,arrangement,observed_shape):
    if group=="Bacterium" and profile["group"]!="Bacterium": return False
    if group=="Fungus / yeast" and profile["group"]!="Fungus / yeast": return False
    # Gram reaction filters bacterial candidates only. Yeasts such as Candida
    # can retain Gram stain and must be handled as a separate fungal group.
    if profile["group"]=="Bacterium" and gram in ("Gram-positive","Gram-negative","Acid-fast / special stain") and profile["gram"]!=gram: return False
    if gram=="Not a Gram stain" and profile["group"]=="Bacterium": return False
    # Use the uploaded image's measured shape as a filter, but keep mixed/poor fields open.
    if group!="Fungus / yeast":
        pshape=profile.get("shape","")
        if "Cocci" in observed_shape and pshape not in ("cocci",): return False
        if "Bacilli" in observed_shape and pshape not in ("bacilli","coccobacilli","curved bacilli"): return False
        if "round-cell" in observed_shape and pshape not in ("cocci",): return False
    if arrangement!="Not specified":
        p=profile["arrangement"].lower()
        a=arrangement.lower()
        aliases={"pairs / diplococci":"pairs / diplococci","single cells":"single cells","clusters":"clusters","chains":"chains","tetrads / packets":"tetrads / packets","budding yeast":"budding yeast","pseudohyphae":"pseudohyphae","hyphae":"hyphae"}
        target=aliases.get(a,a)
        if target in ("pairs / diplococci","single cells","clusters","chains","tetrads / packets") and p not in (target,"variable"):
            # Pairs and short chains can overlap in several coccal genera.
            if not (target=="chains" and p=="pairs / diplococci") and not (target=="pairs / diplococci" and p=="chains"):
                return False
        if target in ("budding yeast","pseudohyphae","hyphae") and profile["group"]!="Fungus / yeast": return False
    return True

def compare_morphology_to_cloud(upload_bytes,group,gram,arrangement):
    try:
        refs,cloud_classes=get_cloud_morphology_reference_index()
    except Exception as exc:
        return {"error":f"Could not read the private cloud reference index ({type(exc).__name__}). Check the storage connection and try again.","class_count":0,"reference_class_count":0,"reference_image_count":0,"candidates":[],"candidate_names":[],"unprofiled_classes":[],"warnings":[]}
    query=extract_cell_morphology(upload_bytes)
    if query["vector"] is None:
        return {"error":"OpenCV is unavailable, so morphology comparison cannot run. Add opencv-python-headless to requirements.txt.","class_count":len(cloud_classes),"reference_class_count":0,"reference_image_count":0,"candidates":[],"candidate_names":[],"unprofiled_classes":[],"warnings":[]}
    if query["object_count"]<5:
        return {"error":"The uploaded image did not produce enough separable objects for a meaningful morphology comparison. Try a sharper, higher-contrast field.","class_count":len(cloud_classes),"reference_class_count":len({r['organism'] for r in refs}),"reference_image_count":len(refs),"candidates":[],"candidate_names":[],"unprofiled_classes":[],"warnings":[]}
    q=np.asarray(query["vector"],dtype=np.float32)
    grouped={}
    for ref in refs:
        grouped.setdefault(ref["organism"],[]).append(np.asarray(ref["vector"],dtype=np.float32))
    candidates=[]
    unprofiled=[]
    for name in cloud_classes:
        profile_name=MORPHOLOGY_CLASS_PROFILE.get(name)
        profile=ORGANISM_PROFILES.get(profile_name) if profile_name else None
        if not profile:
            unprofiled.append(name); continue
        if not _morphology_compatible(profile,group,gram,arrangement,query["shape_label"]):
            continue
        if name not in grouped:
            continue
        distances=[float(np.linalg.norm(q-v)) for v in grouped[name]]
        distance=float(np.median(distances))
        candidates.append({"name":name,"distance":distance,"focus":True,"fit":"Closer morphology alignment" if distance<=0.35 else "Partial morphology alignment" if distance<=0.70 else "Weak morphology alignment","morphology":profile["morphology"],"gram":profile["gram"],"arrangement":profile["arrangement"],"reason":f"This is one of the six permitted study classes and is compatible with the selected stain and morphology filters. Its reference morphology profile was compared with the uploaded image ({len(grouped[name])} reference images).","information":profile["information"]})
    candidates.sort(key=lambda x:x["distance"])
    # Do not show raw numeric similarity or pretend it is a probability.
    candidates=candidates[:8]
    return {"class_count":len(cloud_classes),"reference_class_count":len(grouped),"reference_image_count":len(refs),"candidates":candidates,"candidate_names":[x["name"] for x in candidates],"unprofiled_classes":unprofiled,"warnings":["The morphology profile is based on automated segmentation of image objects. Dense fields, debris, stain precipitate and low resolution can distort the measurements.","Cloud folders without a recognised organism label are not silently assigned to an organism. Review the cloud folder labels if classes are missing."]}

def _normalise_path_text(value):
    return " ".join(str(value).lower().replace("_", " ").replace("-", " ").replace(".", " ").split())

def organism_from_cloud_key(key):
    text = _normalise_path_text(key)
    # Prefer longer exact aliases to avoid matching a genus before a species.
    for alias in sorted(_ORGANISM_ALIASES, key=len, reverse=True):
        if alias in text:
            return _ORGANISM_ALIASES[alias]
    return None

def cloud_s3_client():
    """S3-compatible connection to the already configured private Hugging Face bucket."""
    return _hf_storage_client()

@st.cache_data(ttl=600, show_spinner=False)
def get_cloud_inventory():
    """Read object metadata only; never downloads the full 24 GB dataset."""
    cfg = st.secrets["hf_s3"]
    s3 = cloud_s3_client()
    records = []
    paginator = s3.get_paginator("list_objects_v2")
    for pg in paginator.paginate(Bucket=cfg["bucket_name"]):
        for obj in pg.get("Contents", []):
            key = obj.get("Key", "")
            records.append({"key": key, "size": int(obj.get("Size", 0)),
                            "image": key.lower().endswith(IMAGE_EXTENSIONS)})
    return records

def _image_feature_vector(image_bytes, task):
    with Image.open(BytesIO(image_bytes)) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((192, 192))
        arr = np.asarray(im)
    if arr.size == 0:
        return None
    if task == "crystal_violet":
        hsv = np.asarray(Image.fromarray(arr).convert("HSV"), dtype=np.float32)
        hue, sat, val = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
        purple = (hue >= 155) & (hue <= 250) & (sat >= 35)
        gray = np.asarray(Image.fromarray(arr).convert("L"), dtype=np.float32)
        return np.array([purple.mean(), hue[purple].mean()/255 if purple.any() else 0,
                         sat[purple].mean()/255 if purple.any() else 0,
                         val[purple].mean()/255 if purple.any() else 0,
                         gray.mean()/255, gray.std()/255], dtype=np.float32)
    # Colour and texture descriptors for microscopy; not a trained classifier.
    feats=[]
    for ch in range(3):
        hist,_=np.histogram(arr[:,:,ch], bins=8, range=(0,256), density=True)
        feats.extend(hist.tolist())
    gray=np.asarray(Image.fromarray(arr).convert("L"), dtype=np.uint8)
    gh,_=np.histogram(gray, bins=16, range=(0,256), density=True)
    feats.extend(gh.tolist())
    gx=np.diff(gray.astype(np.float32), axis=1)
    gy=np.diff(gray.astype(np.float32), axis=0)
    feats.extend([float(np.mean(np.abs(gx)))/255, float(np.mean(np.abs(gy)))/255,
                  float(np.std(gray))/255])
    return np.asarray(feats, dtype=np.float32)

@st.cache_data(ttl=3600, show_spinner=False)
def get_cloud_reference_features(task):
    """Build a bounded image-reference index; never treat confocal images as Crystal Violet."""
    cfg=st.secrets["hf_s3"]
    s3=cloud_s3_client()
    inventory=get_cloud_inventory()
    manifest=_cloud_manifest_metadata(inventory,s3,cfg["bucket_name"])
    images=[r for r in inventory if r["image"] and r["size"] <= 12*1024*1024]
    if task == "crystal_violet":
        candidates=[]
        for rec in images:
            low=rec["key"].lower()
            meta=manifest.get(low) or manifest.get(Path(rec["key"]).name.lower()) or {}
            metadata_text=" ".join(meta.get(k,"") for k in ("stain","modality","dataset")).lower()
            explicit_path=any(t in low for t in ("crystal_violet", "crystal-violet", "crystal violet", "crystalviolet", "cv_images", "cv images", "cv-stain", "cv_stain"))
            explicit_meta=any(t in metadata_text for t in ("crystal violet", "crystal-violet", "crystal_violet", "cv stain", "cv-stain"))
            # Biofilm/confocal data is not a Crystal Violet reference unless its metadata explicitly says CV stain.
            if (explicit_path or explicit_meta) and not ("confocal" in low or "biovolume" in low or "fluorescence" in metadata_text):
                candidates.append(rec)
    else:
        candidates=[r for r in images if any(t in r["key"].lower() for t in ("bacteria", "bacter", "candida", "microscopy", "gram", "dibas", "pbc", "clinical"))]
    # Sample across the full eligible set rather than taking a narrow prefix.
    if len(candidates)>36:
        idx=np.linspace(0,len(candidates)-1,36,dtype=int)
        candidates=[candidates[int(i)] for i in idx]
    output=[]
    for rec in candidates:
        try:
            body=s3.get_object(Bucket=cfg["bucket_name"], Key=rec["key"])["Body"].read()
            vec=_image_feature_vector(body, task)
            if vec is not None:
                output.append({"key":rec["key"], "features":vec.tolist(),
                               "organism":organism_from_cloud_key(rec["key"])})
        except Exception:
            continue
    return output

def compare_with_cloud_image(upload_bytes, task):
    refs=get_cloud_reference_features(task)
    query=_image_feature_vector(upload_bytes, task)
    if query is None or not refs:
        return []
    scored=[]
    for ref in refs:
        vec=np.asarray(ref["features"], dtype=np.float32)
        if vec.shape != query.shape:
            continue
        denom=float(np.linalg.norm(query)*np.linalg.norm(vec))
        similarity=float(np.dot(query,vec)/denom) if denom else 0.0
        scored.append({"organism":ref.get("organism"), "similarity":max(0.0,min(1.0,similarity)), "key":ref["key"], "features":vec.tolist()})
    return sorted(scored,key=lambda x:x["similarity"],reverse=True)


def infer_biofilm_pattern(coverage, component_count=None, component_fraction=None):
    if coverage < 8:
        return "Sparse / weakly distributed staining", "Low stained-area coverage in the selected ROI"
    if coverage < 25:
        return "Patchy / early-coverage pattern", "Stained regions occupy a limited portion of the selected ROI"
    if coverage < 55:
        if component_count is not None and component_count >= 8:
            return "Clustered / heterogeneous pattern", "Multiple separated stained regions are present"
        return "Intermediate / patchy biofilm-associated staining", "Moderate stained-area coverage"
    if component_fraction is not None and component_fraction < 0.35:
        return "Dense / relatively continuous staining", "High coverage with comparatively connected stained regions"
    return "Dense / extensive staining", "High stained-area coverage in the selected ROI"


# -------------------- NAVIGATION --------------------
logo_path = APP_DIR / "assets" / "microscope360_logo.jpg"
if logo_path.exists():
    st.sidebar.image(str(logo_path), use_container_width=True)
st.sidebar.title("🔬 MICRO-SCOPE360")
st.sidebar.caption("Integrated Microbiology · AI · Research · Learning")
st.sidebar.selectbox("🌐 Language / Язык / Тіл", list(_LANGUAGE_NAMES), key="microscope360_language")
page = st.sidebar.radio("Navigate", [
    "Home", "Research Sample Identification", "Image Upload", "Image Library",
    "Crystal Violet Analysis", "Antibiotic–Biofilm Evidence", "Biofilm Transport Simulation", "Microscopy & Morphology",
    "Organism Database", "Treatment Database", "Research Results",
    "AI Laboratory", "Data Management",
    "Virtual Laboratory", "Assessment Lab", "MICRO-SCOPE AI Assistant",
    "About the Project"
])
st.sidebar.divider()
_db_state_sidebar = hf_database_status()
if _db_state_sidebar.get("ok"):
    st.sidebar.caption(f"☁️ Research database: {_db_state_sidebar.get('mode','Hugging Face ready')}")
else:
    st.sidebar.warning("Research database cloud backup needs attention. Open Data Management.")
st.sidebar.caption("AI predictions are experimental and depend on labelled training images.")

# -------------------- HOME --------------------
if page == "Home":
    st.title("🔬 MICRO-SCOPE360")
    if logo_path.exists():
        st.image(str(logo_path), use_container_width=True)
    st.subheader("Microbiology · Biofilm Research · Microscopy & Morphology")
    st.write("An integrated microbiology research workspace for biofilm image analysis, microscopy interpretation, treatment comparisons and virtual laboratory learning.")

    st.subheader("Cloud research dataset")
    try:
        cloud_objects = get_cloud_inventory()
        image_objects = [x for x in cloud_objects if x["image"]]
        total_bytes = sum(x["size"] for x in cloud_objects)
        detected = {}
        # Resolve labels from the uploaded classification manifest first, then object paths.
        manifest_labels = _cloud_manifest_labels(cloud_objects, cloud_s3_client(), st.secrets["hf_s3"]["bucket_name"])
        resolved_labels={}
        for obj in image_objects:
            org = manifest_labels.get(obj["key"].lower()) or manifest_labels.get(Path(obj["key"]).name.lower()) or organism_from_cloud_key(obj["key"])
            resolved_labels[obj["key"]]=org
            if org:
                detected[org] = detected.get(org, 0) + 1
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Cloud files", f"{len(cloud_objects):,}")
        c2.metric("Cloud images", f"{len(image_objects):,}")
        c3.metric("Cloud storage", f"{total_bytes/1_000_000_000:.2f} GB")
        c4.metric("Organism labels found", f"{len(detected):,}")
        st.caption("Live inventory from the private Hugging Face bucket. Counts are read from cloud object paths; no AI model training is implied.")
        st.markdown("**Main research organisms · 3**")
        cols=st.columns(3)
        for col, org in zip(cols, MAIN_ORGANISMS):
            count=detected.get(org)
            col.metric(org, f"{count:,} cloud images" if count else "Species label not found in path")
        additional={k:v for k,v in detected.items() if k not in MAIN_ORGANISMS}
        st.markdown("**Additional labelled organism classes in cloud storage**")
        if additional:
            add_df=pd.DataFrame([{"Organism":k,"Cloud images":v} for k,v in sorted(additional.items(), key=lambda z:z[0].lower())])
            st.dataframe(add_df, use_container_width=True, hide_index=True)
        else:
            st.info("No additional species names could be reliably read from the current cloud object paths. The bucket contents are present; some source folders may be dataset names rather than organism labels.")
        unlabelled=sum(1 for x in image_objects if not resolved_labels.get(x["key"]))
        st.caption(f"Images without a resolved organism label in either the classification manifest or object path: {unlabelled:,}. These remain unclassified; they are not silently assigned to an organism.")
        if "Candida spp." in detected and "Candida albicans" in detected:
            st.caption("Candida spp. is retained as a genus-level class and Candida albicans as a species-level class; they are shown separately and are not merged or double-counted.")
    except Exception as exc:
        st.error("Could not read the cloud dataset inventory. Check the Hugging Face S3 credentials in Streamlit Secrets.")
        st.caption(f"Cloud inventory error: {type(exc).__name__}: {exc}")

    st.divider()
    st.subheader("Your research records")
    a=rows("SELECT COUNT(*) AS n FROM samples")[0]["n"]
    b=rows("SELECT COUNT(*) AS n FROM analyses")[0]["n"]
    c=rows("SELECT COUNT(*) AS n FROM microscopy")[0]["n"]
    d=rows("SELECT COUNT(*) AS n FROM treatments")[0]["n"]
    x1,x2,x3,x4=st.columns(4)
    x1.metric("Registered experimental samples",a)
    x2.metric("Saved Crystal Violet analyses",b)
    x3.metric("Microscopy observations",c)
    x4.metric("Treatment records",d)
    st.caption("These are your own saved research records in the app database. They are separate from the cloud reference dataset shown above.")
    st.subheader("Research workflow")
    st.markdown("1. Upload a Crystal Violet image and define the ROI with sliders.\n2. Review the automatic binary mask, biofilm coverage and cloud-reference pattern comparison.\n3. Upload a microscopy image to review morphology and likely organism candidates.\n4. Save observations against a sample and compare experimental treatment groups.")

# -------------------- SAMPLE REGISTRY --------------------
elif page == "Research Sample Identification":
    st.title("Research Sample Identification")
    st.write("Register one record for each sample or independent replicate.")
    with st.form("sample_create_form", clear_on_submit=True):
        l,r = st.columns(2)
        with l:
            sid = st.text_input("Sample ID *", placeholder="SA-CV-001")
            exp = st.text_input("Experiment / study ID")
            sdate = st.date_input("Sample or analysis date", value=date.today())
            org = st.selectbox("Organism", ORGANISMS)
            strain = st.text_input("Strain / isolate")
        with r:
            rep = st.text_input("Replicate number")
            group = st.selectbox("Treatment group", GROUPS)
            tdetails = st.text_input("Treatment name / details")
            itype = st.selectbox("Primary image type", IMAGE_TYPES)
            note = st.text_area("Notes")
        save = st.form_submit_button("Register sample", type="primary")
    if save:
        if not sid.strip():
            st.error("Sample ID is required.")
        else:
            try:
                execute("""INSERT INTO samples (sample_id,experiment_id,sample_date,organism,strain,replicate,treatment_group,treatment_details,image_type,notes) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (sid.strip(),exp.strip(),str(sdate),org,strain.strip(),rep.strip(),group,tdetails.strip(),itype,note.strip()))
                st.success("Sample registered.")
            except sqlite3.IntegrityError:
                st.error("That Sample ID already exists. Use a unique ID.")
    st.subheader("Sample register")
    search = st.text_input("Search samples by ID, experiment, organism or treatment")
    sdf = df_query("SELECT sample_id AS 'Sample ID', experiment_id AS 'Experiment ID', sample_date AS Date, organism AS Organism, strain AS Strain, replicate AS Replicate, treatment_group AS 'Treatment group', treatment_details AS 'Treatment details', image_type AS 'Image type', notes AS Notes FROM samples ORDER BY id DESC")
    if search:
        if not sdf.empty:
            sdf = sdf[sdf.astype(str).apply(lambda col: col.str.contains(search,case=False,na=False)).any(axis=1)]
    if sdf.empty:
        st.info("No matching samples.")
    else:
        st.dataframe(sdf,use_container_width=True,hide_index=True)
        st.download_button("Download sample register CSV",csv_download(sdf),"BIOFILM360PZ_sample_register.csv","text/csv")
    st.subheader("Edit or delete a sample")
    all_sids = [x["sample_id"] for x in rows("SELECT sample_id FROM samples ORDER BY sample_id")]
    if all_sids:
        chosen = st.selectbox("Choose Sample ID",all_sids,key="edit_sample_choice")
        current = rows("SELECT * FROM samples WHERE sample_id=?",(chosen,))[0]
        with st.form("sample_edit_form"):
            e1,e2 = st.columns(2)
            with e1:
                eexp = st.text_input("Experiment ID",current["experiment_id"] or "")
                eorg = st.selectbox("Organism",ORGANISMS,index=ORGANISMS.index(current["organism"]) if current["organism"] in ORGANISMS else 0)
                estrain = st.text_input("Strain / isolate",current["strain"] or "")
                erep = st.text_input("Replicate",current["replicate"] or "")
            with e2:
                eg = st.selectbox("Treatment group",GROUPS,index=GROUPS.index(current["treatment_group"]) if current["treatment_group"] in GROUPS else 0)
                etd = st.text_input("Treatment details",current["treatment_details"] or "")
                eit = st.selectbox("Image type",IMAGE_TYPES,index=IMAGE_TYPES.index(current["image_type"]) if current["image_type"] in IMAGE_TYPES else 0)
                enote = st.text_area("Notes",current["notes"] or "")
            update = st.form_submit_button("Update sample")
        if update:
            execute("""UPDATE samples SET experiment_id=?,organism=?,strain=?,replicate=?,treatment_group=?,treatment_details=?,image_type=?,notes=? WHERE sample_id=?""",
            (eexp,eorg,estrain,erep,eg,etd,eit,enote,chosen))
            st.success("Sample updated.")
        if st.button("Delete selected sample and linked analysis records",type="secondary"):
            execute("DELETE FROM analyses WHERE sample_id=?",(chosen,))
            execute("DELETE FROM microscopy WHERE sample_id=?",(chosen,))
            execute("DELETE FROM samples WHERE sample_id=?",(chosen,))
            st.success("Sample and its linked records deleted. Refresh the page.")

# -------------------- GENERAL IMAGE UPLOAD --------------------
elif page == "Image Upload":
    st.title("Image Upload & Inspection")
    st.write("Upload research images, inspect their metadata and associate them with a registered sample.")
    kind = st.selectbox("Image type",IMAGE_TYPES,key="upload_kind")
    sids = sample_options()
    linked = st.selectbox("Link to sample",sids,key="upload_sample")
    files = st.file_uploader("Choose image file(s)",type=["jpg","jpeg","png","tif","tiff"],accept_multiple_files=True,key="general_images")
    if files:
        for f in files:
            try:
                im = ImageOps.exif_transpose(Image.open(f))
                st.image(im,caption=f.name,use_container_width=True)
                st.write({"Filename":f.name,"Format":im.format or f.name.split(".")[-1].upper(),"Mode":im.mode,
                          "Width":f"{im.width:,} px","Height":f"{im.height:,} px",
                          "Total pixels":f"{im.width*im.height:,}","File size":f"{len(f.getvalue()):,} bytes",
                          "Image type":kind,"Sample ID":linked})
            except Exception as ex:
                st.error(f"Could not read {f.name}: {ex}")
    if files and st.button("Save uploaded image(s) to Image Library", type="primary"):
        saved_count = 0
        for f in files:
            try:
                im = ImageOps.exif_transpose(Image.open(BytesIO(f.getvalue())))
                execute("INSERT INTO image_library(filename,image_type,sample_id,notes,width,height,image_blob) VALUES(?,?,?,?,?,?,?)",
                        (f.name,kind,None if linked=="Not linked" else linked,"",im.width,im.height,f.getvalue()))
                saved_count += 1
            except Exception as ex:
                st.warning(f"Could not save {f.name}: {ex}")
        st.success(f"Saved {saved_count} image(s) to the permanent-in-app Image Library.")
    st.caption("Images are stored in the app's SQLite database. Download regular backups; Streamlit Community Cloud local storage is not a guaranteed archival store.")

# -------------------- CRYSTAL VIOLET --------------------
elif page == "Crystal Violet Analysis":
    st.title("Crystal Violet · Biofilm Image Analysis")
    st.write("Select the region of interest, review the automatic binary mask and magenta overlay, measure stained-area coverage, compare with your private cloud references and save the result to your research records.")
    st.warning("Crystal Violet estimates attached stained biomass-associated material. It does not distinguish living from dead cells, measure viable counts or directly determine biofilm thickness.")
    f=st.file_uploader("Upload Crystal Violet-stained image", type=["jpg","jpeg","png","tif","tiff"], key="cv_file_updated")
    if f:
        try:
            raw=f.getvalue()
            original=ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert("RGB")
            W,H=original.size
            rgb=np.asarray(original)
            hsv=np.asarray(original.convert("HSV"))
            h,sat,val=hsv[:,:,0],hsv[:,:,1],hsv[:,:,2]
            st.subheader("1 · Image and ROI selection")
            st.image(original, caption=f"{f.name} · {W:,} × {H:,} px", use_container_width=True)
            xcol,ycol=st.columns(2)
            with xcol:
                left,right=st.slider("Horizontal ROI boundaries (%)",0,100,(0,100),key="cv_roi_x_updated")
            with ycol:
                top,bottom=st.slider("Vertical ROI boundaries (%)",0,100,(0,100),key="cv_roi_y_updated")
            if right<=left or bottom<=top:
                st.error("Set right greater than left and bottom greater than top.")
                st.stop()
            x1,x2=int(W*left/100),max(int(W*right/100),1)
            y1,y2=int(H*top/100),max(int(H*bottom/100),1)
            roi=np.zeros((H,W),dtype=bool); roi[y1:y2,x1:x2]=True

            # Show the selected crop immediately beneath the uploaded image and ROI controls.
            st.markdown("**Selected ROI preview**")
            st.image(original.crop((x1,y1,x2,y2)),caption="This is the exact region that will be analysed",use_container_width=True)

            # Fast two-tap calibration: tap the two ends of a scale bar on the image.
            st.subheader("2 · Image calibration")
            with st.expander("Calibrate this image for physical area measurements", expanded=False):
                st.write("For a calibrated area in mm², use a scale bar or known reference visible in this same photograph. Tap its two endpoints; no coordinate sliders are needed.")
                use_calibration=st.checkbox("Calibrate this image",value=False,key="cv_calibration_enabled")
                um_per_pixel=None
                if use_calibration:
                    known_distance_um=st.number_input("Known distance between the endpoints (µm)",min_value=0.001,max_value=1000000.0,value=100.0,step=1.0,key="cv_known_distance_um")
                    if st.session_state.get("cv_cal_points_image") != (f.name, W, H):
                        st.session_state.cv_cal_points=[]
                        st.session_state.cv_cal_points_image=(f.name,W,H)
                    if "cv_cal_points" not in st.session_state:
                        st.session_state.cv_cal_points=[]
                    points=st.session_state.cv_cal_points
                    if len(points)<2:
                        st.caption("Tap the first endpoint, then tap the second endpoint directly on the image below.")
                    try:
                        from streamlit_image_coordinates import streamlit_image_coordinates
                        display_w=min(850,W)
                        display_h=max(1,int(H*display_w/W))
                        click_image=original.resize((display_w,display_h))
                        click=streamlit_image_coordinates(click_image,key=f"cv_cal_click_{len(points)}_{len(points) and points[-1][0]}",width=display_w)
                        if click is not None and len(points)<2:
                            new_point=(int(round(click["x"]*W/display_w)),int(round(click["y"]*H/display_h)))
                            if not points or new_point != points[-1]:
                                st.session_state.cv_cal_points=points+[new_point]
                                st.rerun()
                    except ImportError:
                        st.error("Tap-to-calibrate component is missing. Add streamlit-image-coordinates to requirements.txt and redeploy.")
                    points=st.session_state.get("cv_cal_points",[])
                    if points:
                        st.caption(f"Point 1 selected: X={points[0][0]} px, Y={points[0][1]} px" + (f" · Point 2 selected: X={points[1][0]} px, Y={points[1][1]} px" if len(points)>1 else ""))
                    if len(points)==2:
                        cal_x1,cal_y1=points[0]
                        cal_x2,cal_y2=points[1]
                        pixel_distance=float(np.hypot(cal_x2-cal_x1,cal_y2-cal_y1))
                        if pixel_distance<=0:
                            st.error("Choose two different points.")
                        else:
                            um_per_pixel=float(known_distance_um)/pixel_distance
                            from PIL import ImageDraw
                            preview=original.copy(); draw=ImageDraw.Draw(preview)
                            draw.line((cal_x1,cal_y1,cal_x2,cal_y2),fill=(255,0,255),width=max(3,W//350))
                            r=max(6,W//180)
                            for px,py in points:
                                draw.ellipse((px-r,py-r,px+r,py+r),fill=(255,255,0),outline=(0,0,0),width=2)
                            st.image(preview,caption="Check that the magenta line spans the reference distance",use_container_width=True)
                            st.success(f"Scale: {um_per_pixel:.6g} µm/pixel")
                            st.caption("This calibration applies only to this photograph and its current crop/scale. Recalibrate if camera distance, zoom or cropping changes.")
                    if st.button("Reset calibration points",key="cv_cal_reset_points"):
                        st.session_state.cv_cal_points=[]
                        st.rerun()
                else:
                    st.info("Without calibration, coverage (%) and pixel-based measurements remain available; physical areas will not be reported.")

            st.subheader("3 · Automatic Crystal Violet segmentation")
            st.caption("Adjust the violet-stain detection and cleanup. The bright magenta overlay is retained for visual verification.")
            t1,t2,t3,t4=st.columns(4)
            with t1: hue_low=st.slider("Violet colour lower threshold",0,255,150,key="cv_hue_low")
            with t2: hue_high=st.slider("Violet colour upper threshold",0,255,245,key="cv_hue_high")
            with t3: sat_min=st.slider("Minimum colour saturation",0,255,32,key="cv_sat_min")
            with t4: val_max=st.slider("Maximum brightness threshold",0,255,252,key="cv_val_max")
            if hue_high < hue_low:
                st.warning("The upper violet-colour threshold must be at least the lower threshold.")
                st.stop()
            clean1,clean2=st.columns(2)
            with clean1: open_iterations=st.slider("Remove isolated noise",0,3,1,key="cv_open_iterations")
            with clean2: close_iterations=st.slider("Join small gaps",0,4,2,key="cv_close_iterations")
            raw_mask=(h>=hue_low)&(h<=hue_high)&(sat>=sat_min)&(val<=val_max)&roi
            mask_arr=(raw_mask.astype(np.uint8)*255)
            if OPENCV_AVAILABLE:
                kernel=np.ones((3,3),np.uint8)
                if open_iterations:
                    mask_arr=cv2.morphologyEx(mask_arr,cv2.MORPH_OPEN,kernel,iterations=int(open_iterations))
                if close_iterations:
                    mask_arr=cv2.morphologyEx(mask_arr,cv2.MORPH_CLOSE,kernel,iterations=int(close_iterations))
            detected=mask_arr>0
            bw_mask=np.where(detected,0,255).astype(np.uint8)
            overlay=rgb.copy()
            overlay[detected]=(255,35,170)
            roi_pixels=int(roi.sum()); stained_pixels=int(detected.sum())
            coverage=100.0*stained_pixels/roi_pixels if roi_pixels else 0.0
            gray=np.asarray(original.convert("L"))[detected]
            mean_gray=float(gray.mean()) if gray.size else 0.0
            normalized_brightness=(mean_gray/255.0) if gray.size else 0.0
            component_count=None; largest_fraction=None
            if OPENCV_AVAILABLE and stained_pixels:
                nlab,lab,stats,_=cv2.connectedComponentsWithStats(detected.astype(np.uint8),connectivity=8)
                areas=[int(stats[i,cv2.CC_STAT_AREA]) for i in range(1,nlab) if int(stats[i,cv2.CC_STAT_AREA])>=8]
                component_count=len(areas)
                largest_fraction=(max(areas)/stained_pixels) if areas else 0.0
            pattern,pattern_basis=infer_biofilm_pattern(coverage,component_count,largest_fraction)

            st.subheader("4 · Automatic mask and visual quality check")
            b,c=st.columns(2)
            b.image(Image.fromarray(bw_mask,mode="L"),caption="Binary mask · black = detected stain",use_container_width=True)
            c.image(Image.fromarray(overlay),caption="Overlay · magenta = detected stain",use_container_width=True)

            st.subheader("5 · Core biofilm measurements")
            m1,m2,m3,m4=st.columns(4)
            m1.metric("Stained-area coverage",f"{coverage:.2f}%")
            m2.metric("Stained area",f"{stained_pixels:,} px")
            m3.metric("ROI area",f"{roi_pixels:,} px")
            m4.metric("Mean stained intensity",f"{mean_gray:.1f}/255")
            if um_per_pixel is not None:
                px_to_mm=float(um_per_pixel)/1000.0
                stained_area_mm2=stained_pixels*(px_to_mm**2)
                roi_area_mm2=roi_pixels*(px_to_mm**2)
                st.markdown("**Calibrated physical measurements**")
                p1,p2,p3=st.columns(3)
                p1.metric("Detected stained area",f"{stained_area_mm2:.6g} mm²")
                p2.metric("Selected specimen area",f"{roi_area_mm2:.6g} mm²")
                p3.metric("Image scale",f"{um_per_pixel:.5g} µm/pixel")
            else:
                stained_area_mm2=None; roi_area_mm2=None
                st.info("Physical area: not calibrated. Use the calibration tool above to calculate stained and specimen area in mm².")
            st.markdown(f"**Detected biofilm-associated staining pattern: {pattern}**")
            st.write(pattern_basis)
            st.caption("Pattern labels are descriptive image-derived categories based on stained-area coverage and connected regions; they are not validated biofilm architecture or thickness classifications.")
            measurements=pd.DataFrame([
                ("Image width",W,"pixels","Number of pixels across the photograph."),
                ("Image height",H,"pixels","Number of pixels from top to bottom of the photograph."),
                ("ROI area",roi_pixels,"pixels","Total pixels inside the selected region of interest; this is the area used as the analysis denominator."),
                ("Detected stained area",stained_pixels,"pixels","Pixels classified by the colour threshold and cleanup settings as Crystal Violet-associated stain."),
                ("Background area within ROI",max(0,roi_pixels-stained_pixels),"pixels","Pixels inside the ROI that were not classified as stained."),
                ("Stained-area coverage",round(coverage,3),"%","Percentage of the selected ROI classified as stained; useful for comparing staining coverage between consistently photographed samples."),
                ("Mean stained grayscale intensity",round(mean_gray,3),"0–255","Average grayscale brightness of detected stained pixels; lower values are darker. It is an image intensity, not a direct biomass or viability measurement."),
                ("Normalized stained-region brightness",round(normalized_brightness,4),"dimensionless (0–1)","Mean grayscale brightness divided by 255, allowing the intensity scale to be read from 0 (black) to 1 (white)."),
                ("Detected connected regions",component_count if component_count is not None else "OpenCV unavailable","count","Number of separate connected stained areas detected after image cleanup; small regions below the noise cutoff are excluded."),
                ("Pattern category",pattern,"descriptive","A descriptive grouping based on coverage and connected-region features; it is not a validated biofilm architecture or thickness classification.")],columns=["Measurement","Value","Unit","What this data means"])
            if um_per_pixel is not None:
                measurements.loc[len(measurements)]=["Image scale",round(um_per_pixel,6),"µm/pixel","Physical length represented by one image pixel; calculated from the two selected reference points and the entered known distance."]
                measurements.loc[len(measurements)]=["Detected stained area",round(stained_area_mm2,8),"mm²","Estimated physical area of pixels classified as stained, using the image calibration."]
                measurements.loc[len(measurements)]=["ROI physical area",round(roi_area_mm2,8),"mm²","Estimated physical area covered by the selected ROI, using the image calibration."]
            st.dataframe(measurements,use_container_width=True,hide_index=True)

            st.subheader("6 · Private cloud reference comparison")
            st.caption("The app compares the uploaded image with cloud references explicitly identified as Crystal Violet-stained. This is a non-AI visual comparison, not a trained model or validated biofilm classification.")
            if st.button("Compare with cloud biofilm references",type="primary",key="cv_cloud_compare_updated"):
                with st.spinner("Comparing with selected cloud reference images…"):
                    matches=compare_with_cloud_image(image_bytes(original.crop((x1,y1,x2,y2))),"crystal_violet")
                if matches:
                    top=matches[:12]
                    mean_similarity=float(np.mean([x["similarity"] for x in top]))*100
                    st.metric("Mean similarity of closest cloud references",f"{mean_similarity:.1f}%")
                    ref_coverages=[float(np.asarray(item.get("features",[0]))[0])*100 for item in top if item.get("features")]
                    if ref_coverages:
                        ref_pattern_counts={}
                        for ref_cov in ref_coverages:
                            ref_pattern,_=infer_biofilm_pattern(ref_cov)
                            ref_pattern_counts[ref_pattern]=ref_pattern_counts.get(ref_pattern,0)+1
                        common_pattern=max(ref_pattern_counts.items(),key=lambda z:z[1])[0]
                        st.markdown(f"**Your image pattern:** {pattern}")
                        st.markdown(f"**Most frequent pattern among closest cloud references:** {common_pattern}")
                        st.write(f"Closest reference images show an average violet-stained pixel fraction of {np.mean(ref_coverages):.1f}%. Your image's own measured coverage is {coverage:.1f}%. These are descriptive image comparisons, not a validated biofilm classification.")
                    else:
                        st.markdown(f"**Your image pattern:** {pattern}")
                    st.caption(f"Reference images compared: {len(matches)} · Matched filenames are not displayed.")
                else:
                    st.warning("No cloud images are currently identifiable as Crystal Violet-stained references. Confocal and other biofilm microscopy images are not treated as equivalent Crystal Violet references.")

            st.subheader("7 · Save research result")
            sid=st.selectbox("Link to research sample",sample_options(),key="cv_sample_link_updated")
            note=st.text_input("Research notes (optional)",key="cv_notes_updated")
            if st.button("Save Crystal Violet analysis",key="cv_save_updated"):
                sample=rows("SELECT organism,treatment_group FROM samples WHERE sample_id=?",(sid,))[0] if sid!="Not linked" else {}
                digest=hashlib.sha256(raw).hexdigest()
                execute("""INSERT INTO analyses (sample_id,filename,image_hash,analysis_date,organism,treatment_group,roi_label,image_width,image_height,roi_pixels,stained_pixels,background_pixels,coverage,hue_low,hue_high,min_saturation,max_value,mean_gray,um_per_pixel,roi_area_um2,stained_area_um2,notes,original_blob,mask_blob,overlay_blob) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (None if sid=="Not linked" else sid,f.name,digest,str(date.today()),sample.get("organism","Not specified"),sample.get("treatment_group","Unassigned"),f"Slider ROI x={left}-{right}%, y={top}-{bottom}%",W,H,roi_pixels,stained_pixels,roi_pixels-stained_pixels,coverage,hue_low,hue_high,sat_min,val_max,mean_gray,float(um_per_pixel) if um_per_pixel is not None else None,(roi_area_mm2*1e6) if roi_area_mm2 is not None else None,(stained_area_mm2*1e6) if stained_area_mm2 is not None else None,note,raw,image_bytes(Image.fromarray(bw_mask,mode="L")),image_bytes(Image.fromarray(overlay))))
                st.success("Crystal Violet analysis saved to Research Results.")
            st.download_button("Download measurements CSV",csv_download(measurements),"MICROSCOPE360_CV_measurements.csv","text/csv")
            st.download_button("Download black-and-white mask",image_bytes(Image.fromarray(bw_mask,mode="L")),"MICROSCOPE360_CV_mask.png","image/png")
            st.download_button("Download magenta overlay",image_bytes(Image.fromarray(overlay)),"MICROSCOPE360_CV_magenta_overlay.png","image/png")
        except Exception as exc:
            st.error(f"Crystal Violet analysis failed: {type(exc).__name__}: {exc}")


# -------------------- CURATED ANTIBIOTIC–BIOFILM LITERATURE DATABASE --------------------
elif page == "Antibiotic–Biofilm Evidence":
    st.title("Antibiotic–Biofilm Evidence")
    st.write("A compact, source-linked evidence library for the three MicroScope 360 focus organisms. Published observations are stored separately from your own laboratory results.")
    st.info("Evidence is condition-specific. Biofilm prevention is not the same as treatment of an established biofilm. Crystal Violet measures attached biomass; it does not directly measure viability or killing.")
    lit_df = df_query("""SELECT record_id AS 'Record ID', organism AS Organism, study_type AS 'Study type', agents AS 'Antimicrobial(s)', biofilm_context AS 'Biofilm context', readouts AS Readouts, finding AS Finding, data_readiness AS 'Data readiness', reference AS Reference, url AS URL, pmid AS PMID, doi AS DOI FROM treatment_literature ORDER BY record_id""")
    a,b,c = st.columns(3)
    a.metric("Curated references", len(lit_df))
    b.metric("Primary studies", int((lit_df["Study type"] == "Primary study").sum()) if not lit_df.empty else 0)
    c.metric("Focus organisms", 3)
    f1,f2 = st.columns(2)
    with f1:
        orgs = ["All"] + sorted(lit_df["Organism"].dropna().unique().tolist()) if not lit_df.empty else ["All"]
        org_filter = st.selectbox("Organism", orgs, key="lit_org_db_v2")
    with f2:
        type_filter = st.selectbox("Study type", ["All","Primary study","Review"], key="lit_type_db_v2")
    shown = lit_df.copy()
    if org_filter != "All": shown = shown[shown["Organism"] == org_filter]
    if type_filter != "All": shown = shown[shown["Study type"] == type_filter]
    st.dataframe(shown[["Record ID","Organism","Study type","Antimicrobial(s)","Biofilm context","Data readiness"]], use_container_width=True, hide_index=True)
    if not shown.empty:
        chosen = st.selectbox("Study detail", shown["Record ID"].tolist(), key="lit_record_detail_v2")
        rec = lit_df[lit_df["Record ID"] == chosen].iloc[0]
        st.markdown(f"### {rec['Record ID']} · {rec['Organism']}")
        st.write(f"**Agents:** {rec['Antimicrobial(s)']}")
        st.write(f"**Experimental context:** {rec['Biofilm context']}")
        st.write(f"**Readouts:** {rec['Readouts']}")
        st.write(f"**Finding:** {rec['Finding']}")
        st.caption(f"Data readiness: {rec['Data readiness']}")
        st.write(f"**Citation:** {rec['Reference']}")
        st.markdown(f"[Open original publication]({rec['URL']})")
    st.subheader("Published numerical observations")
    p_df = df_query("""SELECT record_id AS 'Record', organism AS Organism, agent AS Agent, endpoint AS Endpoint, exposure AS Exposure, concentration_value AS 'Concentration', concentration_unit AS 'Concentration unit', exposure_hours AS 'Exposure (h)', biofilm_age_hours AS 'Biofilm age (h)', strain_model AS 'Strain / model', assay_method AS 'Assay / method', numeric_value AS 'Reported value', standard_deviation AS 'SD', comparator AS Comparator, value_unit AS Unit, denominator_n AS N, p_value AS 'P value', interpretation AS Interpretation, source_locator AS 'Source figure/table' FROM treatment_literature_points ORDER BY record_id, agent""")
    st.dataframe(p_df, use_container_width=True, hide_index=True)
    mrsa = p_df[(p_df["Record"] == "AB-002") & pd.to_numeric(p_df["Reported value"], errors="coerce").notna()] if not p_df.empty else pd.DataFrame()
    if not mrsa.empty:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8,3.8))
        ax.bar(mrsa["Agent"], mrsa["Reported value"])
        ax.set_ylim(0,100)
        ax.set_ylabel("Share of clinical isolates (%)")
        ax.set_title("Sub-MIC exposure associated with increased MRSA biofilm formation")
        ax.grid(axis="y", alpha=.25)
        st.pyplot(fig, use_container_width=True)
        st.caption("Park et al. (2024): 107 MRSA isolates. These values are isolate-level frequencies, not percentage increases in biomass and not established-biofilm treatment effects.")
        graph = BytesIO(); fig.savefig(graph, format="png", dpi=170, bbox_inches="tight"); plt.close(fig)
        st.download_button("Download published evidence graph", graph.getvalue(), "MicroScope360_MRSA_subMIC_induction.png", "image/png")
    st.download_button("Download literature register (CSV)", csv_download(lit_df), "MicroScope360_antibiotic_biofilm_literature.csv", "text/csv")
    st.download_button("Download literature numeric observations (CSV)", csv_download(p_df), "MicroScope360_literature_numeric_observations.csv", "text/csv")
    with st.expander("Add a literature record"):
        with st.form("add_literature_record_v2", clear_on_submit=True):
            rid = st.text_input("Record ID (e.g. USER-001)")
            lorg = st.selectbox("Organism", ["Staphylococcus aureus","Escherichia coli","Candida albicans","Multiple / review"])
            ltype = st.selectbox("Study type", ["Primary study","Review","Methods paper"])
            lagents = st.text_input("Antimicrobial(s)")
            lcontext = st.text_area("Biofilm stage and experimental context")
            lreadouts = st.text_input("Readouts / assays")
            lfinding = st.text_area("Finding (include limitations)")
            lreadiness = st.text_input("Data readiness", "Qualitative; numerical extraction pending")
            lref = st.text_input("Full reference")
            lurl = st.text_input("DOI or publication URL")
            lsubmit = st.form_submit_button("Save literature record")
        if lsubmit:
            if not rid.strip() or not lref.strip() or not lfinding.strip():
                st.error("Record ID, citation and finding are required.")
            else:
                try:
                    execute("""INSERT INTO treatment_literature(record_id,organism,study_type,agents,biofilm_context,readouts,finding,data_readiness,reference,url) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (rid.strip(),lorg,ltype,lagents,lcontext,lreadouts,lfinding,lreadiness,lref,lurl))
                    st.success("Literature record saved to the Hugging Face-backed research database.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save record: {exc}")
    with st.expander("Add a numerical point extracted from a paper"):
        saved_refs = rows("SELECT record_id,organism FROM treatment_literature ORDER BY record_id")
        if saved_refs:
            refmap = {f"{r['record_id']} · {r['organism']}":r for r in saved_refs}
            with st.form("add_literature_numeric_point_v2", clear_on_submit=True):
                rlabel = st.selectbox("Source study",list(refmap),key="lit_point_ref_v2")
                p_agent = st.text_input("Agent")
                p_endpoint = st.text_input("Endpoint exactly as reported (e.g. CV biomass, XTT activity, CFU)")
                p_conc = st.number_input("Concentration / dose value (use 0 only if not reported)",min_value=0.0,value=0.0,step=0.1,format="%.6g")
                p_unit = st.text_input("Concentration unit (e.g. µg/mL or × MIC)")
                p_hours = st.number_input("Exposure duration (hours; 0 if not reported)",min_value=0.0,value=0.0,step=1.0)
                p_age = st.number_input("Biofilm age at treatment (hours; 0 if not reported)",min_value=0.0,value=0.0,step=1.0)
                p_strain_model = st.text_input("Strain / experimental model (if reported)")
                p_assay_method = st.text_input("Assay / measurement method")
                p_value = st.number_input("Reported numerical endpoint value",value=0.0,step=0.1,format="%.6g")
                p_sd = st.number_input("Reported standard deviation (0 if not reported)",min_value=0.0,value=0.0,step=0.1,format="%.6g")
                p_comp = st.selectbox("Value comparator",["=",">=","<=","approximately"])
                p_val_unit = st.text_input("Endpoint unit / scale (e.g. % reduction, OD, log10 CFU/mL)")
                p_n = st.number_input("Replicate / isolate number n (0 if not reported)",min_value=0,value=0,step=1)
                p_p = st.text_input("P value (optional)")
                p_locator = st.text_input("Source figure / table / page")
                p_note = st.text_area("Extraction notes and any conversion performed")
                p_save = st.form_submit_button("Save extracted numeric point")
            if p_save:
                if not p_agent.strip() or not p_endpoint.strip() or not p_val_unit.strip() or not p_locator.strip():
                    st.error("Agent, endpoint, endpoint unit and source figure/table are required for traceability.")
                else:
                    refrec = refmap[rlabel]
                    execute("""INSERT INTO treatment_literature_points(record_id,organism,agent,endpoint,exposure,numeric_value,comparator,value_unit,denominator_n,p_value,interpretation,concentration_value,concentration_unit,exposure_hours,biofilm_age_hours,source_locator,strain_model,assay_method,standard_deviation) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (refrec['record_id'],refrec['organism'],p_agent.strip(),p_endpoint.strip(),
                         f"{p_conc:g} {p_unit}".strip() if p_conc>0 else "Concentration not reported",
                         float(p_value),p_comp,p_val_unit.strip(),int(p_n) if p_n>0 else None,p_p,
                         p_note,float(p_conc) if p_conc>0 else None,p_unit or None,
                         float(p_hours) if p_hours>0 else None,float(p_age) if p_age>0 else None,p_locator.strip(),
                         p_strain_model.strip() or None,p_assay_method.strip() or None,float(p_sd) if p_sd>0 else None))
                    st.success("Numerical point saved with its source locator. It remains a literature result, separate from your experiments.")
                    st.rerun()
            # Literature-only dose curves require one study, agent, endpoint and unit with >=3 distinct doses.
            curve_points = df_query("""SELECT record_id,organism,agent,endpoint,concentration_value,concentration_unit,numeric_value,value_unit,exposure_hours,biofilm_age_hours,source_locator,strain_model,assay_method,comparator,standard_deviation FROM treatment_literature_points WHERE concentration_value IS NOT NULL AND numeric_value IS NOT NULL AND concentration_unit IS NOT NULL AND value_unit IS NOT NULL AND comparator IN ('=','approximately')""")
            eligible = []
            if not curve_points.empty:
                grouped = curve_points.groupby(["record_id","organism","agent","endpoint","concentration_unit","value_unit","exposure_hours","biofilm_age_hours","strain_model","assay_method","comparator"],dropna=False)
                for key, grp in grouped:
                    if pd.to_numeric(grp["concentration_value"],errors="coerce").nunique() >= 3:
                        eligible.append((key,grp))
            if eligible:
                plotlabels = [f"{k[0]} · {k[2]} · {k[3]} · {k[4]} · {k[8] or 'model not specified'} · {k[10]}" for k,g in eligible]
                pick = st.selectbox("Literature dose-response dataset",plotlabels,key="lit_dose_curve_pick_v2")
                _, chosen = eligible[plotlabels.index(pick)]
                import matplotlib.pyplot as plt
                chosen=chosen.sort_values("concentration_value")
                fig,ax=plt.subplots(figsize=(8,3.8))
                yerr=pd.to_numeric(chosen["standard_deviation"],errors="coerce").to_numpy(float)
                ax.errorbar(chosen["concentration_value"],chosen["numeric_value"],yerr=yerr,marker="o",capsize=3,label="Paper values ± reported SD")
                ax.plot(chosen["concentration_value"],chosen["numeric_value"],linestyle="--")
                ax.set(xlabel=f"Concentration ({chosen['concentration_unit'].iloc[0]})",ylabel=f"Reported endpoint ({chosen['value_unit'].iloc[0]})",title="Literature-only compatible within-study response profile")
                ax.grid(alpha=.25); ax.legend(); st.pyplot(fig,use_container_width=True)
                st.caption("Only points from the same cited study, organism, agent, endpoint, units, exposure time, biofilm age, strain/model, assay and comparator are grouped. Approximate digitized points remain explicitly labelled. Reported SD is shown where the paper provides it; no extrapolation is performed.")
                lgb=BytesIO(); fig.savefig(lgb,format="png",dpi=170,bbox_inches="tight"); plt.close(fig)
                st.download_button("Download literature response graph",lgb.getvalue(),"MicroScope360_literature_response_profile.png","image/png")
            else:
                st.info("No literature dose-response curve is fitted yet. Add at least three numeric concentration/endpoint points from the same study, agent, endpoint and unit. The current seeded summaries do not justify a quantitative curve.")
    st.caption("The seed collection is concise and not a systematic review. Missing effect sizes are deliberately left missing; only comparable numeric data should be used for curve fitting.")

# -------------------- BIOFILM TRANSPORT SIMULATION --------------------
elif page == "Biofilm Transport Simulation":
    st.title("Biofilm Transport & Reaction–Diffusion Simulation")
    st.write(
        "A non-AI mathematical research environment for exploring how diffusion, fluid flow, "
        "biofilm thickness, matrix density and reaction/loss processes may influence molecular transport. "
        "Every completed run automatically produces graphs and downloadable numerical data."
    )
    st.info(
        "Scientific scope: this is an exploratory 2D reaction–advection–diffusion model. "
        "Crystal Violet provides an attached-biomass/area measurement, not a direct measurement of "
        "porosity, permeability or antibiotic penetration. Any conversion from coverage to a model "
        "parameter is explicitly an assumption and must be validated experimentally."
    )

    st.subheader("1 · Select experimental context")
    source_mode = st.radio(
        "Configuration source", ["Independent model", "Link a saved Crystal Violet analysis"],
        horizontal=True, key="transport_source_mode_v3"
    )
    linked_cv = None
    if source_mode == "Link a saved Crystal Violet analysis":
        try:
            cv_rows = rows(
                """SELECT a.id, a.filename, a.sample_id, a.organism, a.treatment_group,
                          a.coverage, a.roi_pixels, a.stained_pixels, a.analysis_date,
                          a.um_per_pixel
                   FROM analyses a ORDER BY a.id DESC LIMIT 100"""
            )
        except Exception:
            cv_rows = []
        if cv_rows:
            cv_options = {
                f"#{r['id']} · {r['filename']} · {float(r.get('coverage') or 0):.2f}% · {r.get('analysis_date')}": r
                for r in cv_rows
            }
            cv_label = st.selectbox("Saved Crystal Violet record", list(cv_options), key="transport_cv_record_v3")
            linked_cv = cv_options[cv_label]
            a, b, c = st.columns(3)
            a.metric("Measured coverage", f"{float(linked_cv.get('coverage') or 0):.2f}%")
            b.metric("Stained pixels", f"{int(linked_cv.get('stained_pixels') or 0):,}")
            c.metric("ROI pixels", f"{int(linked_cv.get('roi_pixels') or 0):,}")
            st.caption(
                f"Organism: {linked_cv.get('organism') or 'Not specified'} · "
                f"Treatment: {linked_cv.get('treatment_group') or 'Not specified'} · "
                f"Sample: {linked_cv.get('sample_id') or 'Not specified'}"
            )
        else:
            st.warning("No saved Crystal Violet records were found. Save an analysis first, or select Independent model.")

    st.subheader("Optional link to antibiotic treatment results")
    effect_exps = rows("SELECT experiment_code,organism,study_design FROM antibiotic_experiments ORDER BY created_at DESC")
    linked_effect = None
    if effect_exps:
        effect_options = {"No antibiotic experiment linked": None}
        for e in effect_exps:
            effect_options[f"{e['experiment_code']} · {e['organism']} · {e['study_design']}"] = e
        effect_label = st.selectbox("Treatment experiment context",list(effect_options),key="transport_effect_experiment_v2")
        linked_effect = effect_options[effect_label]
        if linked_effect:
            effect_rows = pd.DataFrame(rows("SELECT arm,agent,concentration_value,concentration_unit,cv_coverage,viability_method,viability_value,viability_unit FROM antibiotic_effect_measurements WHERE experiment_code=?",(linked_effect['experiment_code'],)))
            if not effect_rows.empty:
                ctl = effect_rows[effect_rows['arm'].isin(['Untreated control','Vehicle control'])]
                trt = effect_rows[effect_rows['arm']=='Antibiotic treated']
                if not ctl.empty and not trt.empty and ctl['cv_coverage'].notna().any() and trt['cv_coverage'].notna().any():
                    cm=float(pd.to_numeric(ctl['cv_coverage'],errors='coerce').mean())
                    tm=float(pd.to_numeric(trt['cv_coverage'],errors='coerce').mean())
                    cols=st.columns(3)
                    cols[0].metric("Linked control CV mean",f"{cm:.2f}%")
                    cols[1].metric("Linked treated CV mean",f"{tm:.2f}%")
                    cols[2].metric("Observed biomass change",f"{(cm-tm)/cm*100:.1f}%" if cm>0 else "—")
                else:
                    st.info("The linked experiment has not yet got both control and treated CV measurements.")
            st.caption("The selected experiment is attached to the transport-run record for traceability. It does not automatically change D_eff, permeability or reaction rate.")
    else:
        st.caption("Register an antibiotic experiment in the Treatment Database to link it here.")

    st.subheader("2 · Define the biofilm and transport conditions")
    c1, c2, c3 = st.columns(3)
    with c1:
        domain_mm = st.number_input("Model field width (mm)", 0.2, 20.0, 2.0, 0.2, key="transport_domain_v3")
        thickness_mm = st.number_input("Biofilm thickness (mm)", 0.05, 10.0, 0.40, 0.05, key="transport_thickness_v3")
    with c2:
        velocity_mm_s = st.number_input("Fluid velocity (mm/s)", 0.0, 10.0, 0.001, 0.001, format="%.4f", key="transport_velocity_v3")
        diffusivity_um2_s = st.number_input("Free-solution diffusion coefficient (µm²/s)", 1.0, 100000.0, 1000.0, 100.0, key="transport_diffusion_v3")
    with c3:
        density = st.slider("Biofilm matrix density (relative; 0–1)", 0.0, 1.0, 0.50, 0.05, key="transport_density_v3")
        reaction_rate = st.number_input("First-order reaction/loss rate (s⁻¹)", 0.0, 1.0, 0.005, 0.001, format="%.4f", key="transport_reaction_v3")

    if linked_cv is not None:
        use_cv = st.checkbox("Use Crystal Violet coverage as an exploratory density suggestion", value=False, key="transport_cv_density_v3")
        if use_cv:
            cv_coverage = float(linked_cv.get("coverage") or 0.0)
            suggested_density = float(np.clip(cv_coverage / 100.0, 0.0, 1.0))
            st.metric("Coverage-derived scenario density", f"{suggested_density:.2f}")
            st.caption("This is only a user-visible scenario proxy (density = coverage fraction); it is not a calibrated density or porosity measurement.")
            density = suggested_density

    st.markdown("**Scenario comparison**")
    s1, s2 = st.columns(2)
    with s1:
        treatment_diffusion_factor = st.slider(
            "Modified-scenario diffusion multiplier", 0.25, 3.0, 1.0, 0.05,
            help="1.0 means no change from the reference scenario; values above/below 1 increase/decrease effective diffusion.",
            key="transport_treatment_diff_v3"
        )
    with s2:
        treatment_reaction_factor = st.slider(
            "Modified-scenario reaction/loss multiplier", 0.0, 3.0, 1.0, 0.05,
            help="1.0 means the same reaction/loss rate as the reference scenario.",
            key="transport_treatment_reaction_v3"
        )
    st.caption("The reference and modified scenarios use the same geometry and starting conditions. The multipliers are hypothetical unless measured or calibrated from experiments.")

    q1, q2, q3 = st.columns(3)
    with q1:
        duration_s = st.number_input("Simulation duration (s)", 1.0, 3600.0, 60.0, 1.0, key="transport_duration_v3")
    with q2:
        resolution = st.select_slider("Grid resolution", options=[32, 40, 48, 56, 64], value=48, key="transport_resolution_v3")
    with q3:
        sim_name = st.text_input("Run label", "Biofilm transport experiment", key="transport_name_v3")

    st.markdown("**Model equations**")
    st.latex(r"\frac{\partial C}{\partial t}=\nabla\cdot(D_{eff}\nabla C)-\mathbf{v}\cdot\nabla C-kC")
    st.caption("D_eff is reduced inside the biofilm using an explicitly assumed density relationship: D_eff = D₀ × exp(−1.8 × density). Reaction/loss is applied within the biofilm region. This relationship is a modelling assumption, not a universal biofilm law.")

    def _transport_solver(density_value, thickness_value, reaction_value, diffusion_factor=1.0, keep_history=True, grid_n=None):
        n = int(resolution if grid_n is None else grid_n)
        L = float(domain_mm) * 1e-3
        dx = L / (n - 1)
        D0 = float(diffusivity_um2_s) * 1e-12 * float(diffusion_factor)
        vel = float(velocity_mm_s) * 1e-3
        k_loss = float(reaction_value)
        thickness = min(max(float(thickness_value), dx), L * 0.70)
        x = np.linspace(0.0, L, n)
        y = np.linspace(0.0, L, n)
        xx, yy = np.meshgrid(x, y)
        x_start = 0.30 * L
        x_end = min(x_start + thickness, 0.95 * L)
        biofilm_mask = (xx >= x_start) & (xx <= x_end) & (yy >= 0.15 * L) & (yy <= 0.85 * L)
        density_factor = float(np.exp(-1.8 * float(density_value)))
        Dmap = np.where(biofilm_mask, D0 * density_factor, D0)
        # Harmonic face coefficients keep fluxes well behaved across material interfaces.
        De = 2 * Dmap[:, 1:] * Dmap[:, :-1] / np.maximum(Dmap[:, 1:] + Dmap[:, :-1], 1e-30)
        Dw = De.copy()
        Dn = 2 * Dmap[1:, :] * Dmap[:-1, :] / np.maximum(Dmap[1:, :] + Dmap[:-1, :], 1e-30)
        Ds = Dn.copy()
        dt_diff = 0.20 * dx * dx / max(4 * D0, 1e-30)
        dt_adv = 0.45 * dx / max(vel, 1e-30)
        dt_react = 0.20 / max(k_loss, 1e-30)
        dt = min(dt_diff, dt_adv, dt_react, float(duration_s) / 2.0)
        nsteps = int(np.ceil(float(duration_s) / max(dt, 1e-30)))
        if nsteps > 6000:
            raise ValueError(f"This parameter combination requires {nsteps:,} time steps. Reduce duration, increase field size or use a coarser grid.")
        dt = float(duration_s) / max(nsteps, 1)
        C = np.zeros((n, n), dtype=np.float64)
        history_t, history_surface, history_middle, history_downstream = [], [], [], []
        sample_every = max(1, nsteps // 100)
        mid_y = n // 2
        mid_x = int(np.clip(round((x_start + x_end) / (2 * dx)), 1, n - 2))
        downstream_x = min(n - 2, int(round(x_end / dx)) + 1)
        for step in range(nsteps):
            # Reflecting/no-flux boundaries on top, bottom and downstream edge.
            Cp = np.pad(C, 1, mode="edge")
            left, right = Cp[1:-1, :-2], Cp[1:-1, 2:]
            # Conservative face-flux divergence with harmonic diffusivity at interfaces.
            flux_x = np.zeros((n, n + 1), dtype=np.float64)
            flux_y = np.zeros((n + 1, n), dtype=np.float64)
            flux_x[:, 1:n] = De * (C[:, 1:] - C[:, :-1]) / dx
            flux_y[1:n, :] = Dn * (C[1:, :] - C[:-1, :]) / dx
            diffusion_term = (flux_x[:, 1:] - flux_x[:, :-1] + flux_y[1:, :] - flux_y[:-1, :]) / dx
            # First-order upwind advection along the x direction.
            adv_term = vel * (C - left) / dx if vel >= 0 else vel * (right - C) / dx
            loss_term = np.where(biofilm_mask, k_loss * C, 0.0)
            C = C + dt * (diffusion_term - adv_term - loss_term)
            C[:, 0] = 1.0  # Constant-concentration inlet.
            C[:, -1] = C[:, -2]
            C[0, :] = C[1, :]
            C[-1, :] = C[-2, :]
            C = np.clip(C, 0.0, 1.0)
            if keep_history and (step % sample_every == 0 or step == nsteps - 1):
                history_t.append((step + 1) * dt)
                history_surface.append(float(np.mean(C[mid_y-2:mid_y+3, max(1, int(x_start/dx)):max(2, int(x_start/dx)+2)])))
                history_middle.append(float(np.mean(C[biofilm_mask])))
                history_downstream.append(float(np.mean(C[mid_y-2:mid_y+3, downstream_x])))
        return {
            "C": C, "mask": biofilm_mask, "x_mm": x * 1000.0, "y_mm": y * 1000.0,
            "times": np.asarray(history_t), "surface": np.asarray(history_surface),
            "biofilm_mean_history": np.asarray(history_middle), "downstream": np.asarray(history_downstream),
            "steps": nsteps, "dt": dt, "D_eff_biofilm": D0 * density_factor,
            "density_factor": density_factor, "thickness_mm": thickness * 1000.0,
            "reaction": k_loss, "diffusion_factor": diffusion_factor
        }

    if st.button("Run model and generate research graphs", type="primary", use_container_width=True, key="transport_run_v3"):
        try:
            reference = _transport_solver(density, thickness_mm, reaction_rate, 1.0, True)
            modified = _transport_solver(
                density, thickness_mm, reaction_rate * treatment_reaction_factor,
                treatment_diffusion_factor, True
            )
            linked_id = int(linked_cv["id"]) if linked_cv is not None else None
            run_result = {
                "reference": reference, "modified": modified, "domain_mm": float(domain_mm),
                "duration_s": float(duration_s), "velocity_mm_s": float(velocity_mm_s),
                "diffusivity_um2_s": float(diffusivity_um2_s), "density": float(density),
                "thickness_mm": float(thickness_mm), "reaction_rate": float(reaction_rate),
                "treatment_diffusion_factor": float(treatment_diffusion_factor),
                "treatment_reaction_factor": float(treatment_reaction_factor),
                "cv_analysis_id": linked_id,
                "cv_coverage": float(linked_cv.get("coverage") or 0.0) if linked_cv is not None else None,
                "effect_experiment_code": linked_effect.get("experiment_code") if linked_effect else None,
                "resolution": int(resolution)
            }
            st.session_state["biofilm_sim_result_v3"] = run_result
            note = (
                f"2D reaction-advection-diffusion exploratory model; density={density:.3f}; "
                f"thickness_mm={thickness_mm:.4g}; reaction_s-1={reaction_rate:.5g}; "
                f"modified_D_multiplier={treatment_diffusion_factor:.4g}; "
                f"modified_reaction_multiplier={treatment_reaction_factor:.4g}; "
                f"CV_analysis_id={linked_id}; CV_coverage={run_result['cv_coverage']}; "
                f"Treatment_experiment={linked_effect.get('experiment_code') if linked_effect else 'none'}"
            )
            execute(
                "INSERT INTO simulation_runs(name,velocity,diffusivity,permeability,steps,notes) VALUES(?,?,?,?,?,?)",
                (sim_name, float(velocity_mm_s) * 1e-3, float(diffusivity_um2_s) * 1e-12,
                 float(np.exp(-1.8 * density)), int(modified["steps"]), note)
            )
            st.success("Simulation completed. Research graphs and export files are ready below.")
        except Exception as exc:
            st.error(f"Simulation could not be completed: {type(exc).__name__}: {exc}")

    if "biofilm_sim_result_v3" in st.session_state:
        result = st.session_state["biofilm_sim_result_v3"]
        ref = result["reference"]
        mod = result["modified"]
        import matplotlib.pyplot as plt

        def _render_transport_figure(fig, filename):
            image_buffer = BytesIO()
            fig.savefig(image_buffer, format="png", dpi=180, bbox_inches="tight")
            st.pyplot(fig, use_container_width=True)
            st.download_button(
                f"Download graph: {filename}", image_buffer.getvalue(), filename,
                "image/png", key=f"download_{filename}"
            )
            plt.close(fig)
        st.subheader("3 · Simulation outputs and research graphs")
        st.markdown("**A. Two-dimensional concentration distribution — modified scenario**")
        fig, ax = plt.subplots(figsize=(9, 5))
        mesh = ax.imshow(mod["C"], origin="lower", extent=[0, result["domain_mm"], 0, result["domain_mm"]],
                         cmap="viridis", vmin=0, vmax=1, aspect="equal")
        contour_x = np.linspace(0, result["domain_mm"], mod["mask"].shape[1])
        contour_y = np.linspace(0, result["domain_mm"], mod["mask"].shape[0])
        ax.contour(contour_x, contour_y, mod["mask"].astype(float), levels=[0.5], colors="white", linewidths=1.2)
        ax.set(title="Relative concentration field", xlabel="Distance along transport direction (mm)", ylabel="Cross-flow distance (mm)")
        fig.colorbar(mesh, ax=ax, label="Relative concentration (C/C₀)")
        _render_transport_figure(fig, "MicroScope360_transport_concentration_heatmap.png")

        st.markdown("**B. Concentration versus time**")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(mod["times"], mod["surface"], label="Biofilm entry region")
        ax.plot(mod["times"], mod["biofilm_mean_history"], label="Mean within biofilm")
        ax.plot(mod["times"], mod["downstream"], label="Downstream region")
        ax.set(title="Concentration dynamics over time", xlabel="Time (s)", ylabel="Relative concentration (C/C₀)")
        ax.set_ylim(0, 1.05); ax.grid(alpha=0.25); ax.legend()
        _render_transport_figure(fig, "MicroScope360_transport_concentration_time.png")

        st.markdown("**C. Concentration versus biofilm depth**")
        mid = mod["C"].shape[0] // 2
        profile_ref = ref["C"][mid, :]
        profile_mod = mod["C"][mid, :]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(mod["x_mm"], profile_ref, label="Reference scenario")
        ax.plot(mod["x_mm"], profile_mod, label="Modified scenario")
        ax.axvspan(0.30 * result["domain_mm"], 0.30 * result["domain_mm"] + result["thickness_mm"], alpha=0.15, label="Model biofilm region")
        ax.set(title="Final concentration profile through the model domain", xlabel="Transport depth (mm)", ylabel="Relative concentration (C/C₀)")
        ax.set_ylim(0, 1.05); ax.grid(alpha=0.25); ax.legend()
        _render_transport_figure(fig, "MicroScope360_transport_depth_profile.png")

        ref_mean = float(np.mean(ref["C"][ref["mask"]]))
        mod_mean = float(np.mean(mod["C"][mod["mask"]]))
        ref_down = float(np.mean(ref["C"][:, -3:]))
        mod_down = float(np.mean(mod["C"][:, -3:]))
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Reference mean biofilm C/C₀", f"{ref_mean:.4f}")
        k2.metric("Modified mean biofilm C/C₀", f"{mod_mean:.4f}")
        k3.metric("Reference downstream C/C₀", f"{ref_down:.4f}")
        k4.metric("Modified downstream C/C₀", f"{mod_down:.4f}")
        st.caption("These are simulated normalized concentrations, not measured antibiotic concentrations or clinical penetration percentages.")

        st.markdown("**D. Reference versus modified scenario**")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(ref["times"], ref["biofilm_mean_history"], label="Reference: baseline parameters")
        ax.plot(mod["times"], mod["biofilm_mean_history"], label="Modified: user-defined multipliers")
        ax.set(title="Mean biofilm concentration: scenario comparison", xlabel="Time (s)", ylabel="Mean relative concentration (C/C₀)")
        ax.set_ylim(0, 1.05); ax.grid(alpha=0.25); ax.legend()
        _render_transport_figure(fig, "MicroScope360_transport_scenario_comparison.png")

        st.markdown("**E. Parameter sensitivity analysis**")
        st.caption("The following sensitivity sweep reruns the numerical model while changing one parameter at a time. The plotted outcome is final mean concentration inside the model biofilm.")
        sweep_specs = [
            ("Effective diffusion multiplier", [0.5, 0.75, 1.0, 1.5, 2.0], "diffusion"),
            ("Biofilm thickness (mm)", [max(0.05, result["thickness_mm"] * f) for f in [0.5, 0.75, 1.0, 1.25, 1.5]], "thickness"),
            ("Reaction/loss rate (s⁻¹)", [result["reaction_rate"] * f for f in [0, 0.5, 1, 1.5, 2]], "reaction")
        ]
        sweep_results = []
        for label, values, kind in sweep_specs:
            ys = []
            for val in values:
                if kind == "diffusion":
                    rr = _transport_solver(result["density"], result["thickness_mm"], result["reaction_rate"], val, False, grid_n=32)
                elif kind == "thickness":
                    rr = _transport_solver(result["density"], val, result["reaction_rate"], 1.0, False, grid_n=32)
                else:
                    rr = _transport_solver(result["density"], result["thickness_mm"], val, 1.0, False, grid_n=32)
                ys.append(float(np.mean(rr["C"][rr["mask"]])))
                sweep_results.append({"parameter": label, "value": val, "final_mean_biofilm_C_over_C0": ys[-1]})
            fig, ax = plt.subplots(figsize=(7.5, 3.5))
            ax.plot(values, ys, marker="o")
            ax.set(title=f"Sensitivity: {label}", xlabel=label, ylabel="Final mean biofilm C/C₀")
            ax.set_ylim(0, 1.05); ax.grid(alpha=0.25)
            _render_transport_figure(fig, f"MicroScope360_transport_sensitivity_{kind}.png")

        # Assemble machine-readable time series, profiles, field and sensitivity exports.
        ref_on_mod_times = np.interp(mod["times"], ref["times"], ref["biofilm_mean_history"])
        time_df = pd.DataFrame({
            "time_s": mod["times"], "reference_biofilm_mean_C_over_C0": ref_on_mod_times,
            "modified_biofilm_mean_C_over_C0": mod["biofilm_mean_history"],
            "modified_entry_C_over_C0": mod["surface"], "modified_downstream_C_over_C0": mod["downstream"]
        })
        profile_df = pd.DataFrame({"depth_mm": mod["x_mm"], "reference_C_over_C0": profile_ref, "modified_C_over_C0": profile_mod})
        field_df = pd.DataFrame(mod["C"], index=np.round(mod["y_mm"], 6), columns=np.round(mod["x_mm"], 6))
        sensitivity_df = pd.DataFrame(sweep_results)
        st.subheader("4 · Download research data")
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("Download time-series graph data (CSV)", time_df.to_csv(index=False).encode("utf-8-sig"), "MicroScope360_transport_time_series.csv", "text/csv", use_container_width=True)
            st.download_button("Download depth-profile data (CSV)", profile_df.to_csv(index=False).encode("utf-8-sig"), "MicroScope360_transport_depth_profile.csv", "text/csv", use_container_width=True)
        with d2:
            st.download_button("Download concentration heatmap data (CSV)", field_df.to_csv(index=False).encode("utf-8-sig"), "MicroScope360_transport_concentration_field.csv", "text/csv", use_container_width=True)
            st.download_button("Download sensitivity analysis (CSV)", sensitivity_df.to_csv(index=False).encode("utf-8-sig"), "MicroScope360_transport_sensitivity.csv", "text/csv", use_container_width=True)

        st.subheader("5 · Model settings and scientific interpretation")
        st.write(
            f"**Grid:** {result['resolution']} × {result['resolution']} · **Duration:** {result['duration_s']:.2f} s · "
            f"**Numerical steps:** {mod['steps']:,} · **Time step:** {mod['dt']:.4g} s · "
            f"**Estimated D_eff in biofilm:** {mod['D_eff_biofilm'] * 1e12:.2f} µm²/s."
        )
        if result.get("cv_analysis_id") is not None:
            st.info(
                f"Linked Crystal Violet record #{result['cv_analysis_id']} (coverage {result['cv_coverage']:.2f}%). "
                "The selected coverage was used only as an optional scenario density proxy; it is not a measured diffusion coefficient or permeability."
            )
        if result.get("effect_experiment_code"):
            st.info(f"This simulation is trace-linked to antibiotic experiment {result['effect_experiment_code']}. Experimental biomass/viability results remain separate from the simulated transport outputs.")
        st.warning(
            "Interpretation boundary: this model generates hypotheses and parameter-response curves. "
            "It does not establish antibiotic efficacy, bacterial killing, real biofilm permeability or organism-specific transport. "
            "Validate with independent tracer/diffusion measurements before making experimental claims."
        )

    simhist = df_query(
        """SELECT id AS ID,name AS Name,
                  printf('%.4g m/s',velocity) AS 'Flow velocity',
                  printf('%.4g m²/s',diffusivity) AS 'Free diffusion coefficient',
                  permeability AS 'Density-derived relative diffusion factor',
                  steps AS 'Calculation steps', notes AS 'Model notes',created_at AS 'Created at'
           FROM simulation_runs ORDER BY id DESC"""
    )
    if not simhist.empty:
        st.subheader("Saved transport calculation history")
        st.dataframe(simhist, use_container_width=True, hide_index=True)


# -------------------- MICROSCOPY & MORPHOLOGY --------------------
elif page == "Microscopy & Morphology":
    st.title("Microscopy & Morphology · Focus Organism Identification")
    st.write("Upload a microscopy image to describe its visible morphology and compare it only with the six selected study organisms in the private cloud dataset.")
    st.warning("This is a non-AI research screening tool. It cannot confirm an organism or replace culture, biochemical, molecular or other validated identification methods. Gram reaction and arrangement must be checked against the stained slide.")

    with db() as con:
        existing_micro_cols={r[1] for r in con.execute("PRAGMA table_info(microscopy)").fetchall()}
        if "organism_group" not in existing_micro_cols:
            con.execute("ALTER TABLE microscopy ADD COLUMN organism_group TEXT")

    uploaded=st.file_uploader("Upload stained microscopy image",type=["jpg","jpeg","png","tif","tiff","bmp"],key="morph_dataset_upload_v3")
    if uploaded:
        raw=uploaded.getvalue()
        try:
            im=ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert("RGB")
            arr=np.asarray(im)
            st.image(im,caption=f"Uploaded image · {im.width:,} × {im.height:,} px",use_container_width=True)

            # The image-derived descriptor is computed from the uploaded image.
            morphology=extract_cell_morphology(raw)
            st.subheader("1 · Image-derived morphology")
            m1,m2,m3=st.columns(3)
            m1.metric("Automated cell-shape pattern",morphology["shape_label"])
            m2.metric("Objects segmented",f"{morphology['object_count']:,}")
            m3.metric("Image quality",morphology["quality_label"])
            st.write({
                "Round-cell fraction": f"{morphology['round_fraction']*100:.1f}%",
                "Rod-like fraction": f"{morphology['rod_fraction']*100:.1f}%",
                "Median object aspect ratio": round(morphology["median_aspect"],2),
                "Median circularity": round(morphology["median_circularity"],2),
            })
            if morphology["mask"] is not None:
                with st.expander("View automatic morphology segmentation"):
                    st.image(morphology["mask"],caption="Binary segmentation used for object-shape measurements",clamp=True)

            st.subheader("2 · Automatic stain assessment and slide observations")
            stain_result=detect_gram_stain(raw)
            c1,c2,c3=st.columns(3)
            with c1:
                organism_group=st.selectbox("Specimen group",["Bacterium","Fungus / yeast"],key="morph_group_v5")
            with c2:
                stain_override=st.selectbox("Stain classification used",["Use automatic estimate","Gram-positive","Gram-negative","Fungus"],index=0,key="morph_stain_override_v5")
            with c3:
                arrangement=st.selectbox("Observed arrangement (confirm or correct the image hint)",["Use automatic hint","Single cells","Pairs / diplococci","Clusters","Chains","Tetrads / packets","Budding yeast","Pseudohyphae","Hyphae","Mixed / variable","Not specified"],key="morph_arrangement_v5")
            if stain_override=="Fungus" or organism_group=="Fungus / yeast":
                displayed_stain="Fungus"
                gram="Not a Gram stain"
            elif stain_override in ("Gram-positive","Gram-negative"):
                displayed_stain=stain_override
                gram=stain_override
            else:
                displayed_stain=stain_result["gram"] if stain_result["gram"] in ("Gram-positive","Gram-negative") else "Uncertain / mixed"
                gram=displayed_stain if displayed_stain in ("Gram-positive","Gram-negative") else "Not specified"
            st.metric("Automatic stain assessment",displayed_stain)
            if displayed_stain=="Fungus":
                st.caption("Fungal pathway selected. Colour alone cannot reliably distinguish Candida from Gram-positive bacteria; confirm yeast / pseudohyphae morphology on the image.")
            else:
                st.caption("Colour-based Gram assessment is an estimate. Lighting, camera white balance, stain quality and background can alter the result. Confirm the stain visually.")
            if arrangement=="Use automatic hint":
                # Only use a conservative single-cell hint as a hard filter;
                # clustered/pair-like fields remain open because segmentation
                # cannot reliably separate diplococci from touching cocci.
                arrangement="Not specified"
                st.info(f"Automated shape/arrangement hint: **{morphology['shape_label']}** · {morphology['arrangement_hint']}. This hint is descriptive only and is not used as a hard filter; confirm visually.")
            else:
                st.caption(f"Image-derived arrangement hint: {morphology['arrangement_hint']}")

            # Display the relevant organism teaching profiles for the selected branch.
            if organism_group == "Fungus / yeast":
                study_names = ["Candida albicans"]
                branch_label = "Fungal pathway"
            elif organism_group == "Bacterium" and gram == "Gram-positive":
                study_names = ["Staphylococcus", "Streptococcus", "Streptococcus pneumoniae"]
                branch_label = "Gram-positive pathway"
            elif organism_group == "Bacterium" and gram == "Gram-negative":
                study_names = ["Neisseria gonorrhoeae", "Escherichia coli"]
                branch_label = "Gram-negative pathway"
            else:
                study_names = []
                branch_label = "No organism branch selected"
            st.subheader("3 · Microbiology study guide")
            st.caption(f"{branch_label} · Educational profiles are built into this app and available offline.")
            for study_name in study_names:
                with st.expander(MORPHOLOGY_STUDY_PROFILES[study_name]["heading"], expanded=(len(study_names)==1)):
                    render_morphology_study_profile(study_name)

            st.subheader("4 · Built-in reference comparison")
            st.caption("First stage: compare the uploaded image with the built-in public microscopy reference library for the selected pathway. The library targets 10 usable images per organism; the actual usable count is shown and no missing images are duplicated.")
            local_result=None
            if study_names:
                local_signature=(hashlib.sha256(raw).hexdigest(),tuple(study_names),gram,arrangement,organism_group)
                if st.session_state.get("morph_builtin_signature")!=local_signature:
                    with st.spinner("Loading and comparing built-in microscopy references…"):
                        local_result=compare_morphology_to_builtin(raw,study_names,organism_group,gram,arrangement)
                    st.session_state["morph_builtin_result"]=local_result
                    st.session_state["morph_builtin_signature"]=local_signature
                else:
                    local_result=st.session_state.get("morph_builtin_result")
                if local_result and local_result.get("error"):
                    st.warning(local_result["error"])
                elif local_result:
                    counts=local_result.get("counts",{})
                    count_cols=st.columns(len(study_names))
                    for col,name in zip(count_cols,study_names):
                        col.metric(name, f"{counts.get(name,0)} usable refs", help="Actual successfully downloaded and segmented reference images")
                    if local_result.get("candidates"):
                        st.markdown("**Built-in reference matches**")
                        for rank,item in enumerate(local_result["candidates"],1):
                            with st.expander(f"{rank}. {item['name']} · {item['fit']} · {item['reference_count']} references",expanded=(rank==1)):
                                st.write(f"**Typical morphology:** {item['morphology']}")
                                cols=st.columns(3)
                                for col,example in zip(cols,item["examples"]):
                                    with col:
                                        st.image(example["url"],caption=example["caption"],use_container_width=True)
                                        st.markdown(f"[Source / licence]({example['source']})")
                    else:
                        st.info("No reliable built-in reference match was produced for this image. Check image quality and the selected pathway.")
                    for warning in local_result.get("warnings",[]): st.caption(warning)
            else:
                st.info("Select or confirm a Gram-positive, Gram-negative or fungal pathway to run the built-in comparison.")

            st.subheader("5 · Compare with your Hugging Face cloud dataset")
            st.caption("Second stage: this is a separate comparison against your private cloud collection. Only the matching classes among the six study organisms are considered; all other cloud data remain untouched.")
            if st.button("Compare with cloud dataset",type="primary",key="morph_run_dataset_v3",disabled=not study_names):
                with st.spinner("Building a reference index for the six permitted study organisms…"):
                    cloud_result=compare_morphology_to_cloud(raw,organism_group,gram,arrangement)
                st.session_state["morph_dataset_result_v3"]=cloud_result
                st.session_state["morph_dataset_signature_v3"]=(uploaded.name,len(raw),gram,arrangement,organism_group)

            result=st.session_state.get("morph_dataset_result_v3")
            signature=st.session_state.get("morph_dataset_signature_v3")
            current_signature=(uploaded.name,len(raw),gram,arrangement,organism_group)
            if result and signature==current_signature:
                st.markdown("### Most compatible organism candidates")
                st.caption("Candidates are first restricted to your six-organism study algorithm, then filtered by stain group and morphology and ranked against labelled cloud references. This is a non-AI morphology comparison, not a species diagnosis.")
                if result.get("error"):
                    st.error(result["error"])
                else:
                    st.write(f"**Cloud organism classes found:** {result['class_count']} · **Compatible classes with usable references:** {result['reference_class_count']} · **Reference images analysed:** {result['reference_image_count']}")
                    st.write(f"**Filtering used:** {organism_group} · {gram if gram != 'Not specified' else 'stain uncertain'} · {morphology['shape_label']}")
                    if result["candidates"]:
                        for rank,item in enumerate(result["candidates"],1):
                            focus_tag=" · Core project organism" if item.get("focus") else ""
                            title=f"{rank}. {item['name']} · {item['fit']}{focus_tag}"
                            with st.expander(title,expanded=(rank==1)):
                                st.write(f"**Cell shape:** {item['morphology']}")
                                st.write(f"**Stain reaction:** {item['gram']}")
                                st.write(f"**Typical arrangement:** {item['arrangement']}")
                                st.write(f"**Why it is compatible:** {item['reason']}")
                                st.write(f"**Organism reference information:** {item['information']}")
                    else:
                        st.info("No labelled cloud organism class met the observed shape / stain / arrangement filters. This is preferable to inventing an organism match. Check the slide observations and image quality.")
                    if result.get("warnings"):
                        for warning in result["warnings"]:
                            st.caption(warning)
                    local_top=(local_result.get("candidates",[]) if local_result and not local_result.get("error") else [])
                    cloud_top=result.get("candidates",[])
                    if local_top and cloud_top:
                        local_names={x["name"] for x in local_top[:3]}
                        cloud_names={x["name"] for x in cloud_top[:3]}
                        shared=local_names & cloud_names
                        st.markdown("### Built-in + cloud comparison summary")
                        if shared:
                            st.success("Both reference stages independently include: "+", ".join(sorted(shared))+". This agreement is supportive only, not species confirmation.")
                        else:
                            st.warning("The built-in and cloud reference rankings do not currently agree. Review the image, stain pathway and reference quality; do not force a species-level result.")
            elif result and signature!=current_signature:
                st.info("Your slide observations changed. Run the comparison again to update the organism differential.")

            st.subheader("6 · Quick organism comparison")
            comparison_rows = [
                ("Staphylococcus", "Staphylococcaceae", "Cocci", "Clusters", "Catalase positive; S. aureus commonly coagulase positive"),
                ("Streptococcus", "Streptococcaceae", "Cocci", "Chains / pairs", "Catalase negative; diverse genus"),
                ("S. pneumoniae", "Streptococcaceae", "Lancet-shaped cocci", "Diplococci / short chains", "Encapsulated; alpha-haemolytic in typical culture"),
                ("N. gonorrhoeae", "Neisseriaceae", "Kidney-shaped cocci", "Diplococci; may be intracellular", "Oxidase positive; fastidious; STI pathogen"),
                ("E. coli", "Enterobacteriaceae", "Short rods", "Usually single", "Facultative anaerobe; lactose fermentation common"),
                ("C. albicans", "Debaryomycetaceae", "Budding yeast", "Budding cells / pseudohyphae", "Dimorphic growth forms; germ-tube test is a presumptive clue"),
            ]
            st.dataframe(pd.DataFrame(comparison_rows,columns=["Organism","Family","Microscopic form","Typical arrangement","Important clue"]),use_container_width=True,hide_index=True)

            st.subheader("7 · Test your knowledge")
            render_morphology_quiz()

            st.subheader("8 · Save microscopy observation")
            candidate_names=(result.get("candidate_names",[]) if result and signature==current_signature else [])
            save_options=list(dict.fromkeys(["Unknown / unidentified organism"]+MAIN_ORGANISMS+candidate_names))
            with st.form("morph_save_dataset_v3",clear_on_submit=False):
                organism_save=st.selectbox("Organism label for your record",save_options,key="morph_save_org_v3")
                note=st.text_area("Observation notes",key="morph_save_note_v3")
                if st.form_submit_button("Save microscopy observation"):
                    execute("INSERT INTO microscopy (filename,organism,stain,morphology,arrangement,gram_result,notes,image_blob,organism_group) VALUES (?,?,?,?,?,?,?,?,?)",
                            (uploaded.name,organism_save,"Gram stain" if gram in ("Gram-positive","Gram-negative") else gram,morphology["shape_label"],arrangement,gram,note,raw,organism_group))
                    st.success("Microscopy observation saved.")
        except Exception as exc:
            st.error(f"Microscopy analysis failed: {type(exc).__name__}: {exc}")

# -------------------- ORGANISM DATABASE --------------------
elif page == "Organism Database":
    st.title("Organism Database")
    st.write("Reference information for the main organisms in this project.")
    orgs = rows("SELECT * FROM organism_reference ORDER BY name")
    for item in orgs:
        with st.expander(item["name"]):
            st.write(f"**Group:** {item['broad_group']}")
            st.write(f"**Typical morphology:** {item['morphology']}")
            st.write(f"**Staining:** {item['staining']}")
            st.write(item["notes"])
    st.caption("Reference summaries are educational aids. Confirm organism identity using validated laboratory methods and authoritative references.")
    with st.form("organism_add_form",clear_on_submit=True):
        st.subheader("Add an organism reference")
        name = st.text_input("Organism name")
        broad = st.text_input("Broad group")
        morph = st.text_input("Typical morphology")
        stain = st.text_input("Staining characteristics")
        note = st.text_area("Reference notes")
        add = st.form_submit_button("Add / update organism")
    if add:
        if name.strip():
            execute("""INSERT INTO organism_reference(name,broad_group,morphology,staining,notes) VALUES(?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET broad_group=excluded.broad_group,morphology=excluded.morphology,staining=excluded.staining,notes=excluded.notes""",
            (name.strip(),broad,morph,stain,note))
            st.success("Organism reference saved.")
        else:
            st.error("Enter an organism name.")

# -------------------- TREATMENTS --------------------
elif page == "Treatment Database":
    st.title("Antibiotic–Biofilm Treatment Research")
    st.write("A single workflow for published evidence, experiment registration, Crystal Violet-linked measurements, independent viability results, effect graphs and transport hand-off. All records are saved in the main research database and backed up to your existing Hugging Face bucket.")
    with st.expander("Complete research workflow · from published evidence to your own results", expanded=False):
        st.markdown("""
        1. **Review the evidence library.** Filter by organism and antimicrobial; check biofilm stage, assay, strain/model and source.
        2. **Register an experiment.** Keep biofilm prevention separate from treatment of an established biofilm. Record strain, biofilm age, medium and protocol.
        3. **Save every replicate separately.** Link its saved Crystal Violet analysis and sample ID. Add viability only from an independent assay.
        4. **Analyse matched comparisons.** Biomass reduction is calculated against untreated/vehicle controls recorded at the same exposure duration. Review means, SD and dose-response graphs.
        5. **Compare with literature.** Use published observations as context. Interpolation is permitted only within one compatible study dataset and its measured concentration range.
        6. **Link to transport.** Select the registered treatment experiment and, where relevant, a Crystal Violet record. Transport parameters remain measured inputs or clearly labelled assumptions.
        7. **Export and protect the work.** Download replicate/evidence CSVs and the SQLite backup; check that Hugging Face sync status is healthy.
        """)
        st.caption("Crystal Violet measures attached biomass, not bacterial/fungal killing, viability, matrix composition or permeability. Predictions must be labelled by their source and evidence level.")
    status = hf_database_status()
    if status.get("ok"):
        st.success(f"Hugging Face research database: {status.get('mode')} · {status.get('last_sync') or 'first backup created during initialization'}")
    else:
        st.warning(status.get("message", "Hugging Face database backup is not verified. Check Data Management before entering irreplaceable data."))

    tab_setup, tab_record, tab_analyse, tab_literature, tab_export, tab_catalogue = st.tabs([
        "1 · Experiment setup", "2 · Record results", "3 · Analyse & graphs",
        "4 · Literature comparison", "5 · Export & audit", "6 · Treatment catalogue"
    ])

    with tab_setup:
        st.subheader("Register an antibiotic–biofilm experiment")
        st.caption("Keep prevention experiments and treatment of established biofilms as separate study designs.")
        with st.form("ab_experiment_setup_v2", clear_on_submit=True):
            c1,c2 = st.columns(2)
            with c1:
                exp_code = st.text_input("Experiment code *", placeholder="SA-CIP-EST-001")
                exp_org = st.selectbox("Organism *", ["Staphylococcus aureus","Escherichia coli","Candida albicans","Other / not specified"])
                exp_strain = st.text_input("Strain / isolate identifier", placeholder="Record exact strain or isolate")
                exp_design = st.selectbox("Study design", ["Treatment of established biofilm","Biofilm prevention / formation","Other / exploratory"])
            with c2:
                exp_stage = st.selectbox("Biofilm stage", ["Established / preformed","Developing / formation","Not specified"])
                exp_age = st.number_input("Biofilm age at treatment (hours; 0 if not applicable)", min_value=0.0, max_value=1000.0, value=24.0, step=1.0)
                exp_medium = st.text_input("Culture medium / model")
                exp_date = st.date_input("Experiment date", value=date.today())
            exp_protocol = st.text_input("Approved protocol / reference (optional)")
            exp_notes = st.text_area("Notes and deviations")
            exp_save = st.form_submit_button("Save experiment", type="primary", use_container_width=True)
        if exp_save:
            if not exp_code.strip():
                st.error("Enter a unique experiment code.")
            else:
                try:
                    execute("""INSERT INTO antibiotic_experiments(experiment_code,organism,strain,study_design,biofilm_stage,biofilm_age_hours,medium,started_on,protocol_reference,notes) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (exp_code.strip(),exp_org,exp_strain,exp_design,exp_stage,float(exp_age),exp_medium,str(exp_date),exp_protocol,exp_notes))
                    st.success("Experiment registered and backed up through Hugging Face storage.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save experiment. Check whether the experiment code already exists. Details: {exc}")
        exp_df = df_query("SELECT experiment_code AS 'Experiment', organism AS Organism, strain AS Strain, study_design AS 'Study design', biofilm_stage AS 'Biofilm stage', biofilm_age_hours AS 'Biofilm age (h)', medium AS Medium, started_on AS Date, protocol_reference AS Protocol, notes AS Notes, created_at AS 'Created at' FROM antibiotic_experiments ORDER BY created_at DESC")
        st.subheader("Registered experiments")
        st.dataframe(exp_df, use_container_width=True, hide_index=True)

    with tab_record:
        st.subheader("Record one experimental replicate / sample")
        exps = rows("SELECT experiment_code,organism,strain,study_design FROM antibiotic_experiments ORDER BY created_at DESC")
        if not exps:
            st.info("Register an experiment in the first tab before adding measurements.")
        else:
            exp_labels = {f"{e['experiment_code']} · {e['organism']} · {e['study_design']}": e for e in exps}
            selected_exp_label = st.selectbox("Experiment", list(exp_labels), key="ab_measure_exp_v2")
            selected_exp = exp_labels[selected_exp_label]
            st.caption(f"Strain / isolate: {selected_exp.get('strain') or 'Not specified'}")
            cv_rows = rows("SELECT id,filename,sample_id,organism,treatment_group,coverage,analysis_date FROM analyses ORDER BY id DESC LIMIT 500")
            cv_choices = {"No saved Crystal Violet analysis": None}
            for cr in cv_rows:
                cv_choices[f"CV #{cr['id']} · {cr.get('filename') or 'image'} · {float(cr.get('coverage') or 0):.2f}% · {cr.get('analysis_date')}"] = cr
            sample_choices = sample_options()
            with st.form("ab_measurement_form_v2", clear_on_submit=True):
                arm = st.selectbox("Experimental group", ["Untreated control","Vehicle control","Antibiotic treated"], key="ab_arm_form")
                agent = st.text_input("Antibiotic / antifungal name (treated arm only)")
                c1,c2,c3 = st.columns(3)
                with c1:
                    dose = st.number_input("Concentration / dose value", min_value=0.0, value=0.0, step=0.1, format="%.5g")
                with c2:
                    dose_unit = st.selectbox("Dose unit", ["µg/mL","mg/L","× MIC","fraction of MIC","Other / text only"])
                with c3:
                    exposure = st.number_input("Exposure duration (hours)", min_value=0.0, max_value=10000.0, value=24.0, step=1.0)
                replicate = st.text_input("Biological / technical replicate ID *", placeholder="BioRep-1")
                cv_label = st.selectbox("Link saved Crystal Violet result", list(cv_choices), key="ab_cv_link_v2")
                selected_cv = cv_choices[cv_label]
                manual_cv = st.checkbox("Enter coverage manually (only if the CV analysis is not saved in the app)")
                manual_coverage = st.number_input("Manual stained coverage (%)", min_value=0.0, max_value=100.0, value=0.0, step=0.1, disabled=not manual_cv)
                sample_id_choice = st.selectbox("Link research sample", sample_choices, key="ab_sample_link_v2")
                viability_measured = st.checkbox("I have an independent viability result for this replicate")
                viability_method = st.selectbox("Viability assay", ["CFU/mL","log10 CFU/mL","Metabolic activity (relative units)","Live/dead assay (% live)","Other"], disabled=not viability_measured)
                viability_value = st.number_input("Viability result value", value=0.0, step=0.1, format="%.5g", disabled=not viability_measured)
                viability_unit = st.text_input("Viability unit / scale", value="as reported", disabled=not viability_measured)
                viability_notes = st.text_input("Viability assay notes", disabled=not viability_measured)
                measurement_notes = st.text_area("Replicate notes")
                rec_save = st.form_submit_button("Save replicate result", type="primary", use_container_width=True)
            if rec_save:
                if not replicate.strip():
                    st.error("Replicate ID is required.")
                elif arm == "Antibiotic treated" and not agent.strip():
                    st.error("Enter the antibiotic / antifungal name for a treated group.")
                elif arm == "Antibiotic treated" and float(dose) <= 0:
                    st.error("Enter a positive concentration / dose for an antibiotic-treated group.")
                else:
                    cv_cov = None; cv_id = None; cv_source = "not recorded"; sid = None if sample_id_choice == "Not linked" else sample_id_choice
                    if selected_cv:
                        cv_cov = float(selected_cv.get("coverage") or 0.0)
                        cv_id = int(selected_cv["id"]); cv_source = "linked Crystal Violet analysis"
                        if selected_cv.get("sample_id"):
                            sid = selected_cv.get("sample_id")
                        cv_org = (selected_cv.get("organism") or "").lower()
                        if cv_org and selected_exp["organism"].lower() not in cv_org and "not specified" not in cv_org:
                            st.warning("The linked Crystal Violet record organism differs from the registered experiment. Verify the association before interpreting it.")
                    elif manual_cv:
                        cv_cov = float(manual_coverage); cv_source = "manually entered from external Crystal Violet measurement"
                    execute("""INSERT INTO antibiotic_effect_measurements(experiment_code,arm,agent,concentration_value,concentration_unit,exposure_hours,replicate,sample_id,cv_analysis_id,cv_coverage,cv_source,viability_method,viability_value,viability_unit,viability_notes,notes) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (selected_exp["experiment_code"],arm,agent.strip() if arm=="Antibiotic treated" else None,
                         float(dose) if arm=="Antibiotic treated" else None,dose_unit if arm=="Antibiotic treated" else None,
                         float(exposure),replicate.strip(),sid,cv_id,cv_cov,cv_source,
                         viability_method if viability_measured else None,float(viability_value) if viability_measured else None,
                         viability_unit if viability_measured else None,viability_notes if viability_measured else None,measurement_notes))
                    st.success("Replicate result saved. The record is now part of the Hugging Face-backed research database.")
                    st.rerun()
            st.caption("Crystal Violet linkage pulls the saved coverage directly from the image-analysis record. Viability is an independent input and is never inferred from Crystal Violet.")

    with tab_analyse:
        st.subheader("Experimental analysis and automatic graphs")
        exps = rows("SELECT experiment_code,organism,study_design FROM antibiotic_experiments ORDER BY created_at DESC")
        if not exps:
            st.info("Register an experiment and add replicate measurements first.")
        else:
            expmap = {f"{e['experiment_code']} · {e['organism']} · {e['study_design']}": e for e in exps}
            e_label = st.selectbox("Select experiment to analyse", list(expmap), key="ab_analysis_exp_v2")
            ecode = expmap[e_label]["experiment_code"]
            dat = pd.DataFrame(rows("""SELECT id,experiment_code,arm,agent,concentration_value,concentration_unit,exposure_hours,replicate,sample_id,cv_analysis_id,cv_coverage,cv_source,viability_method,viability_value,viability_unit,viability_notes,notes,created_at FROM antibiotic_effect_measurements WHERE experiment_code=? ORDER BY id""", (ecode,)))
            if dat.empty:
                st.info("No replicate results saved for this experiment yet.")
            else:
                st.dataframe(dat, use_container_width=True, hide_index=True)
                controls = dat[dat["arm"].isin(["Untreated control","Vehicle control"]) & pd.to_numeric(dat["cv_coverage"],errors="coerce").notna()]
                treatment_rows = dat[(dat["arm"] == "Antibiotic treated") & pd.to_numeric(dat["cv_coverage"],errors="coerce").notna()].copy()
                if not controls.empty and not treatment_rows.empty:
                    base_arm = st.selectbox("Control baseline for biomass comparison", sorted(controls["arm"].unique()), key="ab_baseline_arm_v2")
                    base = controls[controls["arm"] == base_arm].copy()
                    base["exposure_hours"] = pd.to_numeric(base["exposure_hours"],errors="coerce")
                    base["cv_coverage"] = pd.to_numeric(base["cv_coverage"],errors="coerce")
                    control_by_time = base.groupby("exposure_hours")["cv_coverage"].agg(["mean","std","count"]).reset_index()
                    treatment_rows["concentration_value"] = pd.to_numeric(treatment_rows["concentration_value"],errors="coerce")
                    treatment_rows["cv_coverage"] = pd.to_numeric(treatment_rows["cv_coverage"],errors="coerce")
                    treatment_rows["exposure_hours"] = pd.to_numeric(treatment_rows["exposure_hours"],errors="coerce")
                    control_map = {float(r["exposure_hours"]):float(r["mean"]) for _,r in control_by_time.iterrows() if pd.notna(r["exposure_hours"]) and pd.notna(r["mean"])}
                    treatment_rows["matched_control_mean"] = treatment_rows["exposure_hours"].map(control_map)
                    treatment_rows["biomass_reduction_percent"] = np.where(
                        treatment_rows["matched_control_mean"]>0,
                        (treatment_rows["matched_control_mean"]-treatment_rows["cv_coverage"])/treatment_rows["matched_control_mean"]*100,
                        np.nan)
                    treatment_rows["dose_label"] = treatment_rows.apply(lambda r: f"{r['concentration_value']:g} {r['concentration_unit'] or ''}".strip(),axis=1)
                    group_cols = ["agent","concentration_value","concentration_unit","exposure_hours"]
                    summ = treatment_rows.groupby(group_cols, dropna=False).agg(
                        n=("cv_coverage","count"), mean_coverage=("cv_coverage","mean"), sd_coverage=("cv_coverage","std"),
                        mean_biomass_reduction=("biomass_reduction_percent","mean"), sd_biomass_reduction=("biomass_reduction_percent","std")
                    ).reset_index()
                    summ["sd_coverage"] = summ["sd_coverage"].fillna(0)
                    summ["sd_biomass_reduction"] = summ["sd_biomass_reduction"].fillna(0)
                    st.subheader("Biomass endpoint summary")
                    st.caption("Each treated replicate is compared with the selected control arm at the same recorded exposure duration. If no same-duration control exists, the effect size is left blank.")
                    st.dataframe(summ.rename(columns={"agent":"Agent","concentration_value":"Dose","concentration_unit":"Unit","exposure_hours":"Exposure (h)","n":"n","mean_coverage":"Mean CV coverage (%)","sd_coverage":"SD","mean_biomass_reduction":"Mean biomass reduction vs matched-duration control (%)","sd_biomass_reduction":"SD reduction"}), use_container_width=True, hide_index=True)
                    import matplotlib.pyplot as plt
                    agents = sorted(treatment_rows["agent"].dropna().unique().tolist())
                    agent_pick = st.selectbox("Antibiotic for dose-response graphs", agents, key="ab_plot_agent_v2")
                    agent_data = treatment_rows[treatment_rows["agent"] == agent_pick]
                    units = sorted(agent_data["concentration_unit"].dropna().unique().tolist())
                    unit_pick = st.selectbox("Concentration unit (do not mix units)", units, key="ab_plot_unit_v2")
                    exposure_options = sorted(pd.to_numeric(agent_data[agent_data["concentration_unit"]==unit_pick]["exposure_hours"],errors="coerce").dropna().unique().tolist())
                    exposure_pick = st.selectbox("Exposure duration (hours; keep timepoints separate)",exposure_options,key="ab_plot_hours_v2")
                    dose_data = agent_data[(agent_data["concentration_unit"] == unit_pick) & (pd.to_numeric(agent_data["exposure_hours"],errors="coerce") == float(exposure_pick))].copy()
                    dose_summary = dose_data.groupby("concentration_value").agg(n=("cv_coverage","count"),mean_coverage=("cv_coverage","mean"),sd_coverage=("cv_coverage","std"),mean_reduction=("biomass_reduction_percent","mean"),sd_reduction=("biomass_reduction_percent","std")).reset_index().sort_values("concentration_value")
                    if dose_summary["mean_reduction"].isna().all():
                        st.warning("No control measurement with the same exposure duration was found. The graph can show raw CV coverage, but biomass reduction versus control is withheld.")
                    dose_summary["sd_coverage"] = dose_summary["sd_coverage"].fillna(0)
                    dose_summary["sd_reduction"] = dose_summary["sd_reduction"].fillna(0)
                    fig, ax = plt.subplots(figsize=(8,4))
                    ax.errorbar(dose_summary["concentration_value"],dose_summary["mean_coverage"],yerr=dose_summary["sd_coverage"],marker="o",capsize=4,label="Treated mean ± SD")
                    matched_control_row = control_by_time[pd.to_numeric(control_by_time["exposure_hours"],errors="coerce") == float(exposure_pick)]
                    if not matched_control_row.empty:
                        matched_control_mean=float(matched_control_row["mean"].iloc[0])
                        ax.axhline(matched_control_mean,color="gray",linestyle="--",label=f"{base_arm} at {exposure_pick:g} h")
                    ax.set(title=f"{agent_pick}: attached biomass by concentration",xlabel=f"Concentration ({unit_pick})",ylabel="Crystal Violet coverage (%)")
                    ax.grid(alpha=.25); ax.legend(); st.pyplot(fig,use_container_width=True)
                    biofig=BytesIO(); fig.savefig(biofig,format="png",dpi=170,bbox_inches="tight"); plt.close(fig)
                    st.download_button("Download biomass dose-response graph",biofig.getvalue(),f"{ecode}_{agent_pick}_biomass_response.png","image/png")
                    fig, ax = plt.subplots(figsize=(8,4))
                    ax.errorbar(dose_summary["concentration_value"],dose_summary["mean_reduction"],yerr=dose_summary["sd_reduction"],marker="o",capsize=4)
                    ax.axhline(0,color="gray",linestyle="--")
                    ax.set(title=f"{agent_pick}: biomass change relative to control",xlabel=f"Concentration ({unit_pick})",ylabel="Biomass reduction (%)")
                    ax.grid(alpha=.25); st.pyplot(fig,use_container_width=True)
                    redfig=BytesIO(); fig.savefig(redfig,format="png",dpi=170,bbox_inches="tight"); plt.close(fig)
                    st.download_button("Download biomass reduction graph",redfig.getvalue(),f"{ecode}_{agent_pick}_biomass_reduction.png","image/png")
                    # Fit only a within-range descriptive log-dose trend when 3+ distinct positive doses exist.
                    valid = dose_summary[(dose_summary["concentration_value"]>0) & dose_summary["mean_reduction"].notna()]
                    if valid["concentration_value"].nunique() >= 3:
                        lx=np.log10(valid["concentration_value"].to_numpy(float)); yy=valid["mean_reduction"].to_numpy(float)
                        co=np.polyfit(lx,yy,1); xfit=np.linspace(lx.min(),lx.max(),100); yfit=np.polyval(co,xfit)
                        ssres=float(np.sum((yy-np.polyval(co,lx))**2)); sstot=float(np.sum((yy-yy.mean())**2)); r2=1-ssres/sstot if sstot>0 else np.nan
                        fig, ax=plt.subplots(figsize=(8,4)); ax.scatter(lx,yy,label="Observed group means"); ax.plot(xfit,yfit,linestyle="--",label="Descriptive log-dose fit (within observed range)")
                        ax.set(title="Exploratory within-range dose trend",xlabel=f"log10 concentration ({unit_pick})",ylabel="Biomass reduction (%)"); ax.grid(alpha=.25); ax.legend(); st.pyplot(fig,use_container_width=True)
                        st.caption(f"Descriptive log-dose fit only; R²={r2:.3f}. It is not a validated pharmacodynamic model and is not extrapolated beyond the observed dose range.")
                        fitbuf=BytesIO(); fig.savefig(fitbuf,format="png",dpi=170,bbox_inches="tight"); plt.close(fig)
                        st.download_button("Download within-range trend graph",fitbuf.getvalue(),f"{ecode}_{agent_pick}_within_range_fit.png","image/png")
                    else:
                        st.info("A descriptive dose-trend line will appear after at least three distinct positive concentrations with CV measurements are recorded for the same antibiotic and unit.")
                    st.download_button("Download calculated biomass response table (CSV)",csv_download(summ),f"{ecode}_biomass_response_summary.csv","text/csv")
                else:
                    st.info("To calculate biomass reduction, add at least one control CV result and one antibiotic-treated CV result. Control and treatment images should use comparable acquisition and ROI settings.")

                # Viability plotted only when there are measured numeric values; no values are inferred from CV.
                viability = dat[dat["viability_value"].notna() & dat["viability_method"].notna()].copy()
                if not viability.empty:
                    st.subheader("Independent viability endpoint")
                    st.caption("Viability is shown only from values that you entered. Different methods/units remain separate and are not converted into one another.")
                    vmethods = sorted((viability["viability_method"].astype(str)+" · "+viability["viability_unit"].fillna("").astype(str)).unique().tolist())
                    vm = st.selectbox("Viability method / unit",vmethods,key="ab_viability_pick_v2")
                    viability["method_key"] = viability["viability_method"].astype(str)+" · "+viability["viability_unit"].fillna("").astype(str)
                    vd=viability[viability["method_key"]==vm]
                    fig,ax=plt.subplots(figsize=(8,3.8))
                    for arm_name, grp in vd.groupby("arm"):
                        vals=pd.to_numeric(grp["viability_value"],errors="coerce").dropna()
                        if len(vals): ax.scatter([arm_name]*len(vals),vals,label=arm_name)
                    ax.set(title="Measured viability by experimental group",ylabel=vm); ax.tick_params(axis="x",rotation=15); ax.grid(axis="y",alpha=.25)
                    st.pyplot(fig,use_container_width=True)
                    vb=BytesIO(); fig.savefig(vb,format="png",dpi=170,bbox_inches="tight"); plt.close(fig)
                    st.download_button("Download viability comparison graph",vb.getvalue(),f"{ecode}_viability_comparison.png","image/png")
                st.download_button("Download all replicate records (CSV)",csv_download(dat),f"{ecode}_antibiotic_effect_records.csv","text/csv")

    with tab_literature:
        st.subheader("Literature-informed evidence check")
        ldf = df_query("SELECT record_id AS 'Record', organism AS Organism, agents AS Agents, biofilm_context AS Context, readouts AS Readouts, finding AS Finding, data_readiness AS 'Data readiness', url AS URL FROM treatment_literature ORDER BY record_id")
        pred_org = st.selectbox("Organism",["Staphylococcus aureus","Escherichia coli","Candida albicans"],key="ab_lit_compare_org_v2")
        pred_agent = st.text_input("Antibiotic / antifungal to investigate",key="ab_lit_compare_agent_v2")
        if pred_agent.strip():
            mask = ldf["Organism"].str.contains(pred_org,case=False,na=False) & ldf["Agents"].str.contains(pred_agent.strip(),case=False,na=False,regex=False)
            matches = ldf[mask]
            if matches.empty:
                st.info("No matching curated record was found. That means the current compact library has no matching entry; it does not mean the agent is ineffective.")
            else:
                st.dataframe(matches[["Record","Organism","Agents","Context","Readouts","Finding","Data readiness"]],use_container_width=True,hide_index=True)
                st.caption("Evidence records are shown with the original assay and biofilm context. Values from different endpoints, stages or organisms are not pooled.")
        st.markdown("**When can the app estimate from literature?** Only when at least three distinct concentrations are available from one study, for the same organism, agent, endpoint, concentration unit, endpoint unit, exposure time and biofilm age. Estimates are linear interpolation within the measured range only; no extrapolation or cross-study pooling is allowed.")
        lit_points = df_query("""SELECT p.record_id,p.organism,p.agent,p.endpoint,p.concentration_value,p.concentration_unit,
                                      p.numeric_value,p.value_unit,p.exposure_hours,p.biofilm_age_hours,p.source_locator,
                                      p.strain_model,p.assay_method,p.comparator,p.standard_deviation,l.reference,l.url
                               FROM treatment_literature_points p
                               JOIN treatment_literature l ON l.record_id=p.record_id
                               WHERE p.concentration_value IS NOT NULL AND p.numeric_value IS NOT NULL
                                 AND p.concentration_unit IS NOT NULL AND p.value_unit IS NOT NULL AND p.comparator IN ('=','approximately')""")
        eligible_lit = []
        if not lit_points.empty:
            group_keys = ["record_id","organism","agent","endpoint","concentration_unit","value_unit","exposure_hours","biofilm_age_hours","strain_model","assay_method","comparator"]
            for key, grp in lit_points.groupby(group_keys, dropna=False):
                grp = grp.copy()
                grp["concentration_value"] = pd.to_numeric(grp["concentration_value"], errors="coerce")
                grp["numeric_value"] = pd.to_numeric(grp["numeric_value"], errors="coerce")
                grp = grp.dropna(subset=["concentration_value","numeric_value"]).sort_values("concentration_value")
                grp = grp.groupby("concentration_value", as_index=False).agg(
                    numeric_value=("numeric_value","mean"), standard_deviation=("standard_deviation","first"), source_locator=("source_locator", lambda v: "; ".join(sorted(set(str(x) for x in v.dropna() if str(x).strip())))),
                    reference=("reference","first"), url=("url","first")
                )
                if grp["concentration_value"].nunique() >= 3:
                    eligible_lit.append((key,grp))
        if eligible_lit:
            labels = [f"{k[0]} · {k[1]} · {k[2]} · {k[3]} ({k[4]}) · {k[8] or 'model not specified'} · {k[10]}" for k,g in eligible_lit]
            lit_pick = st.selectbox("Compatible published dataset", labels, key="ab_lit_interpolation_dataset_v1")
            key, chosen_lit = eligible_lit[labels.index(lit_pick)]
            min_c = float(chosen_lit["concentration_value"].min())
            max_c = float(chosen_lit["concentration_value"].max())
            target_c = st.number_input("Concentration to estimate (within published range)", min_value=min_c, max_value=max_c,
                                       value=float((min_c+max_c)/2), key="ab_lit_interpolation_target_v1", format="%.6g")
            estimate = float(np.interp(float(target_c), chosen_lit["concentration_value"].to_numpy(float), chosen_lit["numeric_value"].to_numpy(float)))
            st.metric("Within-study interpolated estimate", f"{estimate:.4g} {key[5]}")
            st.caption(f"Source: {chosen_lit['reference'].iloc[0]} · {key[3]} · model: {key[8] or 'not specified'} · assay: {key[9] or 'not specified'} · exposure {key[6] if pd.notna(key[6]) else 'not reported'} h · biofilm age {key[7] if pd.notna(key[7]) else 'not reported'} h. This is simple linear interpolation, not an independently validated pharmacodynamic prediction or confidence interval. Approximate digitized values produce an approximate estimate only.")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8,3.6))
            yerr = pd.to_numeric(chosen_lit["standard_deviation"],errors="coerce").to_numpy(float)
            ax.errorbar(chosen_lit["concentration_value"], chosen_lit["numeric_value"], yerr=yerr, marker="o", capsize=3, label="Published numeric points ± reported SD")
            ax.scatter([float(target_c)],[estimate],marker="x",s=90,label="Interpolated estimate")
            ax.set(xlabel=f"Concentration ({key[4]})", ylabel=f"Reported endpoint ({key[5]})", title="Within-study literature interpolation")
            ax.grid(alpha=.25); ax.legend(); st.pyplot(fig,use_container_width=True)
            estbuf=BytesIO(); fig.savefig(estbuf,format="png",dpi=170,bbox_inches="tight"); plt.close(fig)
            st.download_button("Download literature interpolation graph",estbuf.getvalue(),"MicroScope360_literature_interpolation.png","image/png")
        else:
            st.info("No compatible published concentration-response dataset is currently available in the compact seed library. Add at least three exact numeric points from a single paper's figure/table, including concentration, endpoint, exposure, biofilm age, strain/model and assay where reported. The app will not invent values or combine incompatible conditions.")
        st.markdown("**Transport connection:** the selected experiment can be linked in Biofilm Transport Simulation. Measured CV coverage can contextualize geometry, but it is not translated automatically into permeability or diffusion coefficient.")

    with tab_export:
        st.subheader("Treatment research data and audit trail")
        for title, query, filename in [
            ("Experiments","SELECT * FROM antibiotic_experiments ORDER BY created_at","MicroScope360_antibiotic_experiments.csv"),
            ("Replicate measurements","SELECT * FROM antibiotic_effect_measurements ORDER BY id","MicroScope360_antibiotic_effect_measurements.csv"),
            ("Literature references","SELECT * FROM treatment_literature ORDER BY record_id","MicroScope360_treatment_literature.csv"),
            ("Published numeric observations","SELECT * FROM treatment_literature_points ORDER BY id","MicroScope360_treatment_literature_points.csv")]:
            data = df_query(query)
            st.write(f"**{title} · {len(data)} records**")
            st.download_button(f"Download {title} CSV",csv_download(data),filename,"text/csv",key=f"treat_export_{filename}")
        with st.expander("Delete a treatment experiment and its linked replicate records"):
            exp_rows = rows("SELECT experiment_code,organism FROM antibiotic_experiments ORDER BY experiment_code")
            if exp_rows:
                exp_del_map = {f"{r['experiment_code']} · {r['organism']}":r['experiment_code'] for r in exp_rows}
                exp_del_label = st.selectbox("Experiment to delete",list(exp_del_map),key="ab_delete_experiment_v2")
                confirm_del = st.checkbox("I understand that linked replicate records will also be deleted.",key="ab_confirm_delete_v2")
                if st.button("Delete selected experiment",disabled=not confirm_del,key="ab_delete_button_v2"):
                    execute("DELETE FROM antibiotic_experiments WHERE experiment_code=?",(exp_del_map[exp_del_label],))
                    st.success("Experiment and linked replicate rows deleted.")
                    st.rerun()
        measurement_rows = rows("SELECT id,experiment_code,arm,agent,replicate FROM antibiotic_effect_measurements ORDER BY id DESC")
        if measurement_rows:
            with st.expander("Delete one incorrect replicate record"):
                measure_map = {f"#{r['id']} · {r['experiment_code']} · {r['arm']} · {r.get('agent') or 'control'} · {r['replicate']}":int(r['id']) for r in measurement_rows}
                measure_label = st.selectbox("Replicate record",list(measure_map),key="ab_delete_measurement_v2")
                measure_confirm = st.checkbox("Confirm deletion of this single replicate",key="ab_delete_measurement_confirm_v2")
                if st.button("Delete replicate record",disabled=not measure_confirm,key="ab_delete_measurement_button_v2"):
                    execute("DELETE FROM antibiotic_effect_measurements WHERE id=?",(measure_map[measure_label],))
                    st.success("Replicate record deleted and database backup synchronized.")
                    st.rerun()
        st.caption("The Hugging Face bucket stores a compressed copy of the main SQLite database. CSV exports provide additional portable copies; they are not the primary persistence mechanism.")

    with tab_catalogue:
        st.subheader("Treatment catalogue")
        st.caption("A reusable inventory of preparations and controls. These catalogue entries describe materials/conditions; they are not experimental-effect results until attached to a registered experiment.")
        with st.form("treatment_add_form_integrated_v1", clear_on_submit=True):
            name = st.text_input("Treatment / preparation name *")
            cat = st.selectbox("Category", ["Probiotic","Antibiotic","Control","Other"])
            c1,c2 = st.columns(2)
            with c1:
                concentration = st.text_input("Concentration and unit")
            with c2:
                duration = st.text_input("Exposure duration")
            details = st.text_area("Preparation, batch, reference or notes")
            add_treatment = st.form_submit_button("Save treatment catalogue entry", type="primary")
        if add_treatment:
            if name.strip():
                execute("INSERT INTO treatments(name,category,concentration,duration,details) VALUES(?,?,?,?,?)",
                        (name.strip(),cat,concentration.strip(),duration.strip(),details.strip()))
                st.success("Treatment catalogue entry saved to the Hugging Face-backed research database.")
                st.rerun()
            else:
                st.error("Treatment name is required.")
        tdf = df_query("SELECT id AS ID,name AS Name,category AS Category,concentration AS Concentration,duration AS Duration,details AS Details,created_at AS 'Created at' FROM treatments ORDER BY id DESC")
        if tdf.empty:
            st.info("No treatment catalogue entries yet. Add commonly used antibiotics, probiotics, controls or other preparations above.")
        else:
            st.dataframe(tdf,use_container_width=True,hide_index=True)
            st.download_button("Download treatment catalogue CSV",csv_download(tdf),"MicroScope360_treatment_catalogue.csv","text/csv")
            delete_id = st.selectbox("Treatment entry to delete",tdf["ID"].astype(int).tolist(),key="treatment_catalogue_delete_id_v1")
            confirm_treatment_delete = st.checkbox("Confirm deletion of this catalogue entry",key="treatment_catalogue_delete_confirm_v1")
            if st.button("Delete selected catalogue entry",disabled=not confirm_treatment_delete,key="treatment_catalogue_delete_button_v1"):
                execute("DELETE FROM treatments WHERE id=?",(int(delete_id),))
                st.success("Treatment catalogue entry deleted.")
                st.rerun()

# -------------------- RESULTS --------------------
elif page == "Research Results":
    st.title("Research Results & Comparison Dashboard")
    adf = df_query("""SELECT id AS 'Analysis ID',sample_id AS 'Sample ID',filename AS Image,analysis_date AS Date, organism AS Organism,treatment_group AS 'Treatment group',coverage AS 'Stained coverage (%)',um_per_pixel AS 'Image scale (µm/pixel)',roi_area_um2 AS 'ROI area (µm²)',stained_area_um2 AS 'Stained area (µm²)',roi_label AS ROI FROM analyses ORDER BY id DESC""")
    if not adf.empty:
        adf["ROI area (mm²)"] = pd.to_numeric(adf["ROI area (µm²)"],errors="coerce") / 1_000_000
        adf["Stained area (mm²)"] = pd.to_numeric(adf["Stained area (µm²)"],errors="coerce") / 1_000_000
        adf["Area calibration"] = np.where(pd.to_numeric(adf["Image scale (µm/pixel)"],errors="coerce").notna(),"Calibrated","Not calibrated")
        adf = adf.drop(columns=["ROI area (µm²)","Stained area (µm²)","Image scale (µm/pixel)"])
    if adf.empty:
        st.info("No saved analyses yet. Complete a Crystal Violet analysis and choose 'Save analysis to Research Results'.")
    else:
        st.subheader("All saved image analyses")
        st.caption("Stained coverage is a dimensionless percentage. Physical areas are displayed in mm² only when the image was calibrated; otherwise they remain blank and are marked not calibrated.")
        st.dataframe(adf,use_container_width=True,hide_index=True)
        st.download_button("Download all analysis results CSV",csv_download(adf),"BIOFILM360PZ_all_results.csv","text/csv")
        filtered = adf.copy()
        groups = sorted([g for g in filtered["Treatment group"].dropna().unique() if g])
        chosen_groups = st.multiselect("Filter treatment groups",groups,default=groups)
        filtered = filtered[filtered["Treatment group"].isin(chosen_groups)]
        filtered["Stained coverage (%)"] = pd.to_numeric(filtered["Stained coverage (%)"],errors="coerce")
        filtered = filtered.dropna(subset=["Stained coverage (%)"])
        if not filtered.empty:
            st.subheader("Ready-made comparison graphs")
            st.caption("Meaning: the mean is the average image coverage within each group; standard deviation (SD) describes spread between images; image count is the number of records. Purpose: let the app summarize group patterns automatically so you do not need to calculate them during a presentation.")
            summary = filtered.groupby("Treatment group")["Stained coverage (%)"].agg(["mean","std","count"]).reset_index()
            summary = summary.rename(columns={"mean":"Mean coverage (%)","std":"SD (%)","count":"Number of images"})
            st.dataframe(summary,use_container_width=True,hide_index=True)
            st.bar_chart(summary.set_index("Treatment group")[["Mean coverage (%)"]])
            st.subheader("Individual image comparison")
            chart = filtered.copy()
            chart["Label"] = chart["Sample ID"].fillna("Unlinked") + " · " + chart["Image"].astype(str)
            st.bar_chart(chart.set_index("Label")[["Stained coverage (%)"]])
            st.subheader("Coverage distribution by treatment group")
            st.line_chart(filtered.groupby("Treatment group")["Stained coverage (%)"].mean())
            st.caption("These are descriptive image-level comparisons. They do not replace biological replication, appropriate statistical tests or experimental controls.")
        else:
            st.info("No records match the selected groups.")
        # Analysis record management
        st.subheader("Delete an analysis record")
        aid = st.selectbox("Analysis ID to delete",adf["Analysis ID"].tolist())
        if st.button("Delete selected analysis"):
            execute("DELETE FROM analyses WHERE id=?",(int(aid),))
            st.success("Analysis deleted. Refresh the page.")

# -------------------- AI LABORATORY --------------------
elif page == "AI Laboratory":
    st.title("AI Laboratory")
    st.write("A unified workspace for image learning, biofilm segmentation, microbial morphology, exploratory transport modelling and model evaluation.")
    st.caption("All six capabilities are grouped here to keep the main navigation simple. Treatment Database links literature evidence, experimental measurements, Crystal Violet results and transport runs.")
    tabs=st.tabs(["Dataset & Model Training", "Biofilm Segmentation", "Microbial Identification", "AI Predictions", "Model Management"])
    with tabs[0]:
        st.title("AI Laboratory")
        st.write("Build labelled image datasets, train baseline image-classification models, evaluate them and save model versions.")
        st.warning("This is a research prototype. Small or biased datasets can produce misleading scores. Keep images from the same biological replicate or field of view together when splitting data to avoid data leakage.")
        task = st.selectbox("AI task", list(AI_TASKS.keys()))
        st.caption(AI_TASKS[task])
        st.subheader("1. Add labelled training images")
        with st.form("ai_add_images_form"):
            label = st.text_input("Correct label for these images", placeholder="e.g. cocci_clusters or early_mature_biofilm")
            sample_id = st.selectbox("Link to research sample (optional)", sample_options())
            files = st.file_uploader("Upload one or more images with this same label", type=["png","jpg","jpeg","tif","tiff"], accept_multiple_files=True, key="ai_dataset_upload")
            submitted = st.form_submit_button("Save labelled images")
        if submitted:
            if not label.strip():
                st.error("Enter the correct label before saving images.")
            elif not files:
                st.error("Upload at least one image.")
            else:
                saved = 0
                for f in files:
                    try:
                        im = Image.open(BytesIO(f.getvalue()))
                        im.verify()
                        execute("INSERT INTO ai_images(task,label,filename,image_blob,sample_id) VALUES(?,?,?,?,?)",
                                (task, label.strip(), f.name, f.getvalue(), None if sample_id == "Not linked" else sample_id))
                        saved += 1
                    except Exception:
                        st.warning(f"Skipped unreadable image: {f.name}")
                st.success(f"Saved {saved} labelled image(s).")
        data = df_query("SELECT id,task,label,filename,sample_id,created_at FROM ai_images WHERE task=? ORDER BY id DESC", (task,))
        st.subheader("2. Dataset overview")
        if data.empty:
            st.info("No labelled images saved for this task yet.")
        else:
            counts = data.groupby("label").size().rename("images").reset_index()
            st.dataframe(counts, use_container_width=True, hide_index=True)
            st.caption(f"Total labelled images for this task: {len(data)}")
            with st.expander("View saved image records"):
                st.dataframe(data, use_container_width=True, hide_index=True)
            delete_id = st.number_input("Image record ID to delete (0 = none)", min_value=0, step=1, key="ai_delete_id")
            if st.button("Delete selected image record", key="ai_delete_image"):
                if delete_id:
                    execute("DELETE FROM ai_images WHERE id=? AND task=?", (int(delete_id), task))
                    st.success("Image record deleted. Refresh the page to update the list.")
        st.subheader("3. Train and evaluate")
        st.write("The baseline uses a Random Forest classifier with resized-pixel, colour-histogram and simple texture features. It is intended as a first benchmark, not a final diagnostic model.")
        min_per_class = st.number_input("Minimum images required per label", min_value=2, max_value=20, value=4, step=1)
        if st.button("Train / retrain model", type="primary", key="train_ai_model"):
            records = rows("SELECT label,image_blob FROM ai_images WHERE task=? ORDER BY id", (task,))
            label_counts = {}
            for rec in records:
                label_counts[rec["label"]] = label_counts.get(rec["label"], 0) + 1
            eligible = {k:v for k,v in label_counts.items() if v >= int(min_per_class)}
            if len(eligible) < 2:
                st.error(f"Need at least 2 different labels, each with {int(min_per_class)} or more images. Current counts: {label_counts}")
            else:
                X, y = [], []
                skipped = 0
                for rec in records:
                    if rec["label"] not in eligible:
                        continue
                    try:
                        im = Image.open(BytesIO(rec["image_blob"]))
                        X.append(ai_feature_vector(im))
                        y.append(rec["label"])
                    except Exception:
                        skipped += 1
                if len(X) < 8:
                    st.error("Not enough readable images to train safely. Add more labelled images.")
                else:
                    X = np.asarray(X, dtype=np.float32)
                    y = np.asarray(y)
                    classes, class_counts = np.unique(y, return_counts=True)
                    if np.min(class_counts) < 3:
                        st.error("Each class needs at least 3 readable images for a basic train/test split.")
                    else:
                        test_n = max(len(classes), int(np.ceil(0.25 * len(y))))
                        if test_n >= len(y):
                            test_n = len(classes)
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=test_n, random_state=42, stratify=y
                        )
                        model = RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced", n_jobs=-1)
                        model.fit(X_train, y_train)
                        pred = model.predict(X_test)
                        acc = float(accuracy_score(y_test, pred))
                        report = classification_report(y_test, pred, output_dict=True, zero_division=0)
                        cm = confusion_matrix(y_test, pred, labels=model.classes_)
                        model_filename = f"{hashlib.sha256(task.encode()).hexdigest()[:10]}_model.joblib"
                        model_buffer = BytesIO()
                        joblib.dump(model, model_buffer)
                        model_blob = model_buffer.getvalue()
                        (MODEL_DIR / model_filename).write_bytes(model_blob)
                        metrics = {"accuracy": acc, "n_train": int(len(y_train)), "n_test": int(len(y_test)),
                                   "labels": model.classes_.tolist(), "confusion_matrix": cm.tolist(),
                                   "classification_report": report, "skipped_images": skipped,
                                   "note": "Random image-level split; validate with independent biological replicates."}
                        execute("INSERT OR REPLACE INTO ai_models(task,model_file,metrics_json,class_names,model_blob,trained_at) VALUES(?,?,?,?,?,CURRENT_TIMESTAMP)",
                                (task, model_filename, json.dumps(metrics), json.dumps(model.classes_.tolist()), model_blob))
                        st.success("Model trained and saved.")
                        st.metric("Correct classification rate on this test split", f"{acc:.1%}")
                        st.caption("Meaning: proportion of held-out test images assigned the correct label. Unit: percent (dimensionless). Purpose: a first estimate of model performance on images it did not train on; it is not proof of clinical accuracy.")
                        st.write(f"Training set: {len(y_train):,} images · Test set: {len(y_test):,} images · Classes: {len(model.classes_)}")
                        st.caption("Purpose of the confusion matrix: show which labels the model tends to confuse. Each cell is an image count, not a physical measurement.")
                        st.dataframe(pd.DataFrame(cm, index=model.classes_, columns=model.classes_), use_container_width=True)
                        report_rows=[]
                        for label_name in model.classes_:
                            item=report.get(str(label_name),{})
                            report_rows.append({"Class":str(label_name),"Precision (%)":round(100*item.get("precision",0),1),"Recall (%)":round(100*item.get("recall",0),1),"F1 score (%)":round(100*item.get("f1-score",0),1),"Test images (count)":int(item.get("support",0))})
                        st.dataframe(pd.DataFrame(report_rows),use_container_width=True,hide_index=True)
                        st.caption("Precision = how often predictions for a class were correct. Recall = how many true examples of that class were found. F1 = a combined balance of precision and recall. All three are dimensionless percentages; support is an image count.")
                        st.caption("A high score on this small random split does not prove generalisation. Final validation should use images from separate experiments, days, cultures and imaging sessions.")
        model, meta = load_ai_model(task)
        if meta:
            st.subheader("Saved model status")
            st.write(f"Last trained: {meta['trained_at']} · Model file: {meta['model_file']}")
            if meta["metrics_json"]:
                saved_metrics = json.loads(meta["metrics_json"])
                st.write(f"Saved hold-out accuracy: {saved_metrics.get('accuracy', 0):.1%}")


    with tabs[1]:
        st.title("AI Biofilm Segmentation")
        st.write("Train a pixel-level model using paired original images and manually prepared binary masks, then apply the saved model to new images.")
        st.warning("This is a research segmentation workflow. Annotated masks must be prepared and checked by a human. Segmentation quality must be validated against independent images before scientific use.")
        st.subheader("1 · Add annotated image–mask pairs")
        with st.form("seg_pair_form"):
            pair_sample = st.selectbox("Link to sample (optional)", sample_options(), key="seg_sample")
            original_file = st.file_uploader("Original microscopy / biofilm image", type=["png","jpg","jpeg","tif","tiff"], key="seg_original")
            mask_file = st.file_uploader("Reference binary mask (white = biofilm, black = background)", type=["png","jpg","jpeg","tif","tiff"], key="seg_mask")
            seg_notes = st.text_input("Annotation notes")
            add_pair = st.form_submit_button("Save annotated pair")
        if add_pair:
            if not original_file or not mask_file:
                st.error("Upload both the original image and its reference mask.")
            else:
                try:
                    oi = Image.open(BytesIO(original_file.getvalue())).convert("RGB")
                    mi = Image.open(BytesIO(mask_file.getvalue())).convert("L")
                    if oi.size != mi.size:
                        st.error("The original image and mask must have exactly the same dimensions.")
                    else:
                        execute("INSERT INTO ai_segmentation_pairs(filename,sample_id,image_blob,mask_blob,notes) VALUES(?,?,?,?,?)",
                                (original_file.name, None if pair_sample=="Not linked" else pair_sample,
                                 original_file.getvalue(), mask_file.getvalue(), seg_notes))
                        st.success("Annotated image–mask pair saved.")
                except Exception as ex:
                    st.error(f"Could not read the image pair: {ex}")
        pairs = rows("SELECT id,filename,sample_id,notes,created_at FROM ai_segmentation_pairs ORDER BY id DESC")
        st.subheader("2 · Annotation dataset")
        if pairs:
            st.dataframe(pd.DataFrame(pairs), use_container_width=True, hide_index=True)
            pair_id = st.selectbox("Pair record to remove (0 = keep all)", [0]+[int(x["id"]) for x in pairs])
            if st.button("Delete selected annotation pair") and pair_id:
                execute("DELETE FROM ai_segmentation_pairs WHERE id=?", (int(pair_id),))
                st.success("Annotation pair deleted. Refresh to update the list.")
        else:
            st.info("No annotated pairs saved. Add at least three independent image–mask pairs before training a basic model.")
        st.subheader("3 · Train pixel classifier")
        st.caption("The baseline uses RGB, HSV and grayscale pixel features with a Random Forest. It is not a deep neural network and does not infer unseen biology reliably from a tiny dataset.")
        max_side = st.select_slider("Maximum training image side (pixels)", options=[64,96,128,160,192], value=128)
        if st.button("Train / retrain segmentation model", type="primary"):
            if len(pairs) < 3:
                st.error("At least three annotated pairs are required for a basic train/test split. More diverse independent images are strongly recommended.")
            else:
                try:
                    from sklearn.ensemble import RandomForestClassifier as RFC
                    from sklearn.metrics import accuracy_score, jaccard_score, f1_score
                    rng = np.random.default_rng(42)
                    train_X, train_y, test_X, test_y = [], [], [], []
                    order = np.arange(len(pairs)); rng.shuffle(order)
                    n_test = max(1, int(round(len(order)*0.25)))
                    test_set = set(order[:n_test].tolist())
                    for idx, pair in enumerate(pairs):
                        rr = rows("SELECT image_blob,mask_blob FROM ai_segmentation_pairs WHERE id=?", (pair["id"],))[0]
                        oi = Image.open(BytesIO(rr["image_blob"])).convert("RGB")
                        ma = Image.open(BytesIO(rr["mask_blob"])).convert("L")
                        scale = min(1.0, float(max_side)/max(oi.size))
                        size = (max(1,int(oi.width*scale)), max(1,int(oi.height*scale)))
                        oi = oi.resize(size, Image.Resampling.BILINEAR)
                        ma = ma.resize(size, Image.Resampling.NEAREST)
                        rgb_a = np.asarray(oi, dtype=np.float32)/255.0
                        hsv_a = np.asarray(oi.convert("HSV"), dtype=np.float32)/255.0
                        gray_a = np.asarray(oi.convert("L"), dtype=np.float32)[...,None]/255.0
                        feats = np.concatenate([rgb_a,hsv_a,gray_a],axis=2).reshape(-1,7)
                        labels = (np.asarray(ma).reshape(-1)>127).astype(np.uint8)
                        pick = rng.choice(len(labels), size=min(5000,len(labels)), replace=False)
                        feats, labels = feats[pick], labels[pick]
                        if idx in test_set:
                            test_X.append(feats); test_y.append(labels)
                        else:
                            train_X.append(feats); train_y.append(labels)
                    if not train_X or not test_X:
                        st.error("Could not form training and testing sets. Add more annotated pairs.")
                    else:
                        Xtr=np.concatenate(train_X); ytr=np.concatenate(train_y)
                        Xte=np.concatenate(test_X); yte=np.concatenate(test_y)
                        if len(np.unique(ytr))<2:
                            st.error("Training masks must contain both foreground (white) and background (black) pixels.")
                        else:
                            seg_model=RFC(n_estimators=160, max_depth=18, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
                            seg_model.fit(Xtr,ytr)
                            yp=seg_model.predict(Xte)
                            metrics={"pixel_accuracy":float(accuracy_score(yte,yp)),
                                     "foreground_iou":float(jaccard_score(yte,yp,zero_division=0)),
                                     "foreground_f1":float(f1_score(yte,yp,zero_division=0)),
                                     "train_pairs":len(train_X),"test_pairs":len(test_X),
                                     "note":"Pixel metrics are affected by class imbalance and image sampling; validate on independent annotated experiments."}
                            buf=BytesIO(); joblib.dump(seg_model,buf); blob=buf.getvalue()
                            fname="biofilm_pixel_segmentation.joblib"
                            execute("INSERT OR REPLACE INTO ai_models(task,model_file,metrics_json,class_names,model_blob,trained_at) VALUES(?,?,?,?,?,CURRENT_TIMESTAMP)",
                                    ("AI Biofilm Segmentation",fname,json.dumps(metrics),json.dumps(["background","biofilm"]),blob))
                            (MODEL_DIR/fname).write_bytes(blob)
                            st.success("Segmentation model trained and saved.")
                            st.dataframe(pd.DataFrame([
                                {"Metric":"Pixel accuracy","Value":f"{metrics['pixel_accuracy']*100:.1f}%","Meaning":"Share of sampled test pixels classified correctly.","Purpose":"Overall segmentation agreement; can look high when background dominates."},
                                {"Metric":"Foreground intersection-over-union (IoU)","Value":f"{metrics['foreground_iou']*100:.1f}%","Meaning":"Overlap between predicted and reference biofilm masks relative to their combined area.","Purpose":"Assess how closely the predicted stained region matches the manually annotated region."},
                                {"Metric":"Foreground F1 score","Value":f"{metrics['foreground_f1']*100:.1f}%","Meaning":"Balance between correctly detected biofilm pixels and false detections/misses.","Purpose":"Summarise foreground detection performance."},
                                {"Metric":"Training image–mask pairs","Value":f"{metrics['train_pairs']} pairs","Meaning":"Number of annotated pairs used for model fitting.","Purpose":"Describe the amount of training material."},
                                {"Metric":"Test image–mask pairs","Value":f"{metrics['test_pairs']} pairs","Meaning":"Number of annotated pairs held out for evaluation.","Purpose":"Provide a basic check on unseen annotated images."}
                            ]),use_container_width=True,hide_index=True)
                            st.caption("Accuracy, IoU and F1 are dimensionless percentages. They are not physical quantities. The model still requires independent validation on separate biological experiments.")
                except Exception as ex:
                    st.error(f"Segmentation training failed: {ex}")
        st.subheader("4 · Apply saved segmentation model")
        seg_model, seg_meta = load_ai_model("AI Biofilm Segmentation")
        pred_file=st.file_uploader("Upload an image for AI segmentation", type=["png","jpg","jpeg","tif","tiff"], key="seg_prediction")
        if pred_file:
            try:
                im=Image.open(BytesIO(pred_file.getvalue())).convert("RGB")
                st.image(im, caption="Original image", use_container_width=True)
                if seg_model is None:
                    st.info("No trained segmentation model is available yet. Annotate pairs and train it above.")
                elif st.button("Segment this image", type="primary"):
                    scale=min(1.0,512/max(im.size))
                    size=(max(1,int(im.width*scale)),max(1,int(im.height*scale)))
                    small=im.resize(size,Image.Resampling.BILINEAR)
                    ra=np.asarray(small,dtype=np.float32)/255.0
                    ha=np.asarray(small.convert("HSV"),dtype=np.float32)/255.0
                    ga=np.asarray(small.convert("L"),dtype=np.float32)[...,None]/255.0
                    fx=np.concatenate([ra,ha,ga],axis=2).reshape(-1,7)
                    pred=seg_model.predict(fx).reshape(size[1],size[0]).astype(np.uint8)
                    mask=Image.fromarray(pred*255).resize(im.size,Image.Resampling.NEAREST)
                    overlay=np.asarray(im).copy(); m=np.asarray(mask)>0
                    overlay[m]=(0.65*overlay[m]+0.35*np.array([255,0,160])).astype(np.uint8)
                    st.image(mask,caption="AI mask: white = predicted biofilm",use_container_width=True)
                    st.image(overlay,caption="AI segmentation overlay",use_container_width=True)
                    pred_coverage=100*float(m.mean())
                    st.metric("Predicted biofilm-region coverage",f"{pred_coverage:.1f}%")
                    st.caption("Meaning: share of the uploaded image classified as biofilm by the trained segmentation model. Unit: percent (dimensionless). Purpose: describe the predicted image coverage; it is not a physical area or a measure of viability.")
                    ai_calibrated=st.checkbox("I know the physical image scale for this segmentation",value=False,key="ai_seg_scale_toggle")
                    if ai_calibrated:
                        ai_um_px=st.number_input("Image scale (µm/pixel)",min_value=0.0001,max_value=10000.0,value=1.0,step=0.1,format="%.4f",key="ai_seg_um_px")
                        predicted_area_mm2=float(m.sum())*(float(ai_um_px)*1e-3)**2
                        total_area_mm2=float(m.size)*(float(ai_um_px)*1e-3)**2
                        aa,bb=st.columns(2)
                        aa.metric("Predicted biofilm area",f"{predicted_area_mm2:.4g} mm²")
                        aa.caption("Meaning: calibrated physical area classified as biofilm. Purpose: compare area across images acquired with the same valid calibration method.")
                        bb.metric("Total analysed image area",f"{total_area_mm2:.4g} mm²")
                        bb.caption("Meaning: calibrated physical area of the full image. Purpose: define the image area used for the coverage calculation.")
                    else:
                        st.info("Physical biofilm area is not shown because no verified image scale was supplied. This avoids presenting pixel counts as real-world SI measurements.")
                    st.download_button("Download AI mask",image_bytes(mask),"BIOFILM360PZ_AI_mask.png","image/png")
                    st.download_button("Download AI overlay",image_bytes(Image.fromarray(overlay)),"BIOFILM360PZ_AI_overlay.png","image/png")
            except Exception as ex:
                st.error(f"Could not process image: {ex}")


    with tabs[2]:
        st.title("AI-Assisted Microbial Identification Lab")
        st.write("An educational image-screening workspace for stained smear morphology.")
        st.warning("Morphology and Gram appearance alone cannot reliably establish genus or species identity. This module provides experimental candidate patterns only; confirm using validated laboratory methods.")
        uploaded = st.file_uploader("Upload a stained smear / microscopy image", type=["png","jpg","jpeg","tif","tiff"], key="micro_id_upload")
        if uploaded:
            im = ImageOps.exif_transpose(Image.open(BytesIO(uploaded.getvalue()))).convert("RGB")
            st.image(im, caption=uploaded.name, use_container_width=True)
            st.subheader("Describe the visible microscopy context")
            c1,c2 = st.columns(2)
            with c1:
                stain = st.selectbox("Stain / method", ["Gram stain","Ziehl–Neelsen / acid-fast","Methylene blue","Lactophenol cotton blue","Other / unknown"])
                reaction = st.selectbox("Observed staining appearance", ["Gram-positive / purple","Gram-negative / pink","Acid-fast positive appearance","Not assessed / uncertain"])
            with c2:
                shape = st.selectbox("Dominant visible form", ["Cocci","Bacilli","Coccobacilli","Curved / spiral","Budding yeast","Pseudohyphae / hyphae","Mixed / unclear"])
                arrangement = st.selectbox("Arrangement", ["Clusters","Chains","Pairs","Single","Palisades","Mixed / unclear"])
            st.subheader("Morphology-based educational differential")
            candidates = []
            if shape == "Cocci" and arrangement == "Clusters" and reaction == "Gram-positive / purple":
                candidates = ["Staphylococcus-like morphology"]
            elif shape == "Cocci" and arrangement == "Chains" and reaction == "Gram-positive / purple":
                candidates = ["Streptococcus-like morphology", "Enterococcus-like morphology"]
            elif shape == "Cocci" and arrangement == "Pairs":
                candidates = ["Diplococcal morphology (multiple possible genera)"]
            elif shape in ["Bacilli","Coccobacilli"] and reaction == "Gram-negative / pink":
                candidates = ["Gram-negative bacillary morphology (multiple possible genera)"]
            elif shape == "Bacilli" and reaction == "Gram-positive / purple":
                candidates = ["Gram-positive bacillary morphology (multiple possible genera)"]
            elif shape in ["Budding yeast","Pseudohyphae / hyphae"]:
                candidates = ["Yeast / fungal morphology; consider Candida and other fungi"]
            elif shape == "Curved / spiral":
                candidates = ["Curved or spiral morphology; several unrelated genera are possible"]
            else:
                candidates = ["Insufficient morphological information for a useful candidate"]
            for item in candidates:
                st.markdown(f"- **{item}**")
            st.subheader("Optional trained-model image screening")
            trained_micro_model, trained_micro_meta = load_ai_model("Organism image classification")
            if trained_micro_model is not None:
                try:
                    scores=trained_micro_model.predict_proba(ai_feature_vector(im).reshape(1,-1))[0]
                    order=np.argsort(scores)[::-1]
                    score_rows=[{"Model label":str(trained_micro_model.classes_[i]),"Model score":f"{scores[i]:.1%}"} for i in order[:5]]
                    st.dataframe(pd.DataFrame(score_rows),use_container_width=True,hide_index=True)
                    st.caption("Meaning: each score is the model's relative support for a candidate class. Unit: percent (dimensionless). Purpose: rank possible morphology labels for human review. Scores are not calibrated diagnostic probabilities and may be unreliable outside the training data.")
                except Exception as model_error:
                    st.warning(f"The saved image model could not analyse this image: {model_error}")
            else:
                st.info("No trained organism-image classifier is registered yet. You can build one in the Dataset & Model Training workspace; the transparent morphology differential above remains available.")
            st.info("This is an educational screening aid, not a diagnosis. Morphology, Gram appearance and model scores cannot independently establish genus or species identity. Image quality, stain quality, magnification, specimen source and confirmatory tests matter.")


    with tabs[3]:
        st.title("AI Image Predictions")
        st.write("Upload a new image and run a saved model. Predictions are hypotheses for research review, not confirmed identification.")
        available = rows("SELECT task,model_file,trained_at,model_blob FROM ai_models ORDER BY task")
        trained_tasks = [r["task"] for r in available if r.get("model_blob") or (MODEL_DIR / r["model_file"]).exists()]
        if not trained_tasks:
            st.info("No trained AI model is available yet. First add labelled images and train a model in AI Laboratory.")
        else:
            task = st.selectbox("Choose trained model", trained_tasks)
            up = st.file_uploader("Upload an image to analyse", type=["png","jpg","jpeg","tif","tiff"], key="ai_prediction_upload")
            if up:
                try:
                    im = Image.open(BytesIO(up.getvalue())).convert("RGB")
                    st.image(im, caption=up.name, use_container_width=True)
                    model, meta = load_ai_model(task)
                    if model is None:
                        st.error("The model file is missing or could not be loaded. Retrain it in AI Laboratory.")
                    else:
                        vector = ai_feature_vector(im).reshape(1, -1)
                        probabilities = model.predict_proba(vector)[0]
                        order = np.argsort(probabilities)[::-1]
                        st.subheader("Model output")
                        prediction_rows=[]
                        for idx in order:
                            prediction_rows.append({"Candidate label":str(model.classes_[idx]),"Model score":f"{probabilities[idx]*100:.1f}%"})
                        st.dataframe(pd.DataFrame(prediction_rows),use_container_width=True,hide_index=True)
                        st.caption("Meaning: model score is the classifier's relative support for each candidate label. Unit: percent (dimensionless). Purpose: rank candidate labels for human review. These scores are not calibrated diagnostic probabilities and must not be presented as confirmed identity.")
                except Exception as e:
                    st.error(f"Could not analyse this image: {e}")


    with tabs[4]:
        st.title("AI Model Management & Evaluation")
        st.write("Review trained models, evaluation metrics, labels and downloadable model files.")
        models=rows("SELECT task,model_file,metrics_json,class_names,trained_at FROM ai_models ORDER BY task")
        if not models:
            st.info("No trained models saved yet. Use the Dataset & Model Training and Biofilm Segmentation workspaces inside AI Laboratory to create models.")
        else:
            for rec in models:
                with st.expander(f"{rec['task']} · trained {rec['trained_at']}", expanded=True):
                    st.write({"Model file":rec["model_file"],"Classes":rec["class_names"]})
                    if rec["metrics_json"]:
                        try: st.json(json.loads(rec["metrics_json"]))
                        except Exception: st.code(rec["metrics_json"])
                    model_blob=rows("SELECT model_blob FROM ai_models WHERE task=?",(rec["task"],))[0]["model_blob"]
                    if model_blob:
                        st.download_button("Download model file",model_blob,rec["model_file"],"application/octet-stream",key=f"download_model_{hashlib.sha256(rec['task'].encode()).hexdigest()[:8]}")
                    if st.button("Delete this saved model",key=f"delete_model_{hashlib.sha256(rec['task'].encode()).hexdigest()[:8]}"):
                        execute("DELETE FROM ai_models WHERE task=?",(rec["task"],))
                        st.success("Model removed from the registry. Refresh to update the list.")


# -------------------- IMAGE LIBRARY --------------------
elif page == "Image Library":
    st.title("Research Image Library")
    st.write("Browse, retrieve and manage image files saved from the Image Upload and microscopy workflows.")
    lib = rows("SELECT id,filename,image_type,sample_id,notes,width,height,created_at FROM image_library ORDER BY id DESC")
    if not lib:
        st.info("No images have been saved yet. Use Image Upload to add research images to this library.")
    else:
        ldf = pd.DataFrame(lib)
        st.dataframe(ldf, use_container_width=True, hide_index=True)
        ids = [int(x["id"]) for x in lib]
        chosen = st.selectbox("Choose an image record", ids)
        rec = rows("SELECT * FROM image_library WHERE id=?", (int(chosen),))[0]
        im = Image.open(BytesIO(rec["image_blob"]))
        st.image(im, caption=rec["filename"], use_container_width=True)
        st.download_button("Download selected original image", rec["image_blob"], rec["filename"], "application/octet-stream")
        if st.button("Delete selected image from library", type="secondary"):
            execute("DELETE FROM image_library WHERE id=?", (int(chosen),))
            st.success("Image record deleted. Refresh the page to update the library.")
    st.caption("Microscopy images attached to microscopy records are retained in those records and are included in the database backup.")

# -------------------- AI SEGMENTATION --------------------
# -------------------- TRANSPORT SIMULATION --------------------
# -------------------- MODEL MANAGEMENT --------------------
# -------------------- DATA MANAGEMENT --------------------
elif page == "Data Management":
    st.title("Data Management & Backups")
    st.write("Export research tables and manage the persistent database backup in your existing Hugging Face bucket.")
    hf_state = hf_database_status()
    if hf_state.get("ok"):
        st.success(f"Hugging Face database status: {hf_state.get('mode')} · last sync: {hf_state.get('last_sync') or 'initial backup pending'}")
        st.caption(f"Remote database object: {hf_state.get('key')} · local SQLite size: {hf_state.get('bytes',0):,} bytes at last sync")
    else:
        st.error(hf_state.get("message", "Hugging Face database backup is not verified."))
    if st.button("Sync complete research database to Hugging Face now", type="primary", use_container_width=True, key="force_hf_db_sync_v2"):
        if force_hf_database_sync():
            st.success("Complete SQLite database backup uploaded to Hugging Face.")
        else:
            st.error(hf_database_status().get("message", "Hugging Face sync failed."))
    for table, filename, query in [
        ("Samples","BIOFILM360PZ_samples.csv","SELECT * FROM samples"),
        ("Analyses","BIOFILM360PZ_analyses.csv","SELECT id,sample_id,filename,analysis_date,organism,treatment_group,roi_label,image_width,image_height,roi_pixels,stained_pixels,background_pixels,coverage,hue_low,hue_high,min_saturation,max_value,mean_r,mean_g,mean_b,mean_hue,mean_saturation,mean_value,mean_gray,um_per_pixel,roi_area_um2,stained_area_um2,notes FROM analyses"),
        ("Microscopy","BIOFILM360PZ_microscopy.csv","SELECT * FROM microscopy"),
        ("Treatments","BIOFILM360PZ_treatments.csv","SELECT * FROM treatments"),
        ("Organism reference","BIOFILM360PZ_organisms.csv","SELECT * FROM organism_reference"),
        ("AI dataset labels","BIOFILM360PZ_AI_dataset_labels.csv","SELECT id,task,label,filename,sample_id,created_at FROM ai_images"),
        ("AI model registry","BIOFILM360PZ_AI_model_registry.csv","SELECT task,model_file,metrics_json,class_names,trained_at FROM ai_models"),
        ("Image library index","BIOFILM360PZ_image_library.csv","SELECT id,filename,image_type,sample_id,notes,width,height,created_at FROM image_library"),
        ("AI segmentation annotations","BIOFILM360PZ_AI_segmentation_pairs.csv","SELECT id,filename,sample_id,notes,created_at FROM ai_segmentation_pairs"),
        ("Simulation history","BIOFILM360PZ_simulation_runs.csv","SELECT * FROM simulation_runs"),
        ("Antibiotic experiments","MICROSCOPE360_antibiotic_experiments.csv","SELECT * FROM antibiotic_experiments"),
        ("Antibiotic effect measurements","MICROSCOPE360_antibiotic_effect_measurements.csv","SELECT * FROM antibiotic_effect_measurements"),
        ("Treatment literature","MICROSCOPE360_treatment_literature.csv","SELECT * FROM treatment_literature"),
        ("Treatment literature numeric points","MICROSCOPE360_treatment_literature_points.csv","SELECT * FROM treatment_literature_points"),
    ]:
        data = df_query(query)
        st.download_button(f"Download {table} CSV",csv_download(data),filename,"text/csv",key=f"backup_{table}")
    with db() as con:
        db_blob = Path(DB_PATH).read_bytes()
    st.download_button("Download complete SQLite database backup",db_blob,"BIOFILM360PZ_database_backup.sqlite3","application/octet-stream")
    st.info("The app restores the SQLite research database from your existing private Hugging Face S3 bucket at startup and writes a compressed remote backup after database changes. One previous backup object is retained as a fallback. Confirm the Hugging Face status above is green before entering irreplaceable records; keep periodic CSV/SQLite exports as an additional safeguard.")


# -------------------- AI MICROBIAL IDENTIFICATION --------------------
# -------------------- VIRTUAL LABORATORY --------------------
elif page == "Virtual Laboratory":
    st.title("Virtual Laboratory")
    st.write("Open the dedicated MicroScope360 interactive practical-skills laboratory, hosted independently from the main research platform.")
    st.markdown("### MICROSCOPE360 Virtual Laboratory")
    st.link_button(
        "Open MICROSCOPE360 Virtual Laboratory",
        "https://biofilm360.github.io/MICROSCOPE360-VIRTUAL-LABORATORY/",
        type="primary",
        use_container_width=True,
    )
    st.caption("The practical simulations run in the separate application. Your main research workspace remains independent.")


# -------------------- ASSESSMENT LAB --------------------
elif page == "Assessment Lab":
    st.title("Assessment Portal")
    st.write("The examination system is hosted separately to keep research and assessment workflows independent.")
    st.markdown("### MICROSCOPE360 Examinations")
    st.write("Open the dedicated portal to sign in, take assessments, manage student accounts or review submissions according to your role.")
    st.link_button("Open MICROSCOPE360 Examination Portal", "https://microscope360-exams.streamlit.app/", type="primary", use_container_width=True)
    st.caption("You will be redirected to the separate examination application. Your research workspace and its database remain separate.")

# -------------------- MICRO-SCOPE AI ASSISTANT --------------------
elif page == "MICRO-SCOPE AI Assistant":
    st.title("MICRO-SCOPE AI Assistant")
    st.write("AI-powered study and research assistant with Gemini and Groq options. The platform's measurements remain calculated by the app; AI providers can help explain and organise results.")
    st.warning("Do not submit identifiable patient information, confidential student records, unpublished sensitive research data or API keys. Check each provider's current data terms before sending research images or data.")

    gemini_api_key = ""
    groq_api_key = ""
    try:
        gemini_api_key = st.secrets.get("GEMINI_API_KEY", "")
        groq_api_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass

    if not gemini_api_key and not groq_api_key:
        st.info("No AI provider is connected yet. Add GEMINI_API_KEY and/or GROQ_API_KEY in Streamlit Cloud → App settings → Secrets.")
        st.code('GEMINI_API_KEY = "YOUR_PRIVATE_GEMINI_KEY"\nGROQ_API_KEY = "YOUR_PRIVATE_GROQ_KEY"')
    else:
        available = []
        if gemini_api_key:
            available.append("Gemini")
        if groq_api_key:
            available.append("Groq")

        if len(available) == 2:
            provider_choice = st.selectbox(
                "AI provider",
                ["Automatic (Gemini → Groq)", "Gemini only", "Groq only"],
                help="Automatic mode tries Gemini first and uses Groq for text-only questions if Gemini is unavailable or its quota is exhausted."
            )
        elif gemini_api_key:
            provider_choice = "Gemini only"
            st.caption("Connected provider: Gemini")
        else:
            provider_choice = "Groq only"
            st.caption("Connected provider: Groq")

        question = st.text_area(
            "Ask about microbiology, microscopy, Crystal Violet measurements, PCR concepts, Ouchterlony interpretation or your research data.",
            key="micro_scope_ai_question"
        )
        uploaded = st.file_uploader(
            "Optional image (microscopy or Crystal Violet). Image questions require Gemini.",
            type=["png", "jpg", "jpeg"],
            key="micro_scope_ai_image"
        )

        if st.button("Ask MICRO-SCOPE AI", type="primary", disabled=not question.strip()):
            prompt = (
                "You are the educational assistant inside MICRO-SCOPE360. Be scientifically cautious. "
                "Do not diagnose or identify organisms from morphology alone. Do not infer cell viability "
                "from Crystal Violet staining. Distinguish measured values from hypotheses. "
                "For lab simulations, keep explanations conceptual and non-operational. User question: " + question.strip()
            )
            tried = []
            answer = None
            errors = []

            use_gemini_first = provider_choice in ("Automatic (Gemini → Groq)", "Gemini only")
            use_groq = provider_choice in ("Automatic (Gemini → Groq)", "Groq only")

            if use_gemini_first:
                if not gemini_api_key:
                    errors.append("Gemini is selected, but GEMINI_API_KEY is not configured.")
                else:
                    tried.append("Gemini")
                    try:
                        from google import genai
                        client = genai.Client(api_key=gemini_api_key)
                        if uploaded is not None:
                            image_obj = Image.open(BytesIO(uploaded.getvalue()))
                            response = client.models.generate_content(
                                model="gemini-3.8-flash",
                                contents=[prompt, image_obj]
                            )
                        else:
                            response = client.models.generate_content(
                                model="gemini-3.8-flash",
                                contents=prompt
                            )
                        answer = response.text or "The model returned no text."
                    except ImportError:
                        errors.append("Gemini SDK is not installed. Check google-genai in requirements.txt and redeploy.")
                    except Exception as exc:
                        # Keep credentials and full provider diagnostics out of the public app UI.
                        errors.append(f"Gemini was unavailable ({type(exc).__name__}).")

            if answer is None and use_groq:
                if uploaded is not None:
                    errors.append("Groq text fallback cannot analyse an uploaded image. Retry with Gemini when it is available, or remove the image for a text-only question.")
                elif not groq_api_key:
                    errors.append("Groq fallback is not configured. Add GROQ_API_KEY in Streamlit Secrets.")
                else:
                    tried.append("Groq")
                    try:
                        from groq import Groq
                        groq_client = Groq(api_key=groq_api_key)
                        completion = groq_client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are the educational assistant inside MICRO-SCOPE360. Be scientifically cautious. "
                                        "Do not diagnose or identify organisms from morphology alone. Do not infer cell viability "
                                        "from Crystal Violet staining. Distinguish measured values from hypotheses. "
                                        "For lab simulations, keep explanations conceptual and non-operational."
                                    )
                                },
                                {"role": "user", "content": question.strip()}
                            ],
                            temperature=0.3,
                            max_completion_tokens=1200
                        )
                        answer = completion.choices[0].message.content or "The model returned no text."
                    except ImportError:
                        errors.append("Groq SDK is not installed. Check groq in requirements.txt and redeploy.")
                    except Exception as exc:
                        errors.append(f"Groq was unavailable ({type(exc).__name__}).")

            if answer is not None:
                if len(tried) > 1 or (tried and tried[-1] == "Groq" and provider_choice.startswith("Automatic")):
                    st.info(f"Response provider: {tried[-1]}")
                else:
                    st.caption(f"Response provider: {tried[-1] if tried else 'AI'}")
                st.markdown(answer)
            else:
                for message in errors:
                    st.error(message)
                if provider_choice.startswith("Automatic") and not uploaded:
                    st.info("Automatic mode tried the configured providers. If both are unavailable, check their service status, model access and usage limits.")

# -------------------- ABOUT --------------------
elif page == "About the Project":
    st.title("About MICRO-SCOPE360")
    st.write("MICRO-SCOPE360 is an integrated microbiology platform for structured sample registration, Crystal Violet image segmentation, microscopy observations, organism and treatment reference records, and comparison of experimental groups.")
    st.subheader("Measurement interpretation")
    st.markdown(""" - Crystal Violet stained-area percentage is an image-derived metric and does not distinguish viable from non-viable cells. - Pixel counts can be converted to physical dimensions only when a valid image calibration is supplied. - Morphology and staining observations alone do not establish species identity. - Treatment-group graphs are descriptive and require biological replication and appropriate statistical analysis. - Cloud reference comparison is a visual similarity aid, not a trained AI model or diagnostic classifier. """)
    st.subheader("AI module and limitations")
    st.markdown(""" - AI Laboratory groups dataset training, image predictions, biofilm segmentation, microbial morphology and model management. Biofilm Transport Simulation is a separate research module linked to Crystal Violet analysis. - Baseline image classifiers and segmentation models are research prototypes, not validated diagnostic systems. Species predictions require independent reference confirmation. - Biofilm Transport Simulation provides a simplified 2D advection–diffusion exploration, not a validated CFD or pharmacokinetic model. - Avoid mixing images from the same biological replicate across training and test sets. Use independent experiments for final validation. """)
    st.caption("MICRO-SCOPE360 · Integrated microbiology, research, AI and learning platform")
