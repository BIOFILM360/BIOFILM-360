import streamlit as st
import sqlite3
import json
import csv
import hashlib
import secrets
import hmac
import random
import time
from io import BytesIO, StringIO
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFilter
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

try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_AVAILABLE = True
except Exception:
    st_canvas = None
    CANVAS_AVAILABLE = False

# ============================================================
# MICRO-SCOPE360 | Integrated microbiology, research and AI platform
# ============================================================
st.set_page_config(
    page_title="MICRO-SCOPE360",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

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

def safe_canvas_image_data(canvas_result):
    """Return canvas pixels when the component has produced them; avoid its RuntimeError."""
    if canvas_result is None:
        return None
    try:
        return canvas_result.image_data
    except (RuntimeError, AttributeError, ValueError):
        return None

# -------------------- DATABASE --------------------
def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con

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


def _lab_diagram(title, stage, step_no, total, accent="#168c8c"):
    """Small original SVG teaching illustration; not a photograph or protocol image."""
    safe_title = str(title).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe_stage = str(stage).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    width, height = 900, 230
    if title.startswith("PCR"):
        art = '<path d="M720 130 C760 75 800 185 840 130 M720 165 C760 110 800 220 840 165" fill="none" stroke="#168c8c" stroke-width="6"/><path d="M720 130 C760 185 800 75 840 130 M720 165 C760 220 800 110 840 165" fill="none" stroke="#7b68a6" stroke-width="6"/><g stroke="#8ca5a5" stroke-width="3">' + ''.join(f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y+35}"/>' for x,y in [(730,116),(750,103),(770,108),(790,133),(810,145),(830,136)]) + '</g>'
    elif title.startswith("Ouchterlony"):
        art = '<circle cx="790" cy="158" r="62" fill="#fff" stroke="#8ca5a5" stroke-width="4"/><circle cx="790" cy="158" r="10" fill="#7b68a6"/><circle cx="790" cy="108" r="8" fill="#168c8c"/><circle cx="747" cy="183" r="8" fill="#168c8c"/><circle cx="833" cy="183" r="8" fill="#168c8c"/><path d="M790 118 Q790 135 790 148 M754 179 Q770 163 782 161 M826 179 Q810 163 798 161" stroke="#d19b48" stroke-width="4" fill="none"/>'
    elif title.startswith("Gram"):
        art = '<g fill="#7253a6"><rect x="710" y="120" width="65" height="22" rx="11" transform="rotate(-25 742 131)"/><rect x="740" y="170" width="60" height="22" rx="11" transform="rotate(18 770 181)"/></g><g fill="#df7890"><circle cx="820" cy="125" r="12"/><circle cx="844" cy="145" r="12"/><circle cx="815" cy="170" r="12"/><circle cx="840" cy="190" r="12"/></g>'
    elif title.startswith("Antimicrobial"):
        art = '<circle cx="790" cy="155" r="68" fill="#f7e6c9" stroke="#9a8260" stroke-width="4"/><circle cx="760" cy="135" r="28" fill="#fff" stroke="#d19b48" stroke-width="3"/><circle cx="760" cy="135" r="8" fill="#777"/><circle cx="825" cy="170" r="22" fill="#fff" stroke="#d19b48" stroke-width="3"/><circle cx="825" cy="170" r="7" fill="#777"/><circle cx="810" cy="110" r="7" fill="#777"/>'
    elif title.startswith("Chicken-egg"):
        art = '<ellipse cx="790" cy="155" rx="54" ry="70" fill="#fffdf2" stroke="#b9a77b" stroke-width="5"/><ellipse cx="790" cy="160" rx="24" ry="30" fill="#e7b94e" stroke="#c18d31" stroke-width="3"/><path d="M765 120 Q790 95 815 120" stroke="#d9c99e" stroke-width="3" fill="none"/>'
    else:
        art = '<rect x="705" y="105" width="165" height="105" rx="12" fill="#dce9ef" stroke="#8ca5a5" stroke-width="4"/><g>' + ''.join(f'<circle cx="{725+27*c}" cy="{125+27*r}" r="8" fill="{["#168c8c","#7b68a6","#d19b48"][((r*4+c)%3)]}"/>' for r in range(3) for c in range(5)) + '</g>'
    nodes = []
    for i in range(total):
        x = 70 + i * (760 / max(total-1, 1))
        fill = accent if i < step_no else "#d9e5e5"
        nodes.append(f'<circle cx="{x:.1f}" cy="75" r="18" fill="{fill}"/><text x="{x:.1f}" y="81" text-anchor="middle" font-size="15" font-weight="700" fill="white">{i+1}</text>')
        if i < total-1:
            x2 = 70 + (i+1) * (760 / max(total-1, 1))
            nodes.append(f'<line x1="{x+22:.1f}" y1="75" x2="{x2-22:.1f}" y2="75" stroke="#9eb5b5" stroke-width="5"/>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {width} {height}"> <rect x="2" y="2" width="896" height="226" rx="22" fill="#f0f7f6" stroke="#d5e4e2" stroke-width="3"/> <text x="35" y="38" font-size="20" font-weight="700" fill="#17333a">{safe_title}</text> {''.join(nodes)} <rect x="35" y="120" width="620" height="78" rx="13" fill="white" stroke="#d5e4e2"/> <text x="55" y="151" font-size="15" fill="#607477">CURRENT CONCEPT</text> <text x="55" y="180" font-size="19" font-weight="700" fill="#17333a">{safe_stage}</text> {art} </svg>"""

LABS = {
 "PCR — DNA amplification": {
  "intro":"Explore a conventional PCR workflow from assay planning to cautious result interpretation. The simulation focuses on concepts, controls, quality and contamination prevention rather than instrument-specific operating settings.",
  "summary":"PCR results are interpreted only when the assay design, sample quality, controls and detection method are all acceptable. An amplification signal alone does not establish a clinical diagnosis or organism identity.",
  "challenges":[
   "A research question has been proposed, but the target sequence and intended use have not yet been defined. What should be clarified first?",
   "The target is known, but the sample may contain degraded or inhibitory material. What should be reviewed before interpreting any result?",
   "The assay requires primers. Which design decision is most important for target-specific amplification?",
   "The reaction plan is being assembled. Which conceptual components belong in a PCR reaction?",
   "A run is planned. Which controls are needed to evaluate successful amplification and possible contamination?",
   "Several samples will be processed. Which quality practice helps reduce carry-over contamination?",
   "You are reviewing the principle of thermal cycling. Which sequence describes the core phases?",
   "The amplification stage is complete. What is the next appropriate conceptual action?",
   "The sample shows a signal, but one control has an unexpected result. How should the finding be handled?",
   "The result is ready for documentation. What should a scientifically responsible report include?"
  ],
  "steps":[
   ("Define the target and intended question", "State the DNA target, the biological question and the intended application before choosing assay components. The target must match the question being investigated.", ["Define the target and intended question","Interpret a band before defining the target","Choose a result category before reviewing the assay"], "Establishes what the assay is designed to detect.", "Without a defined target, the result cannot be meaningfully interpreted."),
   ("Review sample identity and nucleic-acid quality", "Check sample identity, integrity and the possibility of substances that interfere with amplification. A suitable quality assessment helps distinguish a true negative from a sample-related failure.", ["Review sample identity and nucleic-acid quality","Assume every sample is suitable","Ignore possible amplification inhibitors"], "Assesses whether the input material is appropriate for the assay.", "Poor-quality or inhibitory samples can produce misleading or absent signals."),
   ("Evaluate primer specificity and assay design", "Review whether the primer pair is appropriate for the target and whether the design has been checked for likely non-specific binding. The design should be supported by suitable reference information.", ["Evaluate primer specificity and assay design","Select primers only by their label colour","Use unrelated primers for every target"], "Supports selective recognition and amplification of the intended DNA region.", "Poor design can produce non-specific products or missed targets."),
   ("Plan the conceptual reaction components", "A conventional PCR reaction conceptually includes template DNA, forward and reverse primers, nucleotides, a thermostable DNA polymerase and a compatible buffer system. The exact validated formulation belongs to the approved assay protocol.", ["Plan the conceptual reaction components","Add antibody-coated wells","Apply a counterstain to a bacterial smear"], "Ensures the reaction contains the molecular elements required for DNA synthesis.", "Omitting or substituting a required component can invalidate the reaction."),
   ("Include appropriate assay controls", "Plan a positive control, a negative control and a no-template control where appropriate. Controls help assess assay performance, contamination and interpretation of sample results.", ["Include appropriate assay controls","Skip controls when a sample is familiar","Treat every negative result as proof of target absence"], "Checks whether the assay and run behaved as expected.", "Without controls, a sample signal or lack of signal may be uninterpretable."),
   ("Apply contamination-prevention principles", "Use the laboratory's approved separation, workflow and contamination-control practices. Keep pre-amplification and post-amplification activities appropriately separated under the local SOP.", ["Apply contamination-prevention principles","Move amplified material into clean preparation areas without controls","Reuse materials without following the SOP"], "Reduces the chance of carry-over DNA contaminating the assay.", "Contamination can create false-positive signals and compromise the whole run."),
   ("Understand the thermal-cycle phases", "The conceptual cycle includes denaturation to separate DNA strands, annealing to allow primers to bind, and extension for polymerase-mediated DNA synthesis. These phases are repeated according to the validated assay design.", ["Understand the thermal-cycle phases","Perform antibody washing","Measure a bacterial inhibition zone"], "Explains how target DNA is copied through repeated cycles.", "Understanding the phases helps students interpret assay design and troubleshooting."),
   ("Select an appropriate product-detection approach", "Choose a validated downstream detection approach suited to the assay, such as an appropriate electrophoretic or real-time signal-based method. Detection must be interpreted with the assay design in mind.", ["Select an appropriate product-detection approach","Fix the bacterial smear","Read a precipitin spur"], "Connects amplification to an observable analytical signal.", "A detection method that does not match the assay can lead to incorrect conclusions."),
   ("Interpret sample findings alongside controls", "Assess the sample result only after checking control outcomes and run acceptance criteria. An unexpected control means the run may require investigation or repetition under the approved SOP.", ["Interpret sample findings alongside controls","Ignore an unexpected negative control","Report any signal as a confirmed diagnosis"], "Determines whether the run is valid enough for interpretation.", "Controls protect against false conclusions from contamination or assay failure."),
   ("Document the result and its limitations", "Record the target, assay identity, control outcomes, result, deviations and relevant limitations. Avoid claiming species identity or clinical diagnosis beyond what the validated assay supports.", ["Document the result and its limitations","Report only the strongest signal","Omit control outcomes from the report"], "Creates a traceable and transparent record of the analysis.", "Clear reporting supports reproducibility and prevents overinterpretation.")
  ]
 },
 "Ouchterlony — double immunodiffusion": {
  "intro":"Learn how soluble antigen and antibody diffuse through a gel and form visible precipitin lines where specific binding occurs in a zone of equivalence.",
  "summary":"Ouchterlony patterns are interpreted by line relationships: identity, non-identity or partial identity. The pattern must be considered alongside sample identity, controls and assay limitations.",
  "challenges":[
   "You are given a question about antigenic relationships. What should be established before preparing the comparison?",
   "The teaching model requires a gel matrix. What property makes the matrix suitable for diffusion?",
   "Several antigen samples will be compared with an antibody preparation. What should guide the well layout?",
   "The wells are planned. What must be done before samples are introduced into the conceptual model?",
   "The preparations are ready. How should their identities be handled in the simulated setup?",
   "The gel model is prepared. What physical process allows a precipitin line to form?",
   "Visible lines are present. What should be examined before classifying the pattern?",
   "Two lines merge smoothly, cross, or form a spur. What do these relationships represent?",
   "One expected line is absent. What should be reviewed before concluding that antigen is absent?",
   "The pattern has been interpreted. What should be included in the final record?"
  ],
  "steps":[
   ("Define the antigenic comparison question", "Specify which antigen preparations are being compared and what relationship the exercise is intended to assess.", ["Define the antigenic comparison question","Classify a line before identifying the samples","Assume all samples contain identical antigens"], "Sets the scientific question for the comparison.", "A clear question prevents overinterpretation of line patterns."),
   ("Understand the role of the gel matrix", "The gel provides a medium through which soluble antigen and antibody molecules can diffuse toward one another while remaining spatially separated at the start.", ["Understand the role of the gel matrix","Use an agar plate for antibiotic susceptibility","Use a smear as the diffusion matrix"], "Provides the environment for controlled molecular diffusion.", "The matrix makes the spatial relationship between reactants visible."),
   ("Plan the well arrangement", "Choose a layout that allows the antigen and antibody preparations to diffuse toward one another and permits clear comparison among samples.", ["Plan the well arrangement","Place all samples in one unlabelled well","Arrange wells without considering the comparison"], "Creates a readable spatial design for the immunodiffusion comparison.", "A clear layout helps prevent sample mix-ups and supports interpretation."),
   ("Label the sample positions", "Assign an unambiguous identity to each well position before interpreting the model. Include reference or control positions when required by the teaching design.", ["Label the sample positions","Leave wells unidentified until after reading","Swap sample labels during interpretation"], "Maintains traceability of antigen and antibody positions.", "Incorrect labels can reverse or invalidate the interpretation."),
   ("Assign antigen and antibody preparations", "Identify which preparation contains antibody and which contains each antigen sample. Keep sample identities consistent throughout the exercise.", ["Assign antigen and antibody preparations","Add DNA primers to the wells","Apply a Gram counterstain"], "Ensures that the observed line relationships are attributed to the correct preparations.", "The pattern has no useful meaning if sample identities are uncertain."),
   ("Understand diffusion and immune-complex formation", "Antigen and antibody molecules diffuse through the gel. A visible precipitate may form where specific binding occurs at an appropriate antigen-to-antibody relationship.", ["Understand diffusion and immune-complex formation","Heat-separate DNA strands","Measure a bacterial inhibition zone"], "Explains the physical and immunological basis of the precipitin line.", "This principle is essential for understanding why and where lines appear."),
   ("Observe line continuity and position", "Examine the shape, continuity and relationship of the precipitin lines rather than relying only on their presence or intensity.", ["Observe line continuity and position","Count PCR cycles","Assess colony growth on a plate"], "Captures the visual evidence needed for pattern classification.", "Careful observation reduces misclassification of related patterns."),
   ("Classify identity, non-identity or partial identity", "Identity is represented by a fused continuous line; non-identity by crossing lines; partial identity by a fused line with a spur, indicating shared and non-shared antigenic determinants.", ["Classify identity, non-identity or partial identity","Call every pattern identity","Assume no line proves antigen absence"], "Translates the line pattern into an antigenic relationship.", "Correct classification is the central interpretation of the method."),
   ("Review controls and alternative explanations", "A missing or atypical line can reflect concentration, diffusion, sample quality or technical factors. Review controls and the assay context before drawing a conclusion.", ["Review controls and alternative explanations","Conclude antigen is absent without review","Ignore sample concentration"], "Checks whether the observed pattern is reliable.", "An absent line is not automatically proof that an antigen is absent."),
   ("Document the pattern and interpretation", "Record the sample layout, observed line relationship, controls, interpretation and limitations. Preserve the distinction between an observed pattern and a broader biological conclusion.", ["Document the pattern and interpretation","Report a conclusion without describing the pattern","Discard the sample layout"], "Creates a transparent record of the immunodiffusion result.", "Documentation allows another learner or reviewer to verify the interpretation.")
  ]
 },
 "Gram staining": {
  "intro":"Practise the logic and quality checks of Gram staining. The simulation covers the sequence, differential staining principle, microscopy and cautious reporting.",
  "summary":"Gram reaction and morphology are preliminary descriptive findings. Smear quality, culture age, decolorization and microscopy affect the result; Gram appearance alone does not establish species identity.",
  "challenges":[
   "A specimen arrives for a teaching demonstration. What should be confirmed before beginning?",
   "The sample is ready for slide preparation. What kind of smear supports interpretation?",
   "The smear has been prepared. What must happen before staining proceeds?",
   "The differential staining sequence begins. Which reagent is the primary stain?",
   "The primary stain has been applied. Which reagent acts as the mordant?",
   "The smear now requires differentiation. What is the purpose of decolorization?",
   "After differentiation, what reagent provides the counterstain?",
   "The slide is ready for examination. What should be assessed microscopically?",
   "The staining appears unusually pale or uniformly purple. What quality factors should be reviewed?",
   "The observations are complete. How should the result be reported?"
  ],
  "steps":[
   ("Confirm specimen identity and suitability", "Check the specimen label, source, teaching objective and suitability for the staining exercise before interpreting any microscopic finding.", ["Confirm specimen identity and suitability","Begin staining an unidentified slide","Assume every specimen has the same expected morphology"], "Establishes traceability and context for the observation.", "An unidentified or unsuitable specimen cannot support a reliable report."),
   ("Prepare a thin, representative smear", "A thin and even smear helps produce interpretable staining and reduces overlap. Thick or uneven material can obscure cell shape and staining reaction.", ["Prepare a thin, representative smear","Apply the counterstain first","Observe an unsuitable wet preparation as a completed Gram stain"], "Creates a specimen layer suitable for differential staining and microscopy.", "Smear thickness strongly influences decolorization and visual interpretation."),
   ("Allow the preparation to dry and follow approved fixation", "The preparation must be appropriately dried and fixed according to the institution's approved teaching SOP before staining. The simulator does not replace local procedural instructions.", ["Allow the preparation to dry and follow approved fixation","Proceed with staining while the smear is wet","Skip all preparation checks"], "Helps the material remain appropriately associated with the slide during staining.", "Poor preparation can cause specimen loss, distortion or unsafe handling."),
   ("Apply the primary stain: crystal violet", "Crystal violet initially colours bacterial cells purple, regardless of their Gram classification.", ["Apply the primary stain: crystal violet","Apply safranin as the first stain","Use decolorizer as the primary stain"], "Provides the initial colour taken up by the cells.", "It establishes the starting point for the differential staining sequence."),
   ("Apply the mordant: iodine", "Iodine supports formation of a crystal-violet–iodine complex that is retained more effectively by many Gram-positive cell walls.", ["Apply the mordant: iodine","Apply immersion oil as the mordant","Add a fluorescent antibody"], "Helps retain the primary stain during the differential stage.", "Without the mordant concept, the basis of Gram differentiation is misunderstood."),
   ("Understand controlled decolorization", "The decolorization stage differentiates groups: Gram-negative cells generally lose the primary stain more readily, while Gram-positive cells generally retain it. Interpretation depends on appropriate technique under the SOP.", ["Understand controlled decolorization","Repeat crystal violet indefinitely","Skip directly to microscopy"], "Creates the differential step that separates the staining responses.", "Over- or under-decolorization can produce misleading Gram reactions."),
   ("Apply the counterstain: safranin", "Previously decolorized Gram-negative cells take up the counterstain and appear pink/red; Gram-positive cells usually remain predominantly purple.", ["Apply the counterstain: safranin","Apply iodine again as the final stain","Add an antigen-antibody conjugate"], "Makes decolorized cells visible in a contrasting colour.", "The counterstain completes the differential colour pattern."),
   ("Examine morphology and arrangement", "Assess cell shape, arrangement, staining reaction, distribution and the quality of the microscopic field. Use appropriate microscopy practice and institutional guidance.", ["Examine morphology and arrangement","Report species identity from colour alone","Ignore cell arrangement"], "Turns the stained preparation into structured descriptive observations.", "Morphology and arrangement provide context but are not definitive species identification."),
   ("Evaluate staining quality and possible errors", "Review smear thickness, preparation quality, culture age, stain quality and decolorization as possible influences on an unexpected appearance.", ["Evaluate staining quality and possible errors","Assume every unusual colour is a new organism","Ignore the quality of the preparation"], "Checks whether the visual result is technically credible.", "Quality review prevents avoidable false interpretation."),
   ("Report the Gram reaction with limitations", "Report the observed Gram reaction, morphology, arrangement and any quality limitations. Do not infer a genus or species from colour and shape alone.", ["Report the Gram reaction with limitations","Report species identity from colour alone","Omit any note about poor staining quality"], "Produces a concise, evidence-based microscopy record.", "Cautious reporting prevents descriptive findings from being mistaken for definitive identification.")
  ]
 },
 "Antimicrobial susceptibility — disk diffusion": {
  "intro":"Explore the logic of antimicrobial susceptibility testing and interpretation. This is a simulated decision pathway; clinical interpretation must use current validated standards and organism-specific breakpoints.",
  "summary":"Disk-diffusion results are interpreted using a validated method, quality-control acceptance and organism-specific breakpoints. Zone size alone is not a universal measure of clinical effectiveness.",
  "challenges":[
   "A susceptibility test is requested. What must be known about the organism and method first?",
   "The laboratory is preparing to review the test. What quality information is essential?",
   "The simulated plate and disc positions are shown. What should be checked before interpreting zones?",
   "The method requires a consistent test inoculum. What principle matters most?",
   "The plate has been processed according to an approved SOP. What should be evaluated around each disc?",
   "The zone measurements are available. What reference should be used for interpretation?",
   "A breakpoint table is available. Which factors determine the correct criteria?",
   "One result appears unusual. What should happen before reporting it?",
   "The interpretation categories have been assigned. What should be reviewed alongside them?",
   "The report is ready. What should the final result communicate?"
  ],
  "steps":[
   ("Confirm organism identity and test suitability", "The organism and test method must be appropriate for the selected standardized susceptibility method. The method and organism determine which interpretive criteria can be used.", ["Confirm organism identity and test suitability","Choose breakpoints before identifying the organism","Interpret a zone without knowing the organism"], "Ensures that the selected test and interpretation are appropriate.", "Breakpoints are not interchangeable across all organisms and methods."),
   ("Review the current validated method and quality controls", "Check the applicable laboratory standard, media and reagent quality, disc integrity and quality-control status. Follow the current approved SOP for all operational parameters.", ["Review the current validated method and quality controls","Ignore quality control","Use expired discs without documentation"], "Confirms that the test system is operating within accepted quality requirements.", "A technically invalid test can lead to incorrect susceptibility categorization."),
   ("Review the simulated plate and disc layout", "Confirm that the educational plate represents the intended organism and antimicrobial disc set, and that the positions can be identified without ambiguity.", ["Review the simulated plate and disc layout","Add PCR primers to the plate","Read antibody precipitin lines"], "Establishes which zones correspond to which antimicrobial agents.", "Mislabelled or confused discs invalidate the interpretation."),
   ("Understand inoculum standardization", "The test relies on a standardized inoculum concept so that growth density does not distort zone interpretation. Exact preparation and acceptance parameters must come from the current validated SOP.", ["Understand inoculum standardization","Use any growth density without review","Change the test method between samples"], "Supports comparability of the test conditions.", "Inoculum variation can alter zone sizes and lead to false categorization."),
   ("Assess the inhibition-zone measurements", "The clear zone around a disc is measured according to the applicable standard. The measurement must be associated with the correct antimicrobial and interpreted in context.", ["Assess the inhibition-zone measurements","Measure the colour of the disc","Count PCR amplicons"], "Converts the visible growth pattern into a standardized measurement.", "A measurement without correct identification and method context is not interpretable."),
   ("Select the current organism-specific breakpoint source", "Use the current CLSI or EUCAST criteria applicable to the organism, antimicrobial, method and reporting context. Do not mix criteria from different standards without justification.", ["Select the current organism-specific breakpoint source","Use one universal breakpoint for every organism","Guess susceptibility from the largest disc"], "Links the measured zone to a recognized interpretation framework.", "Breakpoints depend on organism-drug combinations and may be revised."),
   ("Apply the correct interpretive criteria", "Compare the measured zone with the relevant organism- and drug-specific criteria. Categories and terminology must match the chosen current standard.", ["Apply the correct interpretive criteria","Use a breakpoint from an unrelated organism","Guess the category from visual appearance"], "Translates the measurement into a standardized susceptibility category.", "Incorrect criteria can misclassify an isolate."),
   ("Investigate unusual results and QC failures", "Review unexpected phenotypes, control results, method deviations and possible technical issues. A failed quality-control result must be addressed before patient-related reporting.", ["Investigate unusual results and QC failures","Report without checking controls","Ignore an unexpected phenotype"], "Determines whether the result is reliable and whether further review is needed.", "Unresolved QC failures can make the test result invalid."),
   ("Review clinical and methodological limitations", "Consider the limits of in-vitro testing, the organism, test method and current interpretive standard. Susceptibility categories support clinical decisions but do not independently guarantee treatment success.", ["Review clinical and methodological limitations","Assume in-vitro susceptibility guarantees cure","Ignore the method used"], "Places the laboratory finding in its proper interpretive context.", "Prevents laboratory categories from being overstated as clinical outcomes."),
   ("Validate and report the result", "Record the organism, method, antimicrobial, measurement, breakpoint source, category, QC status and relevant limitations in accordance with local reporting policy.", ["Validate and report the result","Report without documenting the method","Assume the largest zone always means best treatment"], "Produces a traceable susceptibility report.", "Complete reporting supports safe interpretation, audit and reproducibility.")
  ]
 },
 "Chicken-egg inoculation — conceptual model": {
  "intro":"A biosafety-focused learning pathway covering the purpose of embryonated-egg systems, study planning, welfare oversight and interpretation. This is a non-operational simulation only; it intentionally excludes inoculation technique, route coordinates, volumes, timing and incubation parameters.",
  "summary":"Embryonated-egg systems require institutional approval, risk assessment, trained supervision and predefined welfare endpoints. This learning model does not authorize or teach real inoculation procedures.",
  "challenges":[
   "A learner is asked to explain why an embryonated-egg model might be discussed. What should be defined first?",
   "A proposed study involves biological material. What must be reviewed before any real activity?",
   "Different research questions may relate to different biological compartments. How should route concepts be considered?",
   "The model involves an organism or biological agent. What determines whether the work is permissible?",
   "A study plan is being reviewed. What should be established for welfare oversight?",
   "The simulation presents observation categories. What is the correct way to monitor outcomes?",
   "A change is observed. How should it be interpreted?",
   "The exercise has ended. What should be documented?",
   "Biological material remains after the exercise. How should it be managed?",
   "The learner is preparing a summary. What is essential to communicate about the model?"
  ],
  "steps":[
   ("Define the learning objective and model rationale", "State the educational or research question and explain why an embryonated-egg model is being discussed. Consider whether an alternative model could address the question.", ["Define the learning objective and model rationale","Begin manipulation before defining the question","Assume every model is appropriate for every question"], "Clarifies the purpose and scientific rationale for discussing the model.", "A defined objective supports ethical and scientifically relevant model selection."),
   ("Review institutional approval and risk assessment", "Any real work involving biological material requires appropriate institutional review, risk assessment, approved facilities and trained supervision. This simulator does not grant authorization.", ["Review institutional approval and risk assessment","Choose a route from convenience alone","Skip institutional biosafety review"], "Establishes whether the proposed work is permitted and appropriately controlled.", "Approval and risk review protect learners, staff, the environment and study integrity."),
   ("Compare route concepts only at a high level", "Different route concepts are associated with different biological compartments and research questions. Selection must be made only within an approved protocol; no practical route instructions are provided here.", ["Compare route concepts only at a high level","Use the same route for every research question","Choose a route without a defined endpoint"], "Connects the model concept to the scientific question without providing operational instructions.", "Route choice is a scientific and oversight decision, not a convenience choice."),
   ("Confirm model suitability and oversight", "Confirm that the model is scientifically justified, permitted by institutional oversight and supported by appropriate expertise and facilities.", ["Confirm model suitability and oversight","Assume all biological agents are harmless","Proceed without trained supervision"], "Checks that the model is appropriate and responsibly governed.", "The model must not be used outside approved institutional controls."),
   ("Define welfare monitoring and humane endpoints", "Establish predefined observation criteria, welfare considerations and stopping rules under institutional oversight before any real study begins.", ["Define welfare monitoring and humane endpoints","Observe without predefined endpoints","Ignore welfare considerations"], "Places welfare monitoring at the centre of study planning.", "Predefined endpoints reduce avoidable harm and support consistent oversight."),
   ("Understand the monitoring framework", "The conceptual workflow includes scheduled observations under the approved plan, clear documentation and escalation when predefined concerns arise. Operational details belong to the approved protocol.", ["Understand the monitoring framework","Observe without recording findings","Change criteria after seeing the outcome"], "Provides a consistent framework for evaluating the model.", "Consistent monitoring helps distinguish planned observations from unstructured impressions."),
   ("Interpret observations against controls", "Compare observations with appropriate controls and the study question. Non-specific changes should not be treated as proof of a particular agent or mechanism.", ["Interpret observations against controls","Assume any change confirms the target","Discard control observations"], "Connects observations to the study design and evidence.", "Controls help avoid attributing unrelated effects to the target."),
   ("Record outcomes and deviations", "Document observations, deviations, oversight decisions and the interpretation. Keep the record factual and distinguish observations from hypotheses.", ["Record outcomes and deviations","Leave deviations undocumented","Report only the preferred outcome"], "Creates an auditable account of what was observed.", "Transparent documentation is essential for review and reproducibility."),
   ("Follow approved biological-material management", "Any real biological materials must be handled, transported and disposed of only under the institution's approved biosafety procedures and applicable regulations.", ["Follow approved biological-material management","Dispose of materials as ordinary waste by default","Leave biological materials undocumented"], "Ensures that materials are managed under appropriate containment and policy.", "Improper disposal can create safety and environmental risks."),
   ("Communicate limitations and oversight requirements", "Summarize the model's purpose, approval context, welfare safeguards, observations and limitations. Make clear that a conceptual simulation is not a practical authorization or substitute for training.", ["Communicate limitations and oversight requirements","Present the simulation as authorization to perform the procedure","Omit welfare and approval information"], "Ensures the learning outcome is communicated responsibly.", "Clear boundaries prevent an educational model from being mistaken for an approved SOP.")
  ]
 },
 "ELISA — enzyme-linked immunosorbent assay": {
  "intro":"Follow the logic of an ELISA workflow: assay selection, binding interactions, washing, enzyme-linked detection, signal measurement and control-based interpretation.",
  "summary":"ELISA interpretation depends on assay format, specificity, controls, calibration or cutoff and validated acceptance criteria. A signal should not be interpreted in isolation.",
  "challenges":[
   "A laboratory question asks whether an antigen or antibody is being detected. What must be selected first?",
   "The format is selected. What should be reviewed about the capture component or sample?",
   "Unoccupied plate surfaces may bind material nonspecifically. What conceptual step addresses this?",
   "The target-binding stage is planned. What is the role of the specific binding partner?",
   "Unbound material may remain after binding. What is the purpose of washing?",
   "The assay needs a detectable signal. What does the enzyme-linked component provide?",
   "A substrate is associated with the enzyme label. What is the purpose of signal development?",
   "A plate reader produces values. What should the values be compared with?",
   "A sample signal is near the decision threshold. What else should be reviewed?",
   "The assay interpretation is complete. What should be included in the report?"
  ],
  "steps":[
   ("Define the assay question and select the ELISA format", "Clarify whether the assay is direct, indirect, sandwich or competitive. The target and detection arrangement differ among formats, so the format must match the analytical question.", ["Define the assay question and select the ELISA format","Choose a Gram stain format","Start signal development before defining the target"], "Aligns the assay architecture with the target being measured.", "A mismatch between assay format and question can invalidate interpretation."),
   ("Identify the capture component or sample", "Determine which antigen, antibody or sample component is immobilized or captured according to the chosen format. Keep the target and capture roles clear.", ["Identify the capture component or sample","Add a PCR extension enzyme","Apply a bacterial counterstain"], "Establishes the first specific recognition component of the assay.", "The capture arrangement determines what the assay can detect."),
   ("Understand blocking of nonspecific binding sites", "A blocking step reduces nonspecific adsorption to unoccupied plate surfaces and helps improve assay specificity.", ["Understand blocking of nonspecific binding sites","Skip directly to reading absorbance","Decolorize the plate"], "Reduces background binding unrelated to the target.", "High nonspecific background can obscure true assay differences."),
   ("Add the target-specific binding partner conceptually", "The appropriate antigen or antibody binding partner interacts with the target according to the selected ELISA format. The order of components depends on the assay design.", ["Add the target-specific binding partner conceptually","Measure inhibition zones","Allow antigens to diffuse through agar"], "Creates the specific recognition event measured by the assay.", "Specific binding is the basis of ELISA selectivity."),
   ("Understand the role of washing", "Washing removes unbound or weakly associated material between assay stages. The sequence and acceptance criteria depend on the validated assay protocol.", ["Understand the role of washing","Skip all washing steps","Add a Gram counterstain"], "Reduces background by removing material that is not specifically retained.", "Insufficient washing can produce elevated background and misleading signals."),
   ("Add the enzyme-linked detection component", "An enzyme-linked detection reagent is associated with the target-binding complex according to the assay format. Its role is to connect molecular recognition to a measurable signal.", ["Add the enzyme-linked detection component","Run thermal cycling","Measure a bacterial inhibition zone"], "Provides the enzyme activity needed for signal generation.", "The detection arrangement determines whether signal is related to target presence or amount."),
   ("Understand substrate-based signal development", "The enzyme acts on a compatible substrate to produce a measurable signal. The relationship between signal and target depends on whether the assay is direct, indirect, sandwich or competitive.", ["Understand substrate-based signal development","Apply safranin","Read a precipitin spur"], "Converts molecular recognition into an observable analytical output.", "Signal direction and strength must be interpreted according to assay design."),
   ("Measure the signal with appropriate instrumentation", "Use the validated measurement approach for the assay, such as an appropriate absorbance or other signal readout. Instrument output should be checked for quality and range.", ["Measure the signal with appropriate instrumentation","Estimate the result by eye only","Count bacterial colonies"], "Produces a quantitative or semi-quantitative signal for interpretation.", "Consistent measurement improves comparability and reduces subjective reading."),
   ("Interpret against standards and controls", "Compare the signal with the assay's calibration curve or cutoff and review positive, negative and other required controls. Apply validated acceptance criteria before assigning a result.", ["Interpret against standards and controls","Call every strong signal positive without controls","Ignore the assay cutoff"], "Determines whether the observed signal meets the assay's interpretation rules.", "Controls and calibration protect against false-positive and false-negative conclusions."),
   ("Report the result with assay limitations", "Document the assay format, target, control outcomes, calibration or cutoff, result and limitations. Avoid interpreting a signal beyond what the validated assay supports.", ["Report the result with assay limitations","Report only the strongest signal","Omit the assay cutoff and controls"], "Creates a complete and interpretable assay record.", "Transparent reporting supports quality review and responsible use of results.")
  ]
 }
}


# -------------------- NAVIGATION --------------------
logo_path = APP_DIR / "assets" / "microscope360_logo.jpg"
if logo_path.exists():
    st.sidebar.image(str(logo_path), use_container_width=True)
st.sidebar.title("🔬 MICRO-SCOPE360")
st.sidebar.caption("Integrated Microbiology · AI · Research · Learning")
page = st.sidebar.radio("Navigate", [
    "Home", "Research Sample Identification", "Image Upload", "Image Library",
    "Crystal Violet Analysis", "Microscopy & Morphology",
    "Rule-Based Image Analysis",
    "Organism Database", "Treatment Database", "Research Results",
    "AI Laboratory", "AI Predictions", "AI Segmentation",
    "Biofilm Transport Simulation", "AI Model Management",
    "Data Management", "AI Microbial Identification",
    "Virtual Laboratory", "Assessment Lab", "MICRO-SCOPE AI Assistant",
    "About the Project"
])
st.sidebar.divider()
st.sidebar.caption("AI predictions are experimental and depend on labelled training images.")

# -------------------- HOME --------------------
if page == "Home":
    st.title("🔬 MICRO-SCOPE360")
    if logo_path.exists():
        st.image(str(logo_path), use_container_width=True)
    st.subheader("Microbiology · AI Image Analysis · Virtual Laboratory · Assessment · Research")
    st.write("An integrated workspace connecting biofilm research, microscopy and morphology, experimental image analysis, AI-assisted learning, virtual laboratory simulations and controlled assessments.")
    a = rows("SELECT COUNT(*) AS n FROM samples")[0]["n"]
    b = rows("SELECT COUNT(*) AS n FROM analyses")[0]["n"]
    c = rows("SELECT COUNT(*) AS n FROM microscopy")[0]["n"]
    d = rows("SELECT COUNT(*) AS n FROM treatments")[0]["n"]
    e = rows("SELECT COUNT(*) AS n FROM ai_images")[0]["n"]
    f = rows("SELECT COUNT(*) AS n FROM ai_models")[0]["n"]
    g = rows("SELECT COUNT(*) AS n FROM image_library")[0]["n"]
    x1,x2,x3 = st.columns(3)
    x1.metric("Registered samples", a)
    x2.metric("Saved CV analyses", b)
    x3.metric("Microscopy records", c)
    y1,y2,y3 = st.columns(3)
    y1.metric("Treatment records", d)
    y2.metric("Images in library", g)
    y3.metric("AI training images", e)
    st.metric("Trained AI models", f)
    st.info("The AI Laboratory is included. Train models only after adding correctly labelled, representative images and checking class balance.")
    st.info("The platform includes the research workflow, AI dataset and training tools, segmentation workspace, prediction interface, model registry and transport simulation. Predictions remain inactive until suitable models have been trained.")
    st.subheader("Conventional image analysis · no AI required")
    st.write("Use the Rule-Based Image Analysis module to quantify visible image features such as stained-area coverage, object count, size distribution, circularity and aspect ratio. These are image measurements and morphology descriptors, not definitive organism identification.")
    st.caption("AI-assisted analysis remains a separate option and can be combined with conventional measurements later.")
    st.subheader("Recommended workflow")
    st.markdown("1. Register each sample and replicate.\n2. Upload its image.\n3. Analyse Crystal Violet images or document microscopy findings.\n4. Save results against the Sample ID.\n5. Compare treatment groups and export the data.")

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
    st.title("Crystal Violet Analysis")
    st.write("Analyse a 12-well plate (3 columns × 4 rows), calculate each well independently, or analyse a single image region. The Apple Pencil canvas supports visible freehand drawing.")
    st.warning("Crystal Violet estimates stained biomass-associated material. It does not distinguish living from dead cells and is not a direct viable-count or absolute-biomass measurement.")

    f = st.file_uploader("Upload Crystal Violet image", type=["jpg", "jpeg", "png", "tif", "tiff"], key="cv_file")
    if f:
        try:
            original = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        except Exception:
            st.error("This image could not be opened.")
            st.stop()

        W, H = original.size
        rgb = np.asarray(original)
        hsv = np.asarray(original.convert("HSV"))
        h, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        st.subheader("1 · Original image and metadata")
        c1, c2 = st.columns([2, 1])
        c1.image(original, use_container_width=True)
        c2.write({"File": f.name, "Width": f"{W:,} px", "Height": f"{H:,} px", "Total pixels": f"{W*H:,}", "File size": f"{len(f.getvalue()):,} bytes"})

        st.subheader("2 · Choose the analysis layout")
        analysis_layout = st.radio(
            "Analysis mode",
            ["12-well plate (3 × 4)", "Single image / custom ROI"],
            horizontal=True,
            key="cv_analysis_layout"
        )

        # The threshold controls are shared by all wells so measurements are comparable.
        st.subheader("3 · Crystal Violet detection settings")
        st.caption("Adjust these settings using representative images and controls. Keep settings consistent across images that you intend to compare.")
        q1, q2, q3 = st.columns(3)
        with q1:
            hue_range = st.slider("Violet hue range (Pillow HSV 0–255)", 0, 255, (175, 235), key="cv_hue")
        with q2:
            min_sat = st.slider("Minimum colour saturation", 0, 255, 35, key="cv_sat")
        with q3:
            max_bright = st.slider("Maximum brightness", 0, 255, 255, key="cv_bright")

        colour_mask = (h >= hue_range[0]) & (h <= hue_range[1]) & (sat >= min_sat) & (val <= max_bright)

        # ------------------------------------------------------------
        # 12-WELL GRID: 3 columns × 4 rows, each well measured separately
        # ------------------------------------------------------------
        well_records = []
        selected_roi_label = "Whole image"
        selected_roi_mask = np.ones((H, W), dtype=bool)
        well_masks = {}
        selected_well_no = 1
        pencil_mask_full = None

        if analysis_layout == "12-well plate (3 × 4)":
            st.subheader("4 · Configure the 12-well grid")
            st.caption("Adjust the outer grid boundaries to the centres of the first and last wells. The well-size slider controls the radius of every circular analysis region.")
            gx1, gx2 = st.columns(2)
            with gx1:
                x_bounds = st.slider("Horizontal grid boundaries (%)", 0, 100, (12, 88), key="cv_grid_x_bounds")
            with gx2:
                y_bounds = st.slider("Vertical grid boundaries (%)", 0, 100, (10, 90), key="cv_grid_y_bounds")
            radius_pct = st.slider("Well radius (% of centre-to-centre spacing)", 15, 48, 38, key="cv_well_radius")

            if x_bounds[1] <= x_bounds[0] or y_bounds[1] <= y_bounds[0]:
                st.error("Grid boundaries are invalid. Move the right/bottom boundary beyond the left/top boundary.")
                st.stop()

            x_centres = np.linspace(W*x_bounds[0]/100 + (W*(x_bounds[1]-x_bounds[0])/100)/6,
                                    W*x_bounds[1]/100 - (W*(x_bounds[1]-x_bounds[0])/100)/6, 3)
            y_centres = np.linspace(H*y_bounds[0]/100 + (H*(y_bounds[1]-y_bounds[0])/100)/8,
                                    H*y_bounds[1]/100 - (H*(y_bounds[1]-y_bounds[0])/100)/8, 4)
            x_spacing = float(np.mean(np.diff(x_centres))) if len(x_centres) > 1 else W/3
            y_spacing = float(np.mean(np.diff(y_centres))) if len(y_centres) > 1 else H/4
            radius = max(2, int(min(x_spacing, y_spacing) * radius_pct / 100))

            # Build one circular mask per well at original-image resolution.
            yy, xx = np.ogrid[:H, :W]
            well_number = 1
            for row_idx, cy in enumerate(y_centres):
                for col_idx, cx in enumerate(x_centres):
                    circle = ((xx-cx)**2 + (yy-cy)**2) <= radius**2
                    well_masks[well_number] = circle
                    well_number += 1

            selected_well_no = st.slider("Select well", 1, 12, 1, key="cv_selected_well_slider")
            selected_row = (selected_well_no-1)//3 + 1
            selected_col = (selected_well_no-1)%3 + 1
            st.info(f"Selected: Well {selected_well_no:02d} · Row {selected_row}, Column {selected_col}. The Apple Pencil ROI, if drawn, applies to this well only; the other 11 wells retain their circular regions.")

            # Draw a grid preview at a device-friendly size.
            display_scale = min(1000/W, 760/H, 1.0)
            display_w, display_h = max(1, int(W*display_scale)), max(1, int(H*display_scale))
            grid_preview = original.resize((display_w, display_h), Image.Resampling.LANCZOS).convert("RGB")
            gd = ImageDraw.Draw(grid_preview)
            for n, circle in well_masks.items():
                r = n-1
                cy, cx = y_centres[r//3], x_centres[r%3]
                sx, sy = display_w/W, display_h/H
                bbox = ((cx-radius)*sx, (cy-radius)*sy, (cx+radius)*sx, (cy+radius)*sy)
                colour = "#ffcc00" if n == selected_well_no else "#00d4ff"
                width = 4 if n == selected_well_no else 2
                gd.ellipse(bbox, outline=colour, width=width)
                label_pos = (cx*sx-8, cy*sy-9)
                gd.text(label_pos, str(n), fill=colour, stroke_width=1, stroke_fill="#111111")
            st.image(grid_preview, caption="12-well grid preview · yellow = selected well · cyan = other wells", use_container_width=True)

            st.subheader("5 · Apple Pencil / touch ROI for the selected well")
            if not CANVAS_AVAILABLE:
                st.error("The drawing canvas is unavailable. Confirm that streamlit-drawable-canvas is in requirements.txt and that deployment completed successfully.")
            else:
                st.caption("Choose ‘Freehand’. Draw a continuous closed outline around the area inside the selected well. Your stroke is visible on the canvas while you draw. Close the outline by bringing the Pencil back to its starting point. The enclosed area becomes the custom ROI for this well.")
                canvas_bg = grid_preview.copy()
                canvas_key = f"cv_pencil_well_{hashlib.sha256(f.getvalue()).hexdigest()[:10]}_{selected_well_no}"
                cr = st_canvas(
                    fill_color="rgba(255, 0, 180, 0.18)",
                    stroke_width=3,
                    stroke_color="#ff00b4",
                    background_image=canvas_bg,
                    update_streamlit=True,
                    height=display_h,
                    width=display_w,
                    drawing_mode="freedraw",
                    display_toolbar=True,
                    key=canvas_key,
                )

                # Convert the freehand outline into a filled ROI. The canvas itself
                # renders the Pencil stroke live; this server-side step interprets
                # the completed closed outline for quantitative analysis.
                canvas_pixels = safe_canvas_image_data(cr)
                if canvas_pixels is not None:
                    drawn_rgb = canvas_pixels[:, :, :3].astype(np.int16)
                    base_rgb = np.asarray(canvas_bg).astype(np.int16)
                    stroke_pixels = np.max(np.abs(drawn_rgb-base_rgb), axis=2) > 35
                    if int(stroke_pixels.sum()) > 12:
                        edge_img = Image.fromarray((stroke_pixels*255).astype(np.uint8), mode="L")
                        edge_img = edge_img.filter(ImageFilter.MaxFilter(5))
                        flood_img = edge_img.copy()
                        # Start flood-fill from the least occupied canvas corner.
                        corners = [(0, 0), (display_w-1, 0), (0, display_h-1), (display_w-1, display_h-1)]
                        corner = min(corners, key=lambda pt: flood_img.getpixel(pt))
                        ImageDraw.floodfill(flood_img, corner, 128, thresh=0)
                        filled_small = np.asarray(flood_img) != 128
                        if int(filled_small.sum()) > max(30, int(stroke_pixels.sum() * 1.5)):
                            filled_image = Image.fromarray((filled_small*255).astype(np.uint8), mode="L")
                            pencil_mask_full = np.asarray(filled_image.resize((W, H), Image.Resampling.NEAREST)) > 0
                            pencil_mask_full &= well_masks[selected_well_no]
                            if int(pencil_mask_full.sum()) > 30:
                                selected_roi_mask = pencil_mask_full
                                selected_roi_label = f"Apple Pencil ROI · Well {selected_well_no:02d}"
                                st.success(f"Pencil ROI recognised for Well {selected_well_no:02d}: {int(selected_roi_mask.sum()):,} pixels.")
                                pencil_preview = Image.fromarray((selected_roi_mask*255).astype(np.uint8), mode="L")
                                st.image(pencil_preview, caption="Applied Pencil ROI · white = selected analysis area", use_container_width=True)
                            else:
                                st.warning("The drawn shape is outside the selected well or too small. Redraw it inside the yellow circle.")
                        else:
                            st.info("Your Pencil line is visible. Close the outline completely to create a filled analysis shape.")
                    else:
                        st.info("Draw with Apple Pencil or finger. The line appears directly on the canvas as you move; close the outline to apply it as the selected ROI.")

            # Analyse all 12 wells independently. Only the selected well can
            # receive the optional Pencil ROI; remaining wells use their circles.
            for well_no in range(1, 13):
                roi_for_well = well_masks[well_no].copy()
                roi_label = f"Well {well_no:02d} circular ROI"
                if well_no == selected_well_no and pencil_mask_full is not None and int(pencil_mask_full.sum()) > 30:
                    roi_for_well = pencil_mask_full.copy()
                    roi_label = f"Well {well_no:02d} Apple Pencil ROI"
                detected_for_well = colour_mask & roi_for_well
                roi_count = int(roi_for_well.sum())
                stained_count = int(detected_for_well.sum())
                well_coverage = 100.0*stained_count/roi_count if roi_count else 0.0
                well_records.append({
                    "Well": f"Well {well_no:02d}",
                    "Row": (well_no-1)//3+1,
                    "Column": (well_no-1)%3+1,
                    "ROI type": roi_label,
                    "ROI pixels": roi_count,
                    "Stained pixels": stained_count,
                    "Background pixels": roi_count-stained_count,
                    "Stained coverage (%)": round(well_coverage, 3),
                })

            results_df = pd.DataFrame(well_records)
            st.subheader("6 · Individual well measurements")
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            avg_coverage = float(results_df["Stained coverage (%)"].mean()) if not results_df.empty else 0.0
            st.metric("Mean coverage across 12 wells", f"{avg_coverage:.2f}%")

            # Visualise selected well's detected mask and overlay.
            selected_mask = well_masks[selected_well_no].copy()
            if pencil_mask_full is not None and int(pencil_mask_full.sum()) > 30:
                selected_mask = pencil_mask_full.copy()
            selected_detected = colour_mask & selected_mask
            selected_mask_image = Image.fromarray(np.where(selected_detected, 0, 255).astype(np.uint8), mode="L")
            selected_overlay = rgb.copy()
            selected_overlay[selected_detected] = (255, 30, 180)
            v1, v2, v3 = st.columns(3)
            v1.image(original, caption="Original image", use_container_width=True)
            v2.image(selected_mask_image, caption=f"Well {selected_well_no:02d} mask · black = stained", use_container_width=True)
            v3.image(selected_overlay, caption=f"Well {selected_well_no:02d} detection overlay", use_container_width=True)

            st.subheader("7 · Save and export the 12-well results")
            sid = st.selectbox("Link results to Sample ID", sample_options(), key="cv_sample_link")
            analysis_note = st.text_input("Analysis notes (optional)", key="cv_analysis_note")
            st.download_button("Download 12-well measurements CSV", csv_download(results_df), "BIOFILM360PZ_12_well_results.csv", "text/csv")
            if st.button("Save all 12 well results to Research Results", type="primary", key="save_all_wells"):
                sample = rows("SELECT organism,treatment_group FROM samples WHERE sample_id=?", (sid,))[0] if sid != "Not linked" else {}
                digest = hashlib.sha256(f.getvalue()).hexdigest()
                for rec in well_records:
                    well_no = int(rec["Well"].split()[-1])
                    roi_for_well = well_masks[well_no].copy()
                    if well_no == selected_well_no and pencil_mask_full is not None and int(pencil_mask_full.sum()) > 30:
                        roi_for_well = pencil_mask_full.copy()
                    detected_for_well = colour_mask & roi_for_well
                    roi_count = int(roi_for_well.sum())
                    stained_count = int(detected_for_well.sum())
                    stained_rgb = rgb[detected_for_well]
                    stained_hsv = hsv[detected_for_well]
                    gray_values = np.asarray(original.convert("L"))[detected_for_well]
                    mean_rgb = stained_rgb.mean(axis=0) if stained_count else np.zeros(3)
                    mean_hsv = stained_hsv.mean(axis=0) if stained_count else np.zeros(3)
                    mean_gray = float(gray_values.mean()) if stained_count else 0.0
                    well_mask_img = Image.fromarray(np.where(detected_for_well, 0, 255).astype(np.uint8), mode="L")
                    well_overlay = rgb.copy()
                    well_overlay[detected_for_well] = (255, 30, 180)
                    well_roi_label = rec["ROI type"]
                    execute("""INSERT INTO analyses (sample_id,filename,image_hash,analysis_date,organism,treatment_group,roi_label,image_width,image_height,roi_pixels,stained_pixels,background_pixels,coverage,hue_low,hue_high,min_saturation,max_value,mean_r,mean_g,mean_b,mean_hue,mean_saturation,mean_value,mean_gray,notes,original_blob,mask_blob,overlay_blob) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (None if sid == "Not linked" else sid, f"{f.name} · Well {well_no:02d}", digest, str(date.today()), sample.get("organism", "Not specified"), sample.get("treatment_group", "Unassigned"), well_roi_label, W, H, roi_count, stained_count, roi_count-stained_count, 100*stained_count/roi_count if roi_count else 0.0, hue_range[0], hue_range[1], min_sat, max_bright, float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]), float(mean_hsv[0]), float(mean_hsv[1]), float(mean_hsv[2]), mean_gray, analysis_note, f.getvalue(), image_bytes(well_mask_img), image_bytes(Image.fromarray(well_overlay))))
                st.success("All 12 well measurements have been saved as separate research-result records.")

        # ------------------------------------------------------------
        # SINGLE IMAGE / CUSTOM ROI MODE
        # ------------------------------------------------------------
        else:
            st.subheader("4 · Select the analysis region")
            roi_choice = st.radio(
                "ROI selection",
                ["Whole image", "ROI sliders", "Apple Pencil / touch freehand ROI"],
                horizontal=True, key="cv_single_roi_mode"
            )
            roi = np.ones((H, W), dtype=bool)
            roi_label = "Whole image"
            if roi_choice == "ROI sliders":
                st.caption("Use the original boundary sliders to select a rectangular analysis region. The displayed preview and measurements update from these boundaries.")
                sx1, sx2 = st.columns(2)
                with sx1:
                    left_pct, right_pct = st.slider(
                        "Horizontal boundaries (%)", 0, 100, (0, 100),
                        key="cv_single_x_bounds"
                    )
                with sx2:
                    top_pct, bottom_pct = st.slider(
                        "Vertical boundaries (%)", 0, 100, (0, 100),
                        key="cv_single_y_bounds"
                    )
                x1 = int(W * left_pct / 100)
                x2 = int(W * right_pct / 100)
                y1 = int(H * top_pct / 100)
                y2 = int(H * bottom_pct / 100)
                if x2 <= x1 or y2 <= y1:
                    st.error("Please set valid ROI boundaries: right must be greater than left, and bottom greater than top.")
                    st.stop()
                roi[:] = False
                roi[y1:y2, x1:x2] = True
                roi_label = "Slider-defined rectangular ROI"
                st.image(original.crop((x1, y1, x2, y2)), caption="Selected slider ROI", use_container_width=True)
            elif roi_choice.startswith("Apple"):
                if not CANVAS_AVAILABLE:
                    st.error("The drawing canvas is unavailable. Confirm streamlit-drawable-canvas is installed in requirements.txt.")
                else:
                    display_scale = min(1000/W, 760/H, 1.0)
                    display_w, display_h = max(1, int(W*display_scale)), max(1, int(H*display_scale))
                    bg = original.resize((display_w, display_h), Image.Resampling.LANCZOS)
                    st.caption("Draw a continuous closed outline. The Apple Pencil line is shown on the canvas while you draw. Close the outline to fill and apply the ROI.")
                    cr = st_canvas(fill_color="rgba(255,0,180,0.18)", stroke_width=3, stroke_color="#ff00b4", background_image=bg,
                                   update_streamlit=True, height=display_h, width=display_w, drawing_mode="freedraw", display_toolbar=True,
                                   key=f"cv_single_pencil_{hashlib.sha256(f.getvalue()).hexdigest()[:10]}")
                    canvas_pixels = safe_canvas_image_data(cr)
                    if canvas_pixels is not None:
                        drawn = canvas_pixels[:, :, :3].astype(np.int16)
                        base = np.asarray(bg).astype(np.int16)
                        edges = np.max(np.abs(drawn-base), axis=2) > 35
                        if int(edges.sum()) > 12:
                            edge_img = Image.fromarray((edges*255).astype(np.uint8), mode="L").filter(ImageFilter.MaxFilter(5))
                            flood_img = edge_img.copy()
                            corners = [(0,0),(display_w-1,0),(0,display_h-1),(display_w-1,display_h-1)]
                            corner = min(corners, key=lambda pt: flood_img.getpixel(pt))
                            ImageDraw.floodfill(flood_img, corner, 128, thresh=0)
                            filled = np.asarray(flood_img) != 128
                            if int(filled.sum()) > max(30, int(edges.sum() * 1.5)):
                                roi = np.asarray(Image.fromarray((filled*255).astype(np.uint8), mode="L").resize((W,H), Image.Resampling.NEAREST)) > 0
                                roi_label = "Apple Pencil freehand ROI"
                                st.success(f"ROI selected: {int(roi.sum()):,} pixels.")
                                st.image(np.where(roi,255,0).astype(np.uint8), caption="Applied ROI · white = selected", use_container_width=True)
                            else:
                                st.info("Your line is visible. Close the outline to create a filled ROI.")
                        else:
                            st.info("Draw with Apple Pencil or finger. The stroke appears on the canvas as you draw.")

            detected = colour_mask & roi
            mask = Image.fromarray(np.where(detected, 0, 255).astype(np.uint8), mode="L")
            overlay = rgb.copy()
            overlay[detected] = (255, 30, 180)
            roi_px = int(roi.sum())
            stain_px = int(detected.sum())
            coverage = 100*stain_px/roi_px if roi_px else 0.0
            stained_rgb = rgb[detected]
            stained_hsv = hsv[detected]
            gray = np.asarray(original.convert("L"))[detected]
            mrgb = stained_rgb.mean(axis=0) if stain_px else np.zeros(3)
            mhsv = stained_hsv.mean(axis=0) if stain_px else np.zeros(3)
            mgray = float(gray.mean()) if stain_px else 0.0
            st.subheader("5 · Image, mask and overlay")
            p1, p2, p3 = st.columns(3)
            p1.image(original, caption="Original", use_container_width=True)
            p2.image(mask, caption="Mask: black = detected stained area", use_container_width=True)
            p3.image(overlay, caption="Overlay: pink = detected stained area", use_container_width=True)
            st.subheader("6 · Detailed measurements")
            a, b, c, d = st.columns(4)
            a.metric("Stained coverage", f"{coverage:.2f}%")
            b.metric("Stained pixels", f"{stain_px:,}")
            c.metric("ROI pixels", f"{roi_px:,}")
            d.metric("Mean stained intensity", f"{mgray:.1f}/255")
            details = [("Image width", W, "px"), ("Image height", H, "px"), ("ROI pixels", roi_px, "pixels"), ("Detected stained pixels", stain_px, "pixels"), ("Stained coverage", coverage, "%"), ("Mean stained grayscale intensity", mgray, "0–255"), ("ROI selection", roi_label, "")]
            ddf = pd.DataFrame(details, columns=["Measurement", "Value", "Unit"])
            st.dataframe(ddf, use_container_width=True, hide_index=True)
            st.subheader("7 · Physical scale calibration")
            k1, k2 = st.columns(2)
            with k1:
                known_um = st.number_input("Known distance (µm)", min_value=0.0, value=0.0, step=0.5, format="%.5f", key="known_um")
            with k2:
                known_px = st.number_input("Pixels spanning that distance", min_value=0.0, value=0.0, step=1.0, format="%.2f", key="known_px")
            um_px = known_um/known_px if known_um > 0 and known_px > 0 else None
            roi_area = roi_px*um_px**2 if um_px else None
            stain_area = stain_px*um_px**2 if um_px else None
            if um_px:
                st.success(f"Calibration: {um_px:.7g} µm/px")
                st.write({"ROI area": f"{roi_area:.6g} µm²", "Detected stained area": f"{stain_area:.6g} µm²"})
            else:
                st.info("No scale calibration supplied. Physical dimensions remain unavailable.")
            st.subheader("8 · Link to sample and save")
            sid = st.selectbox("Sample ID", sample_options(), key="cv_sample_link")
            analysis_note = st.text_input("Analysis notes (optional)", key="cv_analysis_note_single")
            if st.button("Save analysis to Research Results", type="primary", key="save_single_cv"):
                sample = rows("SELECT organism,treatment_group FROM samples WHERE sample_id=?", (sid,))[0] if sid != "Not linked" else {}
                digest = hashlib.sha256(f.getvalue()).hexdigest()
                execute("""INSERT INTO analyses (sample_id,filename,image_hash,analysis_date,organism,treatment_group,roi_label,image_width,image_height,roi_pixels,stained_pixels,background_pixels,coverage,hue_low,hue_high,min_saturation,max_value,mean_r,mean_g,mean_b,mean_hue,mean_saturation,mean_value,mean_gray,um_per_pixel,roi_area_um2,stained_area_um2,notes,original_blob,mask_blob,overlay_blob) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (None if sid == "Not linked" else sid, f.name, digest, str(date.today()), sample.get("organism", "Not specified"), sample.get("treatment_group", "Unassigned"), roi_label, W, H, roi_px, stain_px, roi_px-stain_px, coverage, hue_range[0], hue_range[1], min_sat, max_bright, float(mrgb[0]), float(mrgb[1]), float(mrgb[2]), float(mhsv[0]), float(mhsv[1]), float(mhsv[2]), mgray, um_px, roi_area, stain_area, analysis_note, f.getvalue(), image_bytes(mask), image_bytes(Image.fromarray(overlay))))
                st.success("Analysis saved to the local research database.")
            st.download_button("Download detailed measurements CSV", csv_download(ddf), "BIOFILM360PZ_CV_measurements.csv", "text/csv")
            st.download_button("Download black-stain / white-background mask", image_bytes(mask), "BIOFILM360PZ_CV_mask.png", "image/png")
            st.download_button("Download detection overlay", image_bytes(Image.fromarray(overlay)), "BIOFILM360PZ_CV_overlay.png", "image/png")

# -------------------- MICROSCOPY & MORPHOLOGY --------------------
elif page == "Microscopy & Morphology":
    st.title("Microscopy & Morphology")
    st.write(
        "Upload a microscopy image and save a structured observation. "
        "Morphology is descriptive and cannot independently confirm species."
    )

    # Safely add new columns to databases created by earlier app versions.
    with db() as con:
        micro_cols = {
            r[1] for r in con.execute("PRAGMA table_info(microscopy)").fetchall()
        }
        migrations = {
            "image_blob": "BLOB",
            "microscope_type": "TEXT",
            "magnification": "TEXT",
            "scale_bar": "TEXT",
            "image_quality": "TEXT",
            "organism_group": "TEXT",
        }
        for column, column_type in migrations.items():
            if column not in micro_cols:
                con.execute(
                    f"ALTER TABLE microscopy ADD COLUMN {column} {column_type}"
                )

    st.subheader("1. Upload and inspect image")
    uploaded = st.file_uploader(
        "Upload microscopy image",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        key="micro_image_upload",
    )

    image_data = None
    image_name = ""
    image_width = None
    image_height = None

    if uploaded is not None:
        image_data = uploaded.getvalue()
        image_name = uploaded.name
        try:
            preview = ImageOps.exif_transpose(
                Image.open(BytesIO(image_data))
            )
            image_width, image_height = preview.size
            st.image(preview, caption=image_name, use_container_width=True)
            st.write({
                "Filename": image_name,
                "Format": preview.format or image_name.split(".")[-1].upper(),
                "Width": f"{image_width:,} px",
                "Height": f"{image_height:,} px",
                "Total pixels": f"{image_width * image_height:,}",
                "File size": f"{len(image_data):,} bytes",
            })
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")
            image_data = None
            image_name = ""

    st.divider()
    st.subheader("2. Record microscopy observations")

    organism_options = [
        "Staphylococcus aureus",
        "Escherichia coli",
        "Candida albicans",
        "Bacillus subtilis",
        "Pseudomonas aeruginosa",
        "Enterococcus faecalis",
        "Klebsiella pneumoniae",
        "Other / custom organism",
        "Unknown / unidentified organism",
    ]

    with st.form("micro_form_corrected", clear_on_submit=True):
        sample_id = st.selectbox(
            "Link to research sample",
            sample_options(),
            key="micro_sample_link",
        )

        organism_group = st.selectbox(
            "Organism group",
            ["Bacterium", "Fungus", "Other / unknown"],
            key="micro_organism_group",
        )

        organism_choice = st.selectbox(
            "Organism",
            organism_options,
            key="micro_organism_choice",
        )

        custom_organism = ""
        if organism_choice == "Other / custom organism":
            custom_organism = st.text_input(
                "Enter organism name",
                key="micro_custom_organism",
            )

        organism = (
            custom_organism.strip()
            if organism_choice == "Other / custom organism"
            else organism_choice
        )

        c1, c2 = st.columns(2)
        with c1:
            stain = st.selectbox(
                "Staining / imaging method",
                [
                    "Gram stain",
                    "Crystal violet",
                    "Methylene blue",
                    "Lactophenol cotton blue",
                    "Other stain",
                    "Unstained / bright-field",
                    "Phase contrast",
                    "Unknown",
                ],
                key="micro_stain",
            )
            morphology = st.selectbox(
                "Observed morphology",
                [
                    "Cocci",
                    "Bacilli",
                    "Coccobacilli",
                    "Curved / spiral bacteria",
                    "Yeast cells",
                    "Budding yeast",
                    "Pseudohyphae",
                    "Hyphae",
                    "Mixed morphology",
                    "Other / unclear",
                ],
                key="micro_morphology",
            )
            arrangement = st.selectbox(
                "Cell arrangement",
                [
                    "Single",
                    "Pairs / diplococci",
                    "Chains",
                    "Clusters",
                    "Tetrads",
                    "Palisades",
                    "Not applicable / unclear",
                ],
                key="micro_arrangement",
            )

        with c2:
            gram_result = st.selectbox(
                "Gram reaction / staining appearance",
                [
                    "Gram-positive",
                    "Gram-negative",
                    "Variable / mixed",
                    "Not assessed / not applicable",
                ],
                key="micro_gram_result",
            )
            microscope_type = st.selectbox(
                "Microscope / imaging method",
                [
                    "Bright-field light microscope",
                    "Phase-contrast microscope",
                    "Fluorescence microscope",
                    "Other",
                    "Not recorded",
                ],
                key="micro_microscope_type",
            )
            magnification = st.selectbox(
                "Total magnification",
                [
                    "40×",
                    "100×",
                    "400×",
                    "1000×",
                    "Other / not recorded",
                ],
                key="micro_magnification",
            )
            scale_bar = st.text_input(
                "Scale bar (e.g. 10 µm; leave blank if absent)",
                key="micro_scale_bar",
            )
            image_quality = st.selectbox(
                "Image quality",
                [
                    "Good",
                    "Acceptable",
                    "Poor / out of focus",
                    "Not assessed",
                ],
                key="micro_image_quality",
            )

        notes = st.text_area(
            "Observation notes",
            key="micro_observation_notes",
            placeholder=(
                "Describe visible structures, distribution, clustering, "
                "biofilm-like material, limitations, or uncertainty."
            ),
        )

        save_record = st.form_submit_button(
            "Save microscopy record",
            type="primary",
        )

    if save_record:
        if organism_choice == "Other / custom organism" and not organism:
            st.error("Enter the custom organism name before saving.")
        else:
            image_type = (
                "Fungal microscopy"
                if organism_group == "Fungus"
                else "Bacterial microscopy"
                if organism_group == "Bacterium"
                else "Other"
            )
            linked_sample = (
                None if sample_id == "Not linked" else sample_id
            )

            # Save the microscopy record and, when present, its image-library
            # copy in the same SQLite transaction.
            with db() as con:
                con.execute(
                    """ INSERT INTO microscopy ( sample_id, filename, organism, stain, morphology, arrangement, gram_result, notes, image_blob, microscope_type, magnification, scale_bar, image_quality, organism_group ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) """,
                    (
                        linked_sample,
                        image_name,
                        organism,
                        stain,
                        morphology,
                        arrangement,
                        gram_result,
                        notes.strip(),
                        image_data,
                        microscope_type,
                        magnification,
                        scale_bar.strip(),
                        image_quality,
                        organism_group,
                    ),
                )

                if image_data is not None:
                    with Image.open(BytesIO(image_data)) as saved_image:
                        saved_image = ImageOps.exif_transpose(saved_image)
                        width, height = saved_image.size

                    con.execute(
                        """ INSERT INTO image_library ( filename, image_type, sample_id, notes, width, height, image_blob ) VALUES (?, ?, ?, ?, ?, ?, ?) """,
                        (
                            image_name,
                            image_type,
                            linked_sample,
                            "Saved automatically from Microscopy & Morphology",
                            width,
                            height,
                            image_data,
                        ),
                    )

            st.success("Microscopy record saved successfully.")
            if image_data is not None:
                st.success("The uploaded image was also added to the Image Library.")

    st.divider()
    st.subheader("3. Saved microscopy records")

    microscopy_records = rows(
        """ SELECT id, sample_id, filename, organism, organism_group, stain, morphology, arrangement, gram_result, microscope_type, magnification, scale_bar, image_quality, notes, created_at FROM microscopy ORDER BY id DESC """
    )

    if not microscopy_records:
        st.info("No microscopy observations have been saved yet.")
    else:
        microscopy_df = pd.DataFrame(microscopy_records)
        microscopy_df = microscopy_df.rename(columns={
            "id": "Record ID",
            "sample_id": "Sample ID",
            "filename": "Image",
            "organism": "Organism",
            "organism_group": "Organism group",
            "stain": "Staining / imaging method",
            "morphology": "Morphology",
            "arrangement": "Arrangement",
            "gram_result": "Gram reaction",
            "microscope_type": "Microscope",
            "magnification": "Magnification",
            "scale_bar": "Scale bar",
            "image_quality": "Image quality",
            "notes": "Notes",
            "created_at": "Created at",
        })

        st.dataframe(
            microscopy_df,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download microscopy records CSV",
            data=csv_download(microscopy_df),
            file_name="BIOFILM360PZ_microscopy_records.csv",
            mime="text/csv",
        )

        record_ids = [
            int(record["id"]) for record in microscopy_records
        ]
        selected_record_id = st.selectbox(
            "Choose a saved microscopy record to view its image",
            record_ids,
            key="micro_saved_record_view",
        )

        selected_record = rows(
            "SELECT * FROM microscopy WHERE id = ?",
            (selected_record_id,),
        )[0]

        if selected_record.get("image_blob"):
            st.image(
                Image.open(BytesIO(selected_record["image_blob"])),
                caption=selected_record.get("filename") or "Microscopy image",
                use_container_width=True,
            )
            st.download_button(
                "Download original microscopy image",
                data=selected_record["image_blob"],
                file_name=(
                    selected_record.get("filename")
                    or f"microscopy_record_{selected_record_id}.png"
                ),
                mime="application/octet-stream",
                key=f"micro_download_{selected_record_id}",
            )
        else:
            st.info("This record has no image attached.")

    st.divider()
    st.subheader("4. Delete a microscopy record")
    st.caption(
        "Choose a saved record to inspect its attached image before deleting. "
        "Deleting this observation will not remove its separate copy from the Image Library."
    )

    deletion_records = rows(
        "SELECT id, sample_id, filename, organism FROM microscopy ORDER BY id DESC"
    )

    if deletion_records:
        deletion_labels = {
            f"Record #{record['id']} · {record.get('sample_id') or 'Unlinked'} · "
            f"{record.get('organism') or 'Unknown organism'} · "
            f"{record.get('filename') or 'No image'}": int(record['id'])
            for record in deletion_records
        }
        selected_delete_label = st.selectbox(
            "Select the record you want to delete",
            list(deletion_labels.keys()),
            key="micro_delete_record_choice",
        )
        selected_delete_id = deletion_labels[selected_delete_label]
        selected_delete_record = rows(
            "SELECT image_blob, filename FROM microscopy WHERE id = ?",
            (selected_delete_id,),
        )

        if selected_delete_record and selected_delete_record[0].get("image_blob"):
            st.image(
                Image.open(BytesIO(selected_delete_record[0]["image_blob"])),
                caption=(
                    "Image attached to selected record: "
                    + (selected_delete_record[0].get("filename") or f"Record #{selected_delete_id}")
                ),
                use_container_width=True,
            )
        else:
            st.info("The selected microscopy record has no attached image.")

        confirm_delete = st.checkbox(
            f"I confirm that I want to permanently delete microscopy record #{selected_delete_id}.",
            key="micro_confirm_delete_record",
        )
        if st.button(
            "Delete selected microscopy record",
            type="primary",
            disabled=not confirm_delete,
            key="micro_delete_record_button",
        ):
            with db() as con:
                con.execute(
                    "DELETE FROM microscopy WHERE id = ?",
                    (selected_delete_id,),
                )
            st.success(f"Microscopy record #{selected_delete_id} was deleted.")
            st.rerun()
    else:
        st.info("There are no microscopy records available to delete.")

    st.caption(
        "Microscopy morphology is descriptive. Do not use appearance alone "
        "to confirm species identity; use validated identification methods."
    )

# -------------------- RULE-BASED IMAGE ANALYSIS --------------------
elif page == "Rule-Based Image Analysis":
    st.title("Rule-Based Microscopy & Biofilm Image Analysis")
    st.write("A conventional computer-vision workspace. Measurements are calculated directly from pixel values and geometric rules; no AI model or external API is used.")
    st.warning("This module measures image features. It cannot establish bacterial species identity from morphology or staining alone. Results depend on image quality, staining, focus, magnification, segmentation settings and validation against reference images.")

    uploaded_rule = st.file_uploader(
        "Upload a microscopy or biofilm image",
        type=["jpg", "jpeg", "png", "tif", "tiff"],
        key="rule_based_image_upload",
    )
    if uploaded_rule is not None:
        try:
            raw_bytes = uploaded_rule.getvalue()
            pil_image = ImageOps.exif_transpose(Image.open(BytesIO(raw_bytes))).convert("RGB")
            rgb_image = np.asarray(pil_image)
            height, width = rgb_image.shape[:2]
            st.image(pil_image, caption=f"Original image · {uploaded_rule.name}", use_container_width=True)
            st.caption(f"Image dimensions: {width:,} × {height:,} pixels · {len(raw_bytes):,} bytes")

            c1, c2 = st.columns(2)
            with c1:
                analysis_target = st.selectbox(
                    "Analysis target",
                    ["Bacterial / fungal morphology", "Crystal Violet biofilm coverage", "General stained-area coverage"],
                    key="rule_analysis_target",
                )
                threshold_mode = st.selectbox(
                    "Segmentation method",
                    ["Automatic threshold (Otsu)", "Dark structures on light background", "Bright structures on dark background"],
                    key="rule_threshold_mode",
                )
            with c2:
                min_area = st.slider("Ignore objects smaller than (pixels)", 1, 500, 8, key="rule_min_area")
                smooth = st.slider("Noise reduction", 0, 5, 1, key="rule_smoothing")

            st.subheader("Optional physical scale calibration")
            sc1, sc2 = st.columns(2)
            with sc1:
                known_distance = st.number_input("Known scale-bar distance (µm)", min_value=0.0, value=0.0, step=0.1, key="rule_known_um")
            with sc2:
                scale_pixels = st.number_input("Pixels spanning that distance", min_value=0.0, value=0.0, step=1.0, key="rule_scale_px")
            um_per_pixel = known_distance / scale_pixels if known_distance > 0 and scale_pixels > 0 else None

            if not OPENCV_AVAILABLE:
                st.error("The image-measurement engine needs OpenCV. Add `opencv-python-headless` to requirements.txt and redeploy. The rest of MICROSCOPE360 remains usable.")
            else:
                rgb = rgb_image.copy()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                if smooth:
                    ksize = smooth * 2 + 1
                    gray_work = cv2.GaussianBlur(gray, (ksize, ksize), 0)
                else:
                    gray_work = gray

                if threshold_mode == "Automatic threshold (Otsu)":
                    _, binary = cv2.threshold(gray_work, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                    # Otsu can select the background on bright-field images; compare both polarities.
                    _, binary_alt = cv2.threshold(gray_work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    foreground_fraction = float(np.mean(binary > 0))
                    if foreground_fraction > 0.70:
                        binary = binary_alt
                elif threshold_mode == "Dark structures on light background":
                    _, binary = cv2.threshold(gray_work, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                else:
                    _, binary = cv2.threshold(gray_work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                # Remove isolated noise and close small gaps. Keep the original mask available for review.
                kernel = np.ones((3, 3), np.uint8)
                cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
                cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)
                count, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)

                objects = []
                overlay = rgb.copy()
                overlay_mask = np.zeros((height, width), dtype=np.uint8)
                for component_id in range(1, count):
                    x, y, w, h, area = [int(v) for v in stats[component_id]]
                    if area < min_area:
                        continue
                    component = (labels[y:y+h, x:x+w] == component_id).astype(np.uint8) * 255
                    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    perimeter = float(cv2.arcLength(contours[0], True)) if contours else 0.0
                    circularity = float(4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
                    aspect_ratio = float(max(w, h) / max(1, min(w, h)))
                    if circularity >= 0.72 and aspect_ratio < 1.5:
                        morphology_label = "Coccus-like / near-round object"
                    elif aspect_ratio >= 2.0:
                        morphology_label = "Rod-like / elongated object"
                    elif aspect_ratio >= 1.5:
                        morphology_label = "Oval / moderately elongated object"
                    else:
                        morphology_label = "Irregular or indeterminate object"
                    object_mask = labels == component_id
                    overlay_mask[object_mask] = 255
                    objects.append({
                        "Object": len(objects) + 1,
                        "Area (px²)": area,
                        "Width (px)": w,
                        "Height (px)": h,
                        "Aspect ratio": round(aspect_ratio, 3),
                        "Circularity": round(circularity, 3),
                        "Morphology descriptor": morphology_label,
                        "Area (µm²)": round(area * (um_per_pixel ** 2), 4) if um_per_pixel else None,
                    })

                overlay[overlay_mask > 0] = (255, 40, 190)
                roi_pixels = int(height * width)
                foreground_pixels = int(np.count_nonzero(overlay_mask))
                coverage = 100.0 * foreground_pixels / roi_pixels if roi_pixels else 0.0
                object_df = pd.DataFrame(objects)

                st.subheader("Measured image features")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Detected objects", f"{len(objects):,}")
                m2.metric("Foreground coverage", f"{coverage:.2f}%")
                m3.metric("Image area", f"{roi_pixels:,} px")
                m4.metric("Scale", f"{um_per_pixel:.5g} µm/px" if um_per_pixel else "Not calibrated")

                st.subheader("Segmentation quality check")
                st.write("Inspect the mask and overlay before interpreting measurements. Incorrect segmentation can inflate object counts or coverage.")
                mask_image = Image.fromarray(overlay_mask, mode="L")
                threshold_image = Image.fromarray(cleaned, mode="L")
                p1, p2, p3 = st.columns(3)
                p1.image(pil_image, caption="Original", use_container_width=True)
                p2.image(threshold_image, caption="Threshold mask", use_container_width=True)
                p3.image(Image.fromarray(overlay), caption="Detected structures in pink", use_container_width=True)

                if objects:
                    st.subheader("Object-level morphology measurements")
                    st.dataframe(object_df, use_container_width=True, hide_index=True)
                    desc_counts = object_df["Morphology descriptor"].value_counts().rename_axis("Descriptor").reset_index(name="Count")
                    st.subheader("Morphology descriptor distribution")
                    st.dataframe(desc_counts, use_container_width=True, hide_index=True)
                    if um_per_pixel:
                        mean_size = float(object_df["Area (µm²)"].mean())
                        st.metric("Mean detected object area", f"{mean_size:.4g} µm²")
                    else:
                        st.info("Provide a valid scale-bar calibration to convert pixel measurements into micrometres. Magnification alone is not sufficient unless the image calibration is known.")
                else:
                    st.warning("No objects passed the current minimum-area filter. Adjust the threshold mode or lower the minimum object size, then inspect the mask again.")

                # Simple colour summaries are descriptive only and do not call Gram reaction automatically.
                if analysis_target != "Bacterial / fungal morphology":
                    hsv_image = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                    saturation = hsv_image[:, :, 1]
                    coloured_fraction = float(np.mean(saturation > 45) * 100.0)
                    st.subheader("Stain / colour summary")
                    st.metric("Pixels with noticeable colour saturation", f"{coloured_fraction:.2f}%")
                    st.caption("Colour saturation is a descriptive image statistic. It is not a validated Gram-positive/Gram-negative classifier or a viability measurement.")

                export_df = object_df.copy()
                if export_df.empty:
                    export_df = pd.DataFrame(columns=["Object", "Area (px²)", "Width (px)", "Height (px)", "Aspect ratio", "Circularity", "Morphology descriptor", "Area (µm²)"])
                st.download_button(
                    "Download object measurements (CSV)",
                    data=csv_download(export_df),
                    file_name="MICROSCOPE360_rule_based_object_measurements.csv",
                    mime="text/csv",
                    key="rule_based_download_csv",
                )
                st.download_button(
                    "Download segmentation mask (PNG)",
                    data=image_bytes(mask_image),
                    file_name="MICROSCOPE360_rule_based_mask.png",
                    mime="image/png",
                    key="rule_based_download_mask",
                )
                st.download_button(
                    "Download detection overlay (PNG)",
                    data=image_bytes(Image.fromarray(overlay)),
                    file_name="MICROSCOPE360_rule_based_overlay.png",
                    mime="image/png",
                    key="rule_based_download_overlay",
                )
                st.subheader("Interpretation boundaries")
                st.markdown("- **Measured:** pixel area, object dimensions, aspect ratio, circularity, detected-object count and thresholded foreground coverage.\n- **Descriptive:** round, rod-like, elongated or irregular image objects.\n- **Not established:** bacterial genus/species, Gram reaction, viability, biofilm thickness or clinical identity.\n- **Next validation step:** compare outputs with manually annotated images from known organisms, stains and imaging conditions before using measurements in research conclusions.")
        except Exception as exc:
            st.error(f"The image could not be analysed: {type(exc).__name__}: {exc}")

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
    st.title("Treatment Database")
    st.write("Record the experimental treatment conditions exactly as used in the approved study protocol.")
    with st.form("treatment_add_form",clear_on_submit=True):
        name = st.text_input("Treatment / preparation name *")
        cat = st.selectbox("Category",["Probiotic","Antibiotic","Control","Other"])
        concentration = st.text_input("Concentration and unit")
        duration = st.text_input("Exposure duration")
        details = st.text_area("Preparation, batch, reference or notes")
        add = st.form_submit_button("Save treatment")
    if add:
        if name.strip():
            execute("INSERT INTO treatments(name,category,concentration,duration,details) VALUES(?,?,?,?,?)",(name.strip(),cat,concentration,duration,details))
            st.success("Treatment record saved.")
        else:
            st.error("Treatment name is required.")
    tdf = df_query("SELECT id AS ID,name AS Name,category AS Category,concentration AS Concentration,duration AS Duration,details AS Details,created_at AS 'Created at' FROM treatments ORDER BY id DESC")
    if not tdf.empty:
        st.subheader("Saved treatments")
        st.dataframe(tdf,use_container_width=True,hide_index=True)
        st.download_button("Download treatment database CSV",csv_download(tdf),"BIOFILM360PZ_treatments.csv","text/csv")
        tid = st.selectbox("Select treatment record to delete",tdf["ID"].tolist())
        if st.button("Delete selected treatment record"):
            execute("DELETE FROM treatments WHERE id=?",(int(tid),))
            st.success("Treatment record deleted. Refresh to update the list.")

# -------------------- RESULTS --------------------
elif page == "Research Results":
    st.title("Research Results & Comparison Dashboard")
    adf = df_query("""SELECT id AS 'Analysis ID',sample_id AS 'Sample ID',filename AS Image,analysis_date AS Date, organism AS Organism,treatment_group AS 'Treatment group',coverage AS 'Stained coverage (%)', stained_pixels AS 'Stained pixels',roi_pixels AS 'ROI pixels',um_per_pixel AS 'µm per pixel', roi_area_um2 AS 'ROI area (µm²)',stained_area_um2 AS 'Stained area (µm²)',roi_label AS ROI FROM analyses ORDER BY id DESC""")
    if adf.empty:
        st.info("No saved analyses yet. Complete a Crystal Violet analysis and choose 'Save analysis to Research Results'.")
    else:
        st.subheader("All saved image analyses")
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
                    st.metric("Hold-out accuracy", f"{acc:.1%}")
                    st.write(f"Training images: {len(y_train)} · Test images: {len(y_test)} · Labels: {', '.join(model.classes_)}")
                    st.dataframe(pd.DataFrame(cm, index=model.classes_, columns=model.classes_), use_container_width=True)
                    st.json(report)
                    st.caption("A high score on this small random split does not prove generalisation. Test later on images from separate experiments, days, cultures and imaging sessions.")
    model, meta = load_ai_model(task)
    if meta:
        st.subheader("Saved model status")
        st.write(f"Last trained: {meta['trained_at']} · Model file: {meta['model_file']}")
        if meta["metrics_json"]:
            saved_metrics = json.loads(meta["metrics_json"])
            st.write(f"Saved hold-out accuracy: {saved_metrics.get('accuracy', 0):.1%}")

# -------------------- AI PREDICTIONS --------------------
elif page == "AI Predictions":
    st.title("AI Image Predictions")
    st.write("Upload a new image and run a saved model. Predictions are hypotheses for research review, not confirmed identification.")
    available = rows("SELECT task,model_file,trained_at FROM ai_models ORDER BY task")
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
                    for idx in order:
                        st.write(f"**{model.classes_[idx]}** — {probabilities[idx]:.1%}")
                    st.caption("Confidence values are model scores, not calibrated clinical probabilities. Review the original image and confirm findings using validated laboratory methods.")
            except Exception as e:
                st.error(f"Could not analyse this image: {e}")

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
elif page == "AI Segmentation":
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
                        st.json(metrics)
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
                st.metric("Predicted biofilm pixel coverage",f"{100*m.mean():.2f}%")
                st.download_button("Download AI mask",image_bytes(mask),"BIOFILM360PZ_AI_mask.png","image/png")
                st.download_button("Download AI overlay",image_bytes(Image.fromarray(overlay)),"BIOFILM360PZ_AI_overlay.png","image/png")
        except Exception as ex:
            st.error(f"Could not process image: {ex}")

# -------------------- TRANSPORT SIMULATION --------------------
elif page == "Biofilm Transport Simulation":
    st.title("Biofilm Transport & Stagnation Simulation")
    st.write("Explore a simplified two-dimensional advection–diffusion model for transport around a biofilm-like porous region.")
    st.warning("This is an educational numerical model, not a validated fluid-dynamics solver. It does not represent a particular organism, antibiotic, probiotic, vessel geometry or measured experimental condition unless you calibrate and validate it.")
    c1,c2,c3=st.columns(3)
    with c1: velocity=st.slider("Flow velocity (relative units)",0.0,1.0,0.25,0.05)
    with c2: diffusivity=st.slider("Diffusion coefficient (relative units)",0.01,0.25,0.08,0.01)
    with c3: permeability=st.slider("Biofilm-region permeability",0.02,1.0,0.18,0.02)
    steps=st.slider("Simulation steps",20,300,120,20)
    sim_name=st.text_input("Simulation label", "Exploratory run")
    if st.button("Run transport simulation",type="primary"):
        n=80; dx=1.0; dt=min(0.12,0.18/(4*diffusivity+velocity+1e-9))
        yy,xx=np.mgrid[0:n,0:n]
        barrier=(xx>28)&(xx<55)&(yy>18)&(yy<63)
        local_D=np.where(barrier,diffusivity*permeability,diffusivity)
        conc=np.zeros((n,n),dtype=np.float64)
        for _ in range(int(steps)):
            left=np.roll(conc,1,axis=1); right=np.roll(conc,-1,axis=1)
            up=np.roll(conc,1,axis=0); down=np.roll(conc,-1,axis=0)
            lap=left+right+up+down-4*conc
            grad_x=(conc-np.roll(conc,1,axis=1))
            conc=conc+dt*(local_D*lap-velocity*grad_x)
            conc[:,0]=1.0; conc[:,-1]=conc[:,-2]; conc[0,:]=conc[1,:]; conc[-1,:]=conc[-2,:]
            conc=np.clip(conc,0,1)
        st.session_state["biofilm_sim_result"]=(conc,barrier)
        execute("INSERT INTO simulation_runs(name,velocity,diffusivity,permeability,steps,notes) VALUES(?,?,?,?,?,?)",
                (sim_name,velocity,diffusivity,permeability,int(steps),"Dimensionless exploratory advection-diffusion model"))
    if "biofilm_sim_result" in st.session_state:
        conc,barrier=st.session_state["biofilm_sim_result"]
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(9,4.8))
        im=ax.imshow(conc,origin="lower",cmap="viridis",vmin=0,vmax=1)
        ax.contour(barrier.astype(float),levels=[0.5],colors="white",linewidths=1.2)
        ax.set_title("Simulated relative concentration field")
        ax.set_xlabel("Downstream direction (grid units)"); ax.set_ylabel("Cross-flow direction (grid units)")
        fig.colorbar(im,ax=ax,label="Relative concentration")
        st.pyplot(fig); plt.close(fig)
        st.metric("Mean concentration in biofilm region",f"{conc[barrier].mean():.3f}")
        st.metric("Mean concentration outside region",f"{conc[~barrier].mean():.3f}")
        st.download_button("Download concentration field CSV",pd.DataFrame(conc).to_csv(index=False).encode("utf-8-sig"),"BIOFILM360PZ_transport_field.csv","text/csv")
    simhist=df_query("SELECT id AS ID,name AS Name,velocity AS Velocity,diffusivity AS Diffusivity,permeability AS Permeability,steps AS Steps,created_at AS 'Created at' FROM simulation_runs ORDER BY id DESC")
    if not simhist.empty:
        st.subheader("Saved simulation runs"); st.dataframe(simhist,use_container_width=True,hide_index=True)

# -------------------- MODEL MANAGEMENT --------------------
elif page == "AI Model Management":
    st.title("AI Model Management & Evaluation")
    st.write("Review trained models, evaluation metrics, labels and downloadable model files.")
    models=rows("SELECT task,model_file,metrics_json,class_names,trained_at FROM ai_models ORDER BY task")
    if not models:
        st.info("No trained models saved yet. Use AI Laboratory and AI Segmentation to create models.")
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

# -------------------- DATA MANAGEMENT --------------------
elif page == "Data Management":
    st.title("Data Management & Backups")
    st.write("Export the platform's research tables. Download backups regularly.")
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
    ]:
        data = df_query(query)
        st.download_button(f"Download {table} CSV",csv_download(data),filename,"text/csv",key=f"backup_{table}")
    with db() as con:
        db_blob = Path(DB_PATH).read_bytes()
    st.download_button("Download complete SQLite database backup",db_blob,"BIOFILM360PZ_database_backup.sqlite3","application/octet-stream")
    st.warning("Deployment storage warning: Streamlit Community Cloud local files are not a guaranteed permanent database. The SQLite database is suitable for initial testing and can persist across normal app reruns, but redeployments or infrastructure changes may reset local storage. Keep backups; use a managed external database before relying on this for irreplaceable research records.")


# -------------------- AI MICROBIAL IDENTIFICATION --------------------
elif page == "AI Microbial Identification":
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
        st.info("This is a rule-based teaching aid, not an AI diagnosis. Image quality, stain quality, magnification, specimen source and confirmatory tests matter.")
        st.caption("Planned next step: train and validate a dedicated image model using curated, licensed, independently labelled images and patient-independent test sets.")

# -------------------- VIRTUAL LABORATORY --------------------
elif page == "Virtual Laboratory":
    st.markdown("""<style> div[data-testid="stForm"] {background:linear-gradient(135deg,#ffffff 0%,#f2f8f7 100%); border:1px solid #d8e7e4; border-radius:18px; padding:18px;} div[data-testid="stVerticalBlockBorderWrapper"] {transition:box-shadow .22s ease, transform .22s ease;} div[data-testid="stVerticalBlockBorderWrapper"]:hover {box-shadow:0 8px 24px rgba(23,51,58,.08);} div[data-testid="stProgressBar"] > div > div {transition:width .35s ease;} </style>""", unsafe_allow_html=True)
    st.title("Virtual Laboratory")
    st.write("An interactive practical-skills simulator. Complete each practical decision first. After the final step, unlock the complete illustrated protocol with detailed explanations, purpose and importance for every stage.")
    st.info("Educational simulations only. Real laboratory work must follow your institution's approved SOPs, biosafety requirements and trained supervision.")

    lab_name = st.selectbox("Choose a practical simulation", list(LABS.keys()), key="virtual_lab_choice_v2")
    lab = LABS[lab_name]
    steps = lab["steps"]
    total = len(steps)
    key = "vl2_" + hashlib.sha1(lab_name.encode("utf-8")).hexdigest()[:12]
    # Randomise answer-option order once per attempt. Keeping the shuffled lists
    # in session state prevents options jumping around during Streamlit reruns.
    shuffle_key = key + "_shuffled_choices"
    if shuffle_key not in st.session_state:
        shuffled_choices = {}
        for step_index, step_item in enumerate(steps):
            step_choices = list(step_item[2])
            random.shuffle(step_choices)
            shuffled_choices[str(step_index)] = step_choices
        st.session_state[shuffle_key] = shuffled_choices
    st.markdown(f"## {lab_name}")
    st.write(lab["intro"])

    if st.session_state.get(key + "_done"):
        records = st.session_state.get(key + "_records", {})
        score = sum(1 for item in records.values() if item.get("correct"))
        pct = round(100 * score / total) if total else 0
        st.success("All practical decisions completed. Your illustrated reference protocol is now unlocked.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Correct decisions", f"{score}/{total}")
        c2.metric("Performance", f"{pct}%")
        c3.metric("Steps completed", f"{total}/{total}")
        st.progress(1.0)
        if pct >= 90:
            st.success("Excellent procedural reasoning. Review the reference algorithm to consolidate the sequence.")
        elif pct >= 70:
            st.info("Good work. Compare your decisions with the illustrated protocol and revisit the steps you missed.")
        else:
            st.warning("Use the complete illustrated protocol below as a learning review, then repeat the simulation.")

        st.markdown("# Correct illustrated algorithm")
        st.caption("The complete illustrated protocol is revealed only after all practical decisions have been completed.")
        for i, item in enumerate(steps):
            stage, explanation, choices, purpose, importance = item
            record = records.get(str(i), {})
            with st.container(border=True):
                st.markdown(f"### Step {i+1}. {stage}")
                st.markdown(_lab_diagram(lab_name, stage, i+1, total), unsafe_allow_html=True)
                st.markdown("#### Detailed explanation")
                st.write(explanation)
                a, b = st.columns(2)
                with a:
                    st.markdown("**Purpose of this step**")
                    st.write(purpose)
                with b:
                    st.markdown("**Importance in the overall procedure**")
                    st.write(importance)
                st.markdown("**How to understand this stage**")
                st.write(
                    f"This stage belongs in the workflow because it supports the next part of the procedure: {purpose} "
                    f"When reviewing the experiment, check that the decision is consistent with the stated objective and that its limitations are respected. {importance}"
                )
                selected = record.get("selected", "Not answered")
                if selected == stage:
                    st.success("Your decision: correct")
                else:
                    st.error("Your decision: incorrect")
                    st.markdown(f"**Your choice:** {selected}")
                    st.markdown(f"**Correct decision:** {stage}")
        st.divider()
        st.markdown("### Final learning summary")
        st.write(lab.get("summary", "Review the sequence, controls, interpretation and limitations before applying concepts in supervised laboratory teaching."))
        if st.button("Repeat this experiment", type="primary", key=key+"_repeat"):
            for suffix in ("_done", "_index", "_records", "_shuffled_choices"):
                st.session_state.pop(key+suffix, None)
            st.rerun()
    else:
        idx = int(st.session_state.get(key+"_index", 0))
        records = st.session_state.get(key+"_records", {})
        score = sum(1 for item in records.values() if item.get("correct"))
        st.progress(idx / total)
        c1, c2, c3 = st.columns(3)
        c1.metric("Current step", f"{idx+1} / {total}")
        c2.metric("Correct so far", f"{score}")
        c3.metric("Reference protocol", "Locked 🔒")
        stage, explanation, choices, purpose, importance = steps[idx]
        with st.container(border=True):
            st.markdown(f"### Decision {idx+1}: {lab_name}")
            st.markdown(_lab_diagram(lab_name, "Decision checkpoint", idx+1, total), unsafe_allow_html=True)
            st.markdown("#### Your practical task")
            st.write(lab.get("challenges", [])[idx] if lab.get("challenges") else "Choose the best next decision for this stage of the simulated workflow.")
            st.caption("The correct sequence, explanation and final algorithm remain hidden until you complete every step.")
            with st.form(key=key+f"_form_{idx}"):
                display_choices = st.session_state[shuffle_key][str(idx)]
                selected = st.radio("Choose the best next action", display_choices, index=None, key=key+f"_choice_{idx}")
                submitted = st.form_submit_button("Submit and continue", type="primary", use_container_width=True)
            if submitted:
                if not selected:
                    st.error("Please select an answer before continuing.")
                else:
                    records[str(idx)] = {"selected": selected, "correct": selected == stage}
                    st.session_state[key+"_records"] = records
                    if idx + 1 >= total:
                        st.session_state[key+"_done"] = True
                    else:
                        st.session_state[key+"_index"] = idx + 1
                    st.rerun()
        st.caption("Choose the best action at each checkpoint. The correct sequence and detailed teaching explanations remain hidden until all steps are completed.")

    st.divider()
    st.caption("Learning assessment: one practical decision per step. After completion, the final review explains every stage of the correct sequence, including its purpose, importance and place in the overall workflow. This activity is formative and does not certify practical competency.")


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
    st.markdown(""" - Crystal Violet stained-area percentage is a threshold-based image metric. - Crystal Violet staining does not distinguish viable from non-viable cells. - Pixel counts can be converted to physical dimensions only when a known scale is supplied. - Area conversion assumes square pixels and a valid image calibration. - Morphology and staining observations alone do not establish species identity. - Treatment-group graphs are descriptive and require biological replication and appropriate statistical analysis. """)
    st.subheader("Conventional image analysis and limitations")
    st.markdown(""" - Rule-Based Image Analysis uses classical computer-vision operations and geometric descriptors; it does not require an AI model or external API. - It reports segmentation-dependent pixel coverage, object count, area, dimensions, aspect ratio and circularity. - Morphology labels are image descriptors only and cannot confirm organism identity, Gram reaction, viability or biofilm thickness. - Physical dimensions require valid image scale calibration. - Inspect masks and overlays and validate the method against manually annotated reference images before research use. """)
    st.subheader("AI module and limitations")
    st.markdown(""" - AI Laboratory supports labelled image storage, baseline Random Forest training, hold-out evaluation and model saving for morphology, maturity and organism-image classification. - AI Predictions applies a saved model to a new image and displays class scores. - These baseline features are not a validated deep-learning diagnostic system. Species predictions require independent reference confirmation. - AI Segmentation provides a pixel-level Random Forest baseline trained from paired images and human-annotated binary masks. It requires representative annotations and independent validation. - Biofilm Transport Simulation provides a simplified 2D advection–diffusion exploration, not a validated CFD or pharmacokinetic model. - Avoid mixing images from the same biological replicate across training and test sets. Use independent experiments for final validation. """)
    st.caption("MICRO-SCOPE360 · Integrated microbiology, research, AI and learning platform")



# ============================================================
# MICROSCOPE360 — HUGGING FACE CLOUD STORAGE TEST
# ============================================================

if st.sidebar.button("Test Cloud Storage", key="hf_storage_test"):

    try:
        # 1. Read credentials from Streamlit Secrets
        cfg = st.secrets["hf_s3"]

        endpoint_url = cfg["endpoint_url"]
        bucket = cfg["bucket_name"]

        # 2. Establish S3 connection
        s3 = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=cfg["aws_access_key_id"],
            aws_secret_access_key=cfg["aws_secret_access_key"],
            config=Config(
                region_name="us-east-1",
                s3={"addressing_style": "path"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

        st.info("Connecting to Hugging Face storage...")

        # 3. Create object-listing paginator
        paginator = s3.get_paginator("list_objects_v2")

        image_extensions = (
            ".jpg", ".jpeg", ".png", ".tif", ".tiff",
            ".bmp", ".webp"
        )

        image_file = None
        total_checked = 0

        # 4. Search for an image in the bucket
        for page in paginator.paginate(
            Bucket=bucket,
            PaginationConfig={
                "MaxItems": 500,
                "PageSize": 100
            }
        ):
            for item in page.get("Contents", []):
                total_checked += 1
                key = item["Key"]

                if key.lower().endswith(image_extensions):
                    image_file = item
                    break

            if image_file:
                break

        st.success("Hugging Face connection successful!")
        st.write("Bucket:", bucket)
        st.write("Objects checked:", total_checked)

        # 5. Retrieve and display a test image
        if image_file:

            image_key = image_file["Key"]

            st.info("Downloading test image from cloud storage...")

            response = s3.get_object(
                Bucket=bucket,
                Key=image_key
            )

            image_bytes = response["Body"].read()

            # 6. Open TIFF or other supported image format
            with Image.open(BytesIO(image_bytes)) as original:

                original.seek(0)
                original.load()

                image_format = original.format
                image_array = np.asarray(original)

                # Grayscale images, including 16-bit TIFF
                if image_array.ndim == 2:

                    image_array = image_array.astype(np.float32)
                    image_array = np.nan_to_num(image_array)

                    low, high = np.percentile(
                        image_array, [1, 99]
                    )

                    if high > low:
                        image_array = (
                            (image_array - low)
                            * 255.0 / (high - low)
                        )
                    else:
                        image_array = np.zeros_like(image_array)

                    image_array = np.clip(
                        image_array, 0, 255
                    ).astype(np.uint8)

                    display_image = Image.fromarray(
                        image_array
                    ).convert("RGB")

                # RGB or RGBA images
                elif (
                    image_array.ndim == 3
                    and image_array.shape[-1] in (3, 4)
                ):

                    image_array = image_array.astype(np.float32)
                    image_array = np.nan_to_num(image_array)

                    low, high = np.percentile(
                        image_array, [1, 99]
                    )

                    if high > low:
                        image_array = (
                            (image_array - low)
                            * 255.0 / (high - low)
                        )

                    image_array = np.clip(
                        image_array, 0, 255
                    ).astype(np.uint8)

                    display_image = Image.fromarray(
                        image_array
                    ).convert("RGB")

                # Unusual or multi-channel TIFF images
                else:

                    if image_array.ndim == 3:
                        image_array = image_array[:, :, 0]

                    image_array = image_array.astype(np.float32)
                    image_array = np.nan_to_num(image_array)

                    low, high = np.percentile(
                        image_array, [1, 99]
                    )

                    if high > low:
                        image_array = (
                            (image_array - low)
                            * 255.0 / (high - low)
                        )
                    else:
                        image_array = np.zeros_like(image_array)

                    image_array = np.clip(
                        image_array, 0, 255
                    ).astype(np.uint8)

                    display_image = Image.fromarray(
                        image_array
                    ).convert("RGB")

            # 7. Show retrieval information
            st.success("Cloud image retrieval successful!")

            st.write("Retrieved file:", image_key)
            st.write("Image dimensions:", display_image.size)
            st.write("Image format:", image_format)
            st.write("Downloaded size:", len(image_bytes), "bytes")

            # 8. Display the image
            st.image(
                display_image,
                caption="MICROSCOPE360 — Image retrieved from cloud storage",
                use_container_width=True
            )

        else:

            st.warning(
                "Bucket access works, but no supported image "
                "was found among the first 500 objects checked."
            )

    except Exception as e:

        st.error("Cloud storage test failed.")
        st.exception(e)




# M
