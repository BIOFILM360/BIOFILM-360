import streamlit as st
import streamlit.components.v1 as components
import sqlite3
import json
import csv
import hashlib
import secrets
import hmac
import random
import time
import html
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



# Four additional practicals complete the agreed ten-practical learning set.
def _build_added_lab(stages, intro, summary):
    challenges=[]
    steps=[]
    for stage, explanation, purpose, importance, challenge in stages:
        challenges.append(challenge)
        distractors=[
            "Skip this stage and proceed directly to the final result",
            "Use an unrelated reagent or instrument from another practical",
        ]
        steps.append((stage, explanation, [stage, *distractors], purpose, importance))
    return {"intro":intro, "summary":summary, "challenges":challenges, "steps":steps}

LABS.update({
 "Microscope operation": _build_added_lab([
  ("Identify the microscope and its components", "Recognise the eyepiece, objectives, stage, condenser, illumination control and focusing controls before beginning. Different microscope designs may arrange controls differently.", "Establishes which components control viewing, illumination and focus.", "Correct component recognition reduces handling errors and supports safe use.", "You are at an unfamiliar teaching microscope. What should you identify first?"),
  ("Check the instrument and prepare the workspace", "Check that the microscope is stable, the optical surfaces appear clean and the workspace is clear. Report damage rather than attempting an improvised repair.", "Confirms that the instrument is suitable for a teaching session.", "A stable, clean instrument improves image quality and reduces avoidable damage.", "Before placing a slide, what should be checked?"),
  ("Select and orient the prepared slide", "Use an appropriately labelled prepared teaching slide and orient the coverslip and specimen area for viewing. Handle glass carefully by its edges.", "Places the specimen in the correct viewing position.", "Correct orientation makes the specimen easier to locate and protects the slide.", "The prepared slide is ready. What is the next sensible action?"),
  ("Secure the slide on the stage", "Position the slide on the stage and secure it using the stage holder. Keep fingers clear of moving mechanical parts.", "Keeps the specimen stable during examination.", "A stable slide prevents drift and accidental contact with the objective.", "How should the slide be held during examination?"),
  ("Select the starting objective", "Begin with the lowest-power objective suitable for locating the specimen. The field of view is wider and the working distance is greater at lower magnification.", "Makes it easier to find the specimen and establish an initial view.", "Starting at low power reduces the risk of striking the slide with an objective.", "Which objective is most appropriate for initially locating a specimen?"),
  ("Adjust illumination and diaphragm", "Adjust illumination and the condenser/diaphragm to obtain even, comfortable contrast. Excessive brightness can reduce visible detail.", "Optimises contrast and illumination for the specimen.", "Good illumination helps distinguish structures without unnecessary glare.", "The field looks washed out. Which controls should be reviewed?"),
  ("Bring the specimen into focus", "Use the appropriate focusing control for the selected objective and microscope design. Watch the specimen image rather than looking away from the viewing field.", "Produces a sharp image of the specimen.", "Careful focusing protects the slide and improves interpretation.", "The specimen is visible but blurred. What is the goal of the next adjustment?"),
  ("Centre the area of interest", "Move the slide using the mechanical stage controls to centre the area of interest before increasing magnification.", "Places the target structure in the centre of the field.", "The field becomes smaller at higher magnification, so centring first prevents losing the specimen.", "Before changing to a higher objective, what should be done with the target?"),
  ("Increase magnification appropriately", "Move to a higher-power objective only when needed and follow the microscope's design. Use fine focusing as appropriate; oil immersion is only for an oil-compatible objective and trained instruction.", "Reveals finer detail when the specimen and objective permit it.", "Correct objective selection preserves image quality and prevents equipment damage.", "You need more detail. What should guide the choice of the next objective?"),
  ("Record observations and leave the microscope safely", "Record magnification, specimen features and limitations. Return the instrument to the designated storage condition according to the teaching laboratory's procedure.", "Creates a traceable observation and protects the instrument after use.", "Good documentation and safe shutdown support reproducibility and equipment care.", "What belongs in the final observation record?"),
 ], "Practise the sequence of setting up, focusing and examining a prepared teaching slide. The simulator represents microscope controls and safe handling concepts.", "Microscope operation depends on correct objective selection, illumination, focusing, slide positioning and careful observation. The simulator does not replace hands-on instruction."),
 "Agar plate inoculation — conceptual model": _build_added_lab([
  ("Confirm the learning objective and approved teaching material", "Identify the purpose of the demonstration and use only institution-approved, appropriately supervised teaching material. This model does not provide culture conditions or instructions for handling unknown organisms.", "Defines the educational task and its biosafety boundaries.", "Material identity and supervision determine whether a practical activity is appropriate.", "Before beginning the plate simulation, what must be confirmed?"),
  ("Label the plate conceptually", "The plate identity should be traceable and linked to the relevant teaching exercise. The label is represented on the digital plate in this model.", "Maintains sample traceability.", "Clear labelling prevents mix-ups during observation and recording.", "What prevents confusion between teaching plates?"),
  ("Recognise the agar surface", "The agar surface is the visual medium in this teaching model. Its appearance can influence how a simulated pattern is interpreted.", "Introduces the surface on which the conceptual pattern is represented.", "Understanding the medium helps learners distinguish the plate from the sample and tools.", "What is the role of the agar surface in the model?"),
  ("Select the appropriate conceptual transfer tool", "Choose the transfer tool represented by the approved teaching scenario. The animation is symbolic and does not demonstrate real transfer technique.", "Links the sample concept to the plate model.", "Tool selection is part of understanding contamination control and method design.", "Which item represents the transfer tool in this simulation?"),
  ("Choose a teaching pattern", "Select the conceptual plate pattern relevant to the learning objective. Different patterns are used to teach distribution, isolation concepts or surface coverage.", "Connects the plate layout to the purpose of the exercise.", "The intended pattern determines what observations can reasonably be made.", "What should guide the choice of a plate pattern?"),
  ("Review the simulated distribution", "Observe how the digital pattern is distributed across the plate. This is an illustrative graphic, not a growth prediction or a validated culture result.", "Builds visual recognition of distribution patterns.", "Distribution affects the quality of subsequent observation.", "After selecting a pattern, what should you inspect?"),
  ("Consider separation and interpretability", "Assess whether the simulated pattern would allow individual features to be distinguished. Do not infer species identity from colony appearance alone.", "Checks whether the display supports meaningful observation.", "Crowded or overlapping features can limit interpretation.", "What makes a plate pattern difficult to interpret?"),
  ("Review controls and contamination awareness", "Consider appropriate controls and contamination-prevention principles under the institution's approved SOP. The simulation does not teach organism propagation or incubation settings.", "Highlights quality assurance and contamination awareness.", "Without suitable controls, unexpected appearances may be misinterpreted.", "What should be considered before accepting an observation?"),
  ("Document the observation", "Record the teaching plate identity, displayed pattern, observations and limitations. Treat the simulated display as a learning illustration only.", "Creates a clear record of the exercise.", "Documentation supports comparison and review.", "What information should be recorded from the simulated plate?"),
  ("Apply safe completion and disposal principles", "Finish by following the institution's approved containment and disposal rules for the actual material used in teaching. The digital model itself is not a disposal guide.", "Reinforces responsible completion of a microbiology practical.", "Safe completion is part of every laboratory workflow.", "How should real teaching materials be handled after the practical?"),
 ], "A biosafety-limited visual model of agar plate labelling, pattern selection, distribution and interpretation. It deliberately omits operational culture conditions and organism-handling instructions.", "Plate-based practicals require traceability, appropriate teaching material, quality controls, careful observation and institution-approved biosafety procedures. Appearance alone does not identify an organism."),
 "Biofilm formation and Crystal Violet analysis": _build_added_lab([
  ("Define the comparison and research question", "State what is being compared, such as an untreated reference and clearly defined experimental groups. Distinguish the biological question from the image-analysis method.", "Defines the comparison before measurements are made.", "A clear question prevents selecting measurements after seeing the results.", "Before opening the simulated plate, what should be defined?"),
  ("Set up sample identity and replicate labels", "Assign unique sample identifiers and replicate labels to each represented group. Keep the relationship between image, sample and treatment traceable.", "Maintains the link between observations and experimental groups.", "Traceability is essential for comparing replicates and avoiding mix-ups.", "How do you keep the wells and images linked to the correct group?"),
  ("Identify the untreated comparison group", "The untreated group provides a reference for evaluating relative differences. It should be defined consistently with the experimental question.", "Provides a baseline for interpreting group differences.", "Treatment-associated changes cannot be described clearly without a suitable comparator.", "Which group provides the baseline for a treatment comparison?"),
  ("Select the treatment groups conceptually", "Choose the treatment labels represented in the demonstration. The model does not specify concentrations, exposure periods or wet-lab treatment instructions.", "Organises the groups being compared.", "Clear group definitions are required for valid analysis.", "What should determine the treatment labels in the model?"),
  ("Review the biofilm image or plate representation", "Inspect the teaching representation and confirm that the image belongs to the intended sample and imaging modality. Crystal Violet plate images and microscopy images should not be treated as interchangeable.", "Confirms the source and type of image being analysed.", "Different imaging modalities represent different structures and require appropriate interpretation.", "What should you check before analysing an uploaded biofilm image?"),
  ("Select the region of interest", "Choose a representative region of interest (ROI) and avoid including labels, well edges or unrelated background. Apply the same selection logic across comparable images.", "Defines the area used for quantitative image analysis.", "Inconsistent ROI selection can create artificial differences between groups.", "What is the purpose of selecting an ROI?"),
  ("Review the Crystal Violet signal mask", "Inspect the digital mask to see which pixels are classified as stain-associated signal. The mask is an image-analysis estimate and can be affected by lighting, background and threshold choice.", "Separates the detected stain-associated region from the background.", "Mask quality directly influences calculated coverage and area measurements.", "What does the black-and-white mask represent?"),
  ("Review quantitative measurements", "Examine measurements such as stained-area coverage, stained area and intensity descriptors. Each value describes image signal, not living-cell count or viability.", "Converts the selected image region into measurable descriptors.", "Understanding measurement meaning prevents overclaiming biological conclusions.", "What does stained-area coverage quantify?"),
  ("Compare treatment groups with the reference", "Compare replicate-level measurements with the untreated reference and inspect variation. A difference in staining may reflect biomass-associated material, staining variation or image-capture differences.", "Summarises observed differences between groups.", "Controls, replicates and consistent imaging are needed before attributing a difference to treatment.", "How should treatment-associated image differences be assessed?"),
  ("Report findings and limitations", "Report the image modality, ROI method, measurements, replicate structure and limitations. Crystal Violet staining does not directly measure viability and image-derived differences do not alone prove treatment efficacy.", "Produces a scientifically cautious interpretation.", "Transparent limitations protect against claims beyond the method's evidence.", "What important limitation should accompany a Crystal Violet image result?"),
 ], "A simulated biofilm research workflow covering controls, group labels, image review, ROI selection, mask inspection, measurements and cautious treatment comparison. It does not prescribe experimental growth or treatment conditions.", "Crystal Violet image analysis quantifies stain-associated image features such as coverage and intensity. It does not directly measure viability, and treatment effects require controlled experiments, replicates and suitable independent measurements."),
 "Complement Fixation Test (CFT)": _build_added_lab([
  ("Define the antigen–antibody question", "Clarify which antigen–antibody relationship the test is intended to investigate and ensure the teaching example uses a defined assay system.", "Establishes the immunological question being tested.", "The interpretation depends on the identity and suitability of the assay components.", "What should be established before interpreting a complement fixation test?"),
  ("Identify the patient or test serum role", "The test serum is assessed for the relevant antibody activity in the context of the selected assay. The simulator uses a labelled teaching sample rather than patient material.", "Identifies the sample whose antibody activity is being evaluated.", "Sample identity and appropriate controls are essential for valid interpretation.", "Which component represents the test sample in the model?"),
  ("Select the corresponding antigen conceptually", "The antigen must correspond to the intended antibody question. The simulation represents antigen selection without giving reagent preparation or assay operating conditions.", "Provides the specific binding partner for the test antibody.", "An inappropriate antigen can lead to an uninterpretable result.", "Which component must correspond to the antibody being investigated?"),
  ("Understand the role of complement", "Complement is a functional component that may be consumed when the relevant antigen–antibody reaction occurs. Its availability is assessed indirectly through the indicator system.", "Connects the primary immune reaction to the indicator reaction.", "Complement consumption is the central principle behind the test.", "What is the role of complement in this assay?"),
  ("Review the primary antigen–antibody reaction", "In the conceptual positive pathway, a specific antigen–antibody reaction fixes or consumes complement. The model illustrates this as complement becoming unavailable to the indicator system.", "Represents the primary immune-complex event.", "This event determines the direction of the later indicator reaction.", "What happens to complement in the positive fixation pathway?"),
  ("Introduce the indicator system conceptually", "The indicator system uses sensitised red blood cells as a visible readout of whether complement remains available. This is represented symbolically in the simulator.", "Provides a visible readout of residual complement activity.", "Without the indicator system, complement fixation is not read through haemolysis.", "Which component provides the visible indicator reaction?"),
  ("Observe the simulated haemolysis outcome", "If complement remains available, it can act in the indicator system and haemolysis occurs. If complement has been fixed in the primary reaction, the indicator red cells remain intact.", "Links complement availability to the observed red-cell outcome.", "Correctly distinguishing haemolysis from no haemolysis is essential for interpretation.", "What does haemolysis indicate about complement availability?"),
  ("Compare positive and negative control patterns", "Review the expected control behaviour before assigning a result. Controls establish that the antigen, serum, complement and indicator system behaved appropriately.", "Checks that the indicator system and assay conditions support interpretation.", "Unexpected controls can invalidate the sample result.", "Why must the control patterns be checked before reading the sample?"),
  ("Interpret the test result", "No haemolysis in a valid test system is consistent with complement fixation and a positive reaction. Haemolysis indicates that complement remained available and is consistent with a negative reaction, subject to valid controls.", "Assigns the result using the defined CFT principle.", "Confusing haemolysis with complement fixation reverses the interpretation.", "In a valid CFT, what does no haemolysis indicate?"),
  ("Document the result and limitations", "Record the sample identity, control outcomes, haemolysis observation, interpretation and limitations. The test is an indirect immunological method and must be interpreted using the validated assay procedure.", "Creates a traceable result with appropriate context.", "Accurate reporting prevents the indicator reaction from being mistaken for direct organism detection.", "What should be included in the final CFT report?"),
 ], "An interactive conceptual Complement Fixation Test model showing the primary antigen–antibody reaction, complement availability and sensitised red-cell indicator outcome.", "In a valid CFT, a positive reaction fixes/consumes complement, so indicator red cells remain intact (no haemolysis). A negative reaction leaves complement available, producing haemolysis in the indicator system."),
})

# A common drag/tap simulation engine. Each practical supplies its own sequence
# and visual objects; the original Streamlit decision quiz remains unchanged.
INTERACTIVE_BENCHES = {
 "PCR — DNA amplification": [
  ("question","🧭","Define assay question"),("sample","🧬","Review DNA sample"),("primers","🧩","Select primers"),("components","🧪","Review reaction components"),("controls","🎛️","Set controls"),("workflow","🧼","Contamination control"),("cycles","🔁","Thermal-cycle concept"),("detection","📈","Choose detection"),("quality","🔎","Review run quality"),("report","📝","Record result")],
 "Ouchterlony — double immunodiffusion": [
  ("question","🧭","Define comparison"),("gel","🟨","Select gel plate"),("layout","🕳️","Plan well layout"),("antibody","🟣","Place antibody well"),("antigen_a","🔵","Place antigen A"),("antigen_b","🟢","Place antigen B"),("diffusion","〰️","Observe diffusion"),("lines","➰","Inspect precipitin lines"),("pattern","🔍","Classify line pattern"),("record","📝","Record interpretation")],
 "Gram staining": [
  ("smear","🧫","Prepare teaching smear"),("dry","🌬️","Review smear preparation"),("fix","🔥","Understand fixation concept"),("crystal","🟣","Apply primary stain"),("iodine","🟤","Apply mordant concept"),("decolorizer","💧","Observe differential decolorization"),("safranin","🩷","Apply counterstain"),("rinse","🚿","Review rinse stage"),("microscope","🔬","Examine stained cells"),("interpret","🔎","Interpret Gram reaction")],
 "Antimicrobial susceptibility — disk diffusion": [
  ("question","🧭","Confirm test purpose"),("organism","🧫","Confirm test organism"),("plate","🟡","Select teaching plate"),("inoculum","🧪","Review inoculum concept"),("discs","💊","Place antimicrobial discs"),("incubation","⏳","Review validated test stage"),("zones","⭕","Observe inhibition zones"),("measure","📏","Measure zones"),("breakpoints","📊","Apply valid breakpoints"),("report","📝","Record interpretation")],
 "Chicken-egg inoculation — conceptual model": [
  ("purpose","🧭","Define learning objective"),("model","🥚","Select egg model"),("identity","🏷️","Confirm sample identity"),("safety","🛡️","Review biosafety boundary"),("route","📍","Identify route conceptually"),("controls","🎛️","Review controls"),("observation","🔎","Observe model outcome"),("interpret","📊","Interpret evidence"),("limitations","⚠️","Review limitations"),("record","📝","Record learning outcome")],
 "ELISA — enzyme-linked immunosorbent assay": [
  ("format","🧭","Choose ELISA format"),("plate","🧫","Select plate"),("capture","🟦","Identify capture component"),("block","🛡️","Represent blocking"),("sample","🧪","Add sample conceptually"),("wash","💧","Represent washing"),("detection","🟣","Add detection component"),("substrate","🎨","Develop signal conceptually"),("reader","📟","Read signal"),("controls","📊","Interpret controls")],
 "Microscope operation": [
  ("instrument","🔬","Identify microscope"),("check","🧽","Check instrument"),("slide","🪟","Orient slide"),("stage","📌","Secure slide"),("objective","🔍","Select starting objective"),("light","💡","Adjust illumination"),("focus","🎯","Focus specimen"),("centre","↔️","Centre specimen"),("magnify","🔎","Increase magnification"),("record","📝","Record observations")],
 "Agar plate inoculation — conceptual model": [
  ("safety","🛡️","Confirm teaching safety"),("label","🏷️","Label teaching plate"),("agar","🟡","Select agar model"),("tool","🧪","Select transfer tool"),("pattern","〰️","Choose pattern"),("distribute","🖌️","Represent distribution"),("separation","🔍","Review separation"),("controls","🎛️","Review controls"),("record","📝","Record observation"),("dispose","♻️","Complete safely")],
 "Biofilm formation and Crystal Violet analysis": [
  ("question","🧭","Define comparison"),("labels","🏷️","Label sample groups"),("control","⚪","Set untreated reference"),("treatment","🧪","Select treatment groups"),("image","🖼️","Review biofilm image"),("roi","🔲","Select ROI"),("mask","◩","Inspect stain mask"),("measure","📏","Review measurements"),("compare","📊","Compare groups"),("report","📝","Report limitations")],
 "Complement Fixation Test (CFT)": [
  ("question","🧭","Define antigen-antibody question"),("serum","🩸","Select test serum"),("antigen","🧫","Select corresponding antigen"),("complement","🧩","Review complement role"),("reaction","🔗","Represent primary reaction"),("indicator","🔴","Add indicator system"),("haemolysis","🫧","Observe haemolysis"),("controls","🎛️","Review controls"),("interpret","📊","Interpret CFT"),("report","📝","Record result")],
}

def _interactive_bench_html(lab_name):
    'Three.js 3D practical simulator shared by all ten virtual laboratories.'
    items = INTERACTIVE_BENCHES.get(lab_name, [])
    safe_name = html.escape(lab_name)
    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    lab_json = json.dumps(lab_name, ensure_ascii=False).replace("</", "<\\/")
    return r'''<!doctype html> <html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"> <title>''' + safe_name + r''' · 3D virtual practical</title> <style> *{box-sizing:border-box}body{margin:0;background:#edf2ff;color:#18343b;font-family:Arial,sans-serif}.wrap{padding:11px}.head{display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap}h3{margin:2px 0;font-size:18px}.hint{font-size:11px;color:#60777b}.layout{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(230px,.8fr);gap:10px;margin-top:10px}.panel{background:white;border:1px solid #d8e3e6;border-radius:14px;padding:11px;min-width:0}.viewport{height:430px;position:relative;border-radius:14px;overflow:hidden;background:radial-gradient(ellipse at 50% 30%,#ffffff,#dce7ff 58%,#c8d7f3 100%);border:1px solid #b7c9ed;box-shadow:inset 0 0 35px #8ba8d633}.viewport canvas{width:100%;height:100%;display:block}.overlay{position:absolute;left:10px;top:9px;padding:6px 9px;border-radius:8px;background:#ffffffd9;font-size:11px;color:#38545b;pointer-events:none}.tools{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}.btn{border:0;border-radius:9px;padding:9px 11px;background:linear-gradient(135deg,#6756d8,#277fc7);color:white;font-weight:700;cursor:pointer}.btn.alt{background:#e7eff0;color:#24454d}.btn:disabled{opacity:.4}.step{display:flex;justify-content:space-between;gap:8px;margin-top:10px;font-weight:700;font-size:13px}.step small{font-weight:400;color:#647b80}.bar{height:7px;background:#e6edef;border-radius:20px;margin:8px 0;overflow:hidden}.bar span{height:100%;display:block;background:linear-gradient(90deg,#24b6a5,#6575ed);transition:width .3s}.explain{font-size:12px;line-height:1.45;min-height:35px;color:#405b60}.stage-list{display:grid;gap:5px;max-height:300px;overflow:auto;margin-top:8px}.stage{display:flex;align-items:center;gap:7px;padding:7px;border-radius:8px;background:#f3f7f8;font-size:11px}.stage.active{background:#e6e5ff;outline:1px solid #9286ef}.stage.done{background:#e1f7ed}.stage.done{color:#34745b}.num{width:21px;height:21px;border-radius:50%;display:grid;place-items:center;background:#dce7e8;flex-shrink:0;font-weight:700}.active .num{background:#147c7c;color:#fff}.readout{margin-top:8px;background:#eef6f5;padding:8px;border-radius:8px;font-size:11px;min-height:35px;line-height:1.4}.note{font-size:10px;color:#718286;line-height:1.4;margin-top:8px}@media(max-width:700px){.layout{grid-template-columns:1fr}.viewport{height:350px}.stage-list{grid-template-columns:repeat(2,minmax(0,1fr));max-height:none}} </style></head><body><div class="wrap"><div class="head"><h3>''' + safe_name + r''' · 3D interactive practical</h3><span class="hint">Drag objects with left mouse · drag empty space to orbit · scroll to zoom</span></div> <div class="layout"><section class="panel"><div class="viewport" id="view"><div class="overlay" id="sceneLabel">3D laboratory loading…</div></div> <div class="step"><span id="stepName">Ready to begin</span><small id="counter">Step 0 / 0</small></div><div class="bar"><span id="bar" style="width:0%"></span></div><div class="explain" id="explain">Start the simulation, explore the 3D scene and interact with the objects.</div> <div class="tools"><button class="btn" id="next">Start practical →</button><button class="btn alt" id="prev">← Previous</button><button class="btn alt" id="reset">Reset</button><button class="btn alt" id="home">Reset camera</button></div><div class="readout" id="readout">Drag an object to move it, or select it to perform the current stage. The model changes as you work.</div></section> <aside class="panel"><b style="font-size:13px">Practical stages</b><div class="stage-list" id="stages"></div><div class="note">Interaction: drag an object to reposition it; drag empty bench space to orbit; scroll to zoom. On touchscreens, drag objects with one finger. Educational simulation only. Follow institutional SOPs and supervision for real laboratory work. This visual model does not provide operational culture conditions, reagent concentrations or clinical instructions.</div></aside></div></div> <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script> <script> (()=>{const lab=__LAB__,data=__ITEMS__;let step=-1,selected=null,objects=[],anim=0,renderer,scene,camera,root,raycaster,mouse,drag=false,px=0,py=0,rotX=-.45,rotY=.45,zoom=1; const $=id=>document.getElementById(id),is=(s)=>lab.toLowerCase().includes(s); const descriptions={ "PCR — DNA amplification":["Inspect the DNA template in the 3D molecular scene.","Review the sample represented in the reaction vessel.","Select the primer objects and see their target-binding role.","Inspect the conceptual reaction components.","Review the positive, negative and no-template controls.","Explore the contamination-control workflow.","Watch DNA strands separate, primers bind and new strands extend.","Inspect the amplification signal model.","Review whether the controls support interpretation.","Record the result and limitations."], "Ouchterlony — double immunodiffusion":["Inspect the agar gel and comparison wells.","Select the gel plate as the diffusion medium.","Review the well arrangement.","Inspect the antibody well.","Inspect antigen A.","Inspect antigen B.","Watch antigen and antibody diffuse through the gel.","Observe precipitin lines where immune complexes form.","Compare identity, partial identity and non-identity patterns.","Record the interpretation and limitations."], "Gram staining":["Prepare the teaching smear on the virtual slide.","Review the smear preparation and drying concept.","Understand why fixation helps retain the specimen on the slide.","Apply the primary stain in the model.","Apply the mordant concept and observe its role.","Observe the differential decolorization effect on the two teaching cell groups.","Apply the counterstain and compare cell colours.","Review the rinse stage and its role in removing excess stain.","Examine the stained cells under the virtual microscope.","Interpret Gram reaction together with cell shape and arrangement."], "Antimicrobial susceptibility — disk diffusion":["Inspect the prepared agar plate model.","Review organism and method suitability.","Select the agar plate.","Review the standardized inoculum concept.","Inspect the antimicrobial discs.","Represent the validated test stage.","Watch inhibition zones appear around the discs.","Select and inspect a zone for measurement.","Review organism-specific breakpoints and quality control.","Record interpretation and limitations."], "Chicken-egg inoculation — conceptual model":["Inspect the 3D egg anatomy model.","Select the digital egg model.","Review the case identity.","Review biosafety boundaries.","Explore anatomical structures and route concepts only.","Review the role of controls.","Observe the conceptual model outcome.","Interpret only evidence supported by the model.","Review limitations.","Record the learning outcome."], "ELISA — enzyme-linked immunosorbent assay":["Inspect the 3D microplate.","Select the solid support.","Inspect the capture component.","Represent blocking of unused binding sites.","Introduce the target conceptually.","Represent removal of unbound components.","Inspect enzyme-linked detection.","Watch the colour signal develop in the wells.","Read the model signal.","Compare controls and calibration."], "Microscope operation":["Inspect the microscope components.","Check the instrument model.","Place the prepared slide on the stage.","Secure and position the slide.","Select the starting objective.","Adjust illumination.","Use the focus control and observe the field sharpen.","Centre the specimen.","Change magnification and refocus.","Record observations and limitations."], "Agar plate inoculation — conceptual model":["Inspect the teaching plate and safety boundary.","Review the plate label.","Select the agar model.","Inspect the conceptual transfer tool.","Choose a teaching distribution pattern.","Watch the simulated distribution path.","Observe the conceptual separation pattern.","Review controls and contamination awareness.","Record the observation.","Review safe disposal principles."], "Biofilm formation and Crystal Violet analysis":["Inspect the sample plate and research question.","Review sample and replicate labels.","Set the untreated reference group.","Compare conceptual treatment groups.","Inspect image identity and modality.","Select the region of interest conceptually.","Watch the stain mask overlay appear.","Review coverage and intensity measurements.","Compare groups and replicate variation.","Report what image-derived measurements can and cannot establish."], "Complement Fixation Test (CFT)":["Inspect the test reaction and indicator system.","Select the test serum model.","Select the corresponding antigen model.","Review complement's role.","Represent the primary antigen-antibody reaction.","Introduce the indicator red-cell system conceptually.","Observe intact cells or haemolysis in the model.","Review the required controls.","Interpret fixation correctly in a valid system.","Record the result and limitations."]}; const desc=descriptions[lab]||data.map(x=>x[2]); function mat(color,rough=.55,metal=0){return new THREE.MeshStandardMaterial({color,roughness:rough,metalness:metal})} function mesh(geo,color,x,y,z,opts={}){let m=new THREE.Mesh(geo,mat(color,opts.rough??.5,opts.metal??0));m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;m.userData.label=opts.label||'Laboratory object';m.userData.baseColor=color;m.userData.draggable=opts.draggable!==false;root.add(m);objects.push(m);return m} function textSprite(text,x,y,z){let c=document.createElement('canvas');c.width=512;c.height=96;let ctx=c.getContext('2d');ctx.fillStyle='#18343b';ctx.font='bold 34px Arial';ctx.textAlign='center';ctx.fillText(text,256,58);let tex=new THREE.CanvasTexture(c),sp=new THREE.Sprite(new THREE.SpriteMaterial({map:tex,transparent:true}));sp.position.set(x,y,z);sp.scale.set(2.5,.48,1);root.add(sp)} function cylinder(x,y,z,r1,r2,h,color,label){let m=mesh(new THREE.CylinderGeometry(r1,r2,h,32),color,x,y,z,{label});return m} function sphere(x,y,z,r,color,label){return mesh(new THREE.SphereGeometry(r,24,16),color,x,y,z,{label})} function buildScene(){const host=$('view');scene=new THREE.Scene();scene.background=new THREE.Color('#e8f0f3');camera=new THREE.PerspectiveCamera(42,host.clientWidth/host.clientHeight,.1,100);camera.position.set(7,6,9);renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(host.clientWidth,host.clientHeight);renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;host.insertBefore(renderer.domElement,host.firstChild);scene.add(new THREE.HemisphereLight(0xffffff,0x879ba2,1.35));let light=new THREE.DirectionalLight(0xffffff,1.25);light.position.set(5,9,6);light.castShadow=true;scene.add(light);root=new THREE.Group();scene.add(root);raycaster=new THREE.Raycaster();mouse=new THREE.Vector2();mesh(new THREE.BoxGeometry(12,.35,8),0xc7d6da,0,-.25,0,{label:'Laboratory bench',draggable:false});mesh(new THREE.BoxGeometry(12,.12,8),0xeaf0f1,0,-.05,0,{label:'Bench surface',draggable:false});buildObjects();renderer.domElement.style.touchAction='none';renderer.domElement.style.cursor='grab';host.addEventListener('contextmenu',e=>e.preventDefault());host.addEventListener('pointerdown',down);host.addEventListener('pointermove',move);host.addEventListener('pointerup',up);host.addEventListener('pointercancel',up);host.addEventListener('wheel',wheel,{passive:false});window.addEventListener('resize',resize);animate();} function buildObjects(){objects=[];if(is('pcr')){textSprite('PCR · DNA amplification',0,3,0);for(let i=0;i<12;i++){let y=.55+i*.17;let a=sphere(-1.5,y,0,.09,0x2789bd,'DNA strand A'),b=sphere(1.5,y,0,.09,0xe18b48,'DNA strand B');let rung=mesh(new THREE.BoxGeometry(3,.035,.035),0x9aaeb4,0,y,0,{label:'DNA base-pair rung'});rung.rotation.z=.02;}cylinder(0,.6,-2,.55,.55,1.3,0x9fcbd7,'Reaction vessel');} else if(is('ouchterlony')){mesh(new THREE.BoxGeometry(6,.18,4),0xcce8e9,0,.2,0,{label:'Agar gel plate'});for(let [x,z,l,c] of [[0,0,'Antibody well',0xffffff],[-1.5,-.7,'Antigen A well',0x4d9bd2],[1.5,-.7,'Antigen B well',0x70b47b]]){cylinder(x,.48,z,.25,.25,.16,c,l);sphere(x,.58,z,.11,c,l);}textSprite('Diffusion gel',0,2,0);} else if(is('gram')){mesh(new THREE.BoxGeometry(4,.13,2.5),0x9fc8d0,0,.25,0,{label:'Glass microscope slide'});for(let i=0;i<16;i++){let x=-1.4+(i%4)*.9,z=-.8+Math.floor(i/4)*.55;sphere(x,.42,z,.14,i%2?0x8655a7:0x8d62b1,i%2?'Gram-positive cocci':'Bacterial cell');}cylinder(2,.8,0,.32,.32,.8,0x8bb4c1,'Stain dropper');} else if(is('disk diffusion')){cylinder(0,.28,0,2.1,2.1,.22,0xe7d39c,'Agar plate');for(let i=0;i<5;i++){let a=i*Math.PI*2/5;let x=Math.cos(a)*.9,z=Math.sin(a)*.9;sphere(x,.48,z,.14,0xe9ecee,'Antimicrobial disc');}textSprite('Inhibition zones',0,2.6,0);} else if(is('chicken')){sphere(0,1,0,1.7,0xf2e3bd,'Egg model');sphere(0,1,0,1.25,0xf5d99a,'Internal egg anatomy');sphere(0,1.1,.3,.45,0xf1c95e,'Embryo concept');textSprite('Conceptual anatomy model',0,3.2,0);} else if(is('elisa')){mesh(new THREE.BoxGeometry(4,.22,2.8),0xdce7e9,0,.3,0,{label:'ELISA microplate'});for(let r=0;r<2;r++)for(let c=0;c<4;c++){let x=-1.35+c*.9,z=-.45+r*.9;cylinder(x,.48,z,.29,.29,.12,0x9fc9d0,'Microplate well');cylinder(x,.56,z,.23,.23,.025,0x86b6c0,'Well contents');}textSprite('ELISA microplate',0,2,0);} else if(is('microscope')){mesh(new THREE.BoxGeometry(2.5,.25,1.7),0x879fa6,0,.25,0,{label:'Microscope base'});mesh(new THREE.BoxGeometry(.35,2,.35),0x839ca4,-.65,1.2,0,{label:'Microscope arm'});mesh(new THREE.BoxGeometry(1.3,.18,.5),0x91aab1,.1,2.15,0,{label:'Microscope head'});cylinder(.35,2.55,0,.22,.22,.65,0x526e78,'Eyepiece');cylinder(.2,1.75,0,.45,.45,.16,0x738f98,'Objective turret');mesh(new THREE.BoxGeometry(1.5,.12,1),0xb8d0d5,.5,.9,0,{label:'Microscope stage'});mesh(new THREE.BoxGeometry(.9,.06,.55),0x9ac9d3,.5,1.02,0,{label:'Prepared slide'});} else if(is('agar')){cylinder(0,.3,0,2.05,2.05,.2,0xf0dba5,'Teaching agar plate');mesh(new THREE.BoxGeometry(.22,.8,.22),0x9aaeb4,1.7,1,0,{label:'Conceptual transfer tool'});textSprite('Simulated distribution',0,2.5,0);} else if(is('biofilm')){mesh(new THREE.BoxGeometry(4,.2,2.6),0xd9e5e8,0,.25,0,{label:'Crystal Violet microplate'});for(let r=0;r<2;r++)for(let c=0;c<3;c++){let x=-1.25+c*1.25,z=-.55+r*1.1;cylinder(x,.43,z,.42,.42,.12,0x72509a,'Stained biofilm well');}textSprite('Biofilm · Crystal Violet',0,2,0);} else{for(let i=0;i<2;i++){let x=i?1:-1;cylinder(x,.85,0,.32,.22,1.5,0x9dcbd4,i?'Indicator red-cell system':'Test reaction');for(let k=0;k<5;k++)sphere(x-.18+(k%3)*.18,.45+Math.floor(k/3)*.12,.1,.075,0xb13d50,'Indicator red blood cell');}textSprite('Complement fixation model',0,2.8,0);} if(is('ouchterlony')){for(let i=0;i<3;i++){let line=mesh(new THREE.TorusGeometry(.42+i*.18,.035,8,48),0x6b58bd,0,.34,0,{label:'Precipitin line'});line.rotation.x=Math.PI/2;line.visible=false;}} if(is('disk diffusion')){for(let i=0;i<5;i++){let a=i*Math.PI*2/5;let zone=cylinder(Math.cos(a)*.9,.405,Math.sin(a)*.9,.36,.36,.018,0xffffff,'Inhibition zone');zone.material.transparent=true;zone.material.opacity=.62;zone.visible=false;}} if(is('agar')){for(let i=0;i<22;i++){let a=i*2.399,r=.35+(i%5)*.27;let colony=sphere(Math.cos(a)*r,.42,Math.sin(a)*r,.055+(i%3)*.018,0xd28a42,'Simulated colony');colony.visible=false;}} if(is('biofilm')){let roi=mesh(new THREE.BoxGeometry(1.05,.025,.72),0x24b6a5,0,-.0,0,{label:'ROI overlay',draggable:false});roi.position.set(0,.53,.0);roi.material.transparent=true;roi.material.opacity=.38;roi.visible=false;} if(is('cft')){for(let i=0;i<12;i++){let p=sphere(.95+(Math.random()-.5)*.8,.7+(Math.random()-.5)*.5,(Math.random()-.5)*.8,.035,0xe9a1a8,'Haemolysis particles');p.visible=false;}} } function resize(){let h=$('view');if(!renderer)return;camera.aspect=h.clientWidth/h.clientHeight;camera.updateProjectionMatrix();renderer.setSize(h.clientWidth,h.clientHeight)} function cameraUpdate(){let r=9/zoom;camera.position.set(r*Math.sin(rotY)*Math.cos(rotX),r*Math.sin(-rotX),r*Math.cos(rotY)*Math.cos(rotX));camera.lookAt(0,.7,0)} let pointerMode='';let dragObject=null;let dragPlane=new THREE.Plane(new THREE.Vector3(0,1,0),-.45);let dragOffset=new THREE.Vector3();let downX=0,downY=0,movedObject=false;let actionPerformed=false; function hitAt(e){const rect=renderer.domElement.getBoundingClientRect();mouse.x=((e.clientX-rect.left)/rect.width)*2-1;mouse.y=-((e.clientY-rect.top)/rect.height)*2+1;raycaster.setFromCamera(mouse,camera);return raycaster.intersectObjects(objects,true).filter(h=>h.object.userData.label);} function down(e){if(e.button!==undefined&&e.button!==0&&e.button!==2)return;e.preventDefault();downX=px=e.clientX;downY=py=e.clientY;movedObject=false;const hits=hitAt(e);if(hits.length&&hits[0].object.userData.draggable){pointerMode='object';dragObject=hits[0].object;selected=dragObject;const point=new THREE.Vector3();raycaster.ray.intersectPlane(dragPlane,point);dragOffset.copy(dragObject.position).sub(point);$('readout').textContent='Moving: '+selected.userData.label+'. Release to place it on the bench.';renderer.domElement.style.cursor='grabbing';}else{pointerMode='orbit';renderer.domElement.style.cursor='move';}renderer.domElement.setPointerCapture?.(e.pointerId);} function move(e){if(!pointerMode)return;const dx=e.clientX-px,dy=e.clientY-py;if(pointerMode==='orbit'){rotY+=dx*.008;rotX=Math.max(-1.25,Math.min(.2,rotX+dy*.006));cameraUpdate();}else if(pointerMode==='object'&&dragObject){hitAt(e);const point=new THREE.Vector3();if(raycaster.ray.intersectPlane(dragPlane,point)){dragObject.position.copy(point.add(dragOffset));dragObject.position.x=Math.max(-5.2,Math.min(5.2,dragObject.position.x));dragObject.position.z=Math.max(-3.2,Math.min(3.2,dragObject.position.z));movedObject=movedObject||Math.abs(e.clientX-downX)+Math.abs(e.clientY-downY)>4;}}px=e.clientX;py=e.clientY;} function up(e){if(!pointerMode)return;const wasObject=pointerMode==='object';pointerMode='';renderer.domElement.style.cursor='grab';if(wasObject&&dragObject){selected=dragObject;actionPerformed=true;const label=selected.userData.label;$('readout').textContent=(movedObject?'Placed ':'Selected ')+label+'. Practical action registered; advance when ready.';selected.material.emissive=new THREE.Color(0x5144cc);selected.material.emissiveIntensity=.24;setTimeout(()=>{if(selected?.material){selected.material.emissiveIntensity=0}},500);}dragObject=null;} function wheel(e){e.preventDefault();zoom=Math.max(.58,Math.min(2.0,zoom*(e.deltaY>0?.92:1.08)));cameraUpdate()} function stageEffect(){ let t=Math.max(0,step); objects.forEach(o=>{if(o.material&&o.userData.baseColor!==undefined){o.material.color.setHex(o.userData.baseColor);if(o.material.emissive)o.material.emissive.setHex(0x000000);o.material.emissiveIntensity=0;o.visible=true;}}); const by=(label)=>objects.filter(o=>o.userData.label===label); const color=(label,c)=>by(label).forEach(o=>o.material.color.setHex(c)); const show=(label,on)=>by(label).forEach(o=>o.visible=on); const scale=(label,v)=>by(label).forEach(o=>o.scale.setScalar(v)); if(is('pcr')){by('DNA strand A').forEach((o,i)=>o.position.x=-1.5-(t>=6?.45:0));by('DNA strand B').forEach((o,i)=>o.position.x=1.5+(t>=6?.45:0));color('DNA strand A',t>=6?0x26b7d5:0x2789bd);color('DNA strand B',t>=6?0xf29a43:0xe18b48);color('DNA base-pair rung',t>=6?0x55c58a:0x9aaeb4);} if(is('ouchterlony')){color('Agar gel plate',t>=6?0xbce6d7:0xcce8e9);by('Antibody well').forEach(o=>o.material.color.setHex(t>=3?0x8c65d6:0xffffff));by('Antigen A well').forEach(o=>o.material.color.setHex(t>=4?0x3e91dc:0x4d9bd2));by('Antigen B well').forEach(o=>o.material.color.setHex(t>=5?0x55b987:0x70b47b));show('Precipitin line',t>=7);} if(is('gram')){let cells=by('Bacterial cell').concat(by('Gram-positive cocci'));cells.forEach((o,i)=>o.material.color.setHex(t<1?0xb7a6c8:t<3?0x7045a8:t<4?(i%2?0x7045a8:0xe3a0b1):(i%2?0x7045a8:0xe58aa0)));color('Stain dropper',t===1?0x8152c8:0x8bb4c1);} if(is('disk diffusion')){color('Agar plate',t>=6?0xe9d7a4:0xe7d39c);by('Inhibition zone').forEach((o,i)=>{o.visible=t>=6;o.scale.setScalar(t>=6?(.72+(t-6)*.08):.01)});} if(is('chicken')){color('Egg model',t>=4?0xf5d69b:0xf2e3bd);color('Internal egg anatomy',t>=4?0xf0c76e:0xf5d99a);color('Embryo concept',t>=6?0xe58c72:0xf1c95e);} if(is('elisa')){by('Well contents').forEach((o,i)=>{o.material.color.setHex(t<4?0x86b6c0:t<7?0x6b9dd5:(i<4?0xf0b43e:0xd66c69));o.scale.y=t>=7?1.25:1;});} if(is('microscope')){color('Prepared slide',t>=2?0x73c5e8:0x9ac9d3);color('Objective turret',t>=4?0x5c70d6:0x738f98);color('Eyepiece',t>=6?0x37b8a5:0x526e78);} if(is('agar')){color('Teaching agar plate',t>=5?0xe6d28f:0xf0dba5);by('Simulated colony').forEach(o=>o.visible=t>=6);color('Conceptual transfer tool',t>=5?0x31a8a0:0x9aaeb4);} if(is('biofilm')){by('Stained biofilm well').forEach((o,i)=>o.material.color.setHex(t<6?0xa99bc4:(i===0?0x402060:(i%2?0x6b4b9d:0x8968a8))));show('ROI overlay',t>=5);} if(is('cft')){by('Indicator red blood cell').forEach((o,i)=>o.material.color.setHex(t>=6?(t>=8?0xd75c69:0xb13d50):0xe87983));show('Haemolysis particles',t>=6&&t<8);} } function renderUI(){let n=data.length,shown=Math.max(0,Math.min(step+1,n));$('stepName').textContent=step<0?'Ready to begin':step>=n?'Simulation complete':data[step][2];$('counter').textContent=`Step ${shown} / ${n}`;$('bar').style.width=(100*shown/n)+'%';$('explain').textContent=step<0?'Explore the 3D scene, then start the practical.':step>=n?'You completed this simulation. Continue to the existing knowledge assessment below.':(desc[step]||data[step][2]);$('stages').innerHTML=data.map((d,k)=>`<div class="stage ${k===step?'active':''} ${k<step?'done':''}"><span class="num">${k<step?'✓':k+1}</span><span>${d[2]}</span></div>`).join('');$('prev').disabled=step<=0;$('next').disabled=step>=n;$('next').textContent=step<0?'Start practical →':step===n-1?'Complete simulation ✓':'Perform next stage →';$('sceneLabel').textContent=step<0?'3D scene · drag to orbit · select objects':`Stage ${shown} · ${step>=0&&step<n?data[step][2]: 'Ready'}`;stageEffect()} $('next').addEventListener('click',()=>{if(step>=0&&step<data.length&&!actionPerformed){$('readout').textContent='First select or move a relevant 3D object to perform this stage.';return;}if(step<data.length-1){step++;actionPerformed=false;renderUI();$('readout').textContent='New stage loaded. Select or move the relevant object to perform the action.';}else{step++;actionPerformed=false;renderUI();$('readout').textContent='Simulation complete. Continue to the knowledge assessment below.';}});$('prev').addEventListener('click',()=>{if(step>0){step--;actionPerformed=false;renderUI();}});$('reset').addEventListener('click',()=>{step=-1;actionPerformed=false;renderUI();$('readout').textContent='Practical reset. Select Start practical to begin.';});$('home').addEventListener('click',()=>{rotX=-.45;rotY=.45;zoom=1;cameraUpdate()}); function animate(){requestAnimationFrame(animate);anim+=.01;if(root){renderer.render(scene,camera)}} if(window.THREE){buildScene();cameraUpdate();renderUI();}else{$('sceneLabel').textContent='3D library could not load. Check network access to the Three.js CDN.';$('explain').textContent='The 3D renderer needs the Three.js library to load in this browser.';} })(); </script></body></html>'''.replace("__ITEMS__", payload).replace("__LAB__", lab_json)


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
    cfg = st.secrets["hf_s3"]
    return boto3.client(
        "s3", endpoint_url=cfg["endpoint_url"],
        aws_access_key_id=cfg["aws_access_key_id"],
        aws_secret_access_key=cfg["aws_secret_access_key"],
        config=Config(region_name=cfg.get("region_name", "us-east-1"),
                      s3={"addressing_style": "path"},
                      request_checksum_calculation="when_required",
                      response_checksum_validation="when_required"),
    )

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
page = st.sidebar.radio("Navigate", [
    "Home", "Research Sample Identification", "Image Upload", "Image Library",
    "Crystal Violet Analysis", "Microscopy & Morphology",
    "Organism Database", "Treatment Database", "Research Results",
    "AI Laboratory", "Data Management",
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
    st.caption("All six capabilities are grouped here to keep the main navigation simple. Treatment Database and treatment-related research records remain separate and unchanged.")
    tabs=st.tabs(["Dataset & Model Training", "Biofilm Segmentation", "Microbial Identification", "AI Predictions", "Transport Simulation", "Model Management"])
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
        st.title("Biofilm Transport Simulation")
        st.write("Explore a simplified two-dimensional model of how a dissolved substance moves through a biofilm-like porous region. All physical input quantities use SI units or SI-derived units.")
        st.warning("This is an educational advection–diffusion model, not a validated CFD solver or a prediction of clinical treatment response. The concentration field is relative (dimensionless), and the geometry is an idealized 2D region.")
        p1,p2,p3=st.columns(3)
        with p1: domain_mm=st.number_input("Model field width and height (mm)",min_value=0.2,max_value=20.0,value=2.0,step=0.2,format="%.2f")
        with p2: velocity_mm_s=st.number_input("Flow velocity (mm/s)",min_value=0.0,max_value=10.0,value=0.001,step=0.001,format="%.4f")
        with p3: diffusivity_um2_s=st.number_input("Diffusion coefficient (µm²/s)",min_value=1.0,max_value=100000.0,value=1000.0,step=100.0,format="%.1f")
        q1,q2=st.columns(2)
        with q1: permeability=st.slider("Relative biofilm permeability (dimensionless)",0.02,1.0,0.18,0.02)
        with q2: duration_s=st.number_input("Simulated duration (s)",min_value=1.0,max_value=300.0,value=30.0,step=1.0)
        st.caption("Meaning: flow velocity describes bulk fluid movement; diffusion coefficient describes molecular spreading; permeability is a unitless factor that reduces diffusion inside the model biofilm; simulated duration is the physical time represented.")
        sim_name=st.text_input("Simulation label", "Exploratory run")
        if st.button("Run transport simulation",type="primary"):
            n=50
            length_m=float(domain_mm)*1e-3
            dx=length_m/(n-1)
            velocity_m_s=float(velocity_mm_s)*1e-3
            diffusivity_m2_s=float(diffusivity_um2_s)*1e-12
            # Conservative explicit time step for 2D diffusion plus upwind advection.
            stable_dt=0.20/(4.0*diffusivity_m2_s/(dx*dx)+velocity_m_s/dx+1e-30)
            steps=int(np.ceil(float(duration_s)/stable_dt))
            if steps>5000:
                st.error(f"This combination requires approximately {steps:,} calculation steps, which is above the safe interactive limit. Increase the model field size, reduce the simulated duration, or choose a smaller flow/diffusion value.")
            else:
                dt=float(duration_s)/max(steps,1)
                yy,xx=np.mgrid[0:n,0:n]
                barrier=(xx>17)&(xx<34)&(yy>11)&(yy<39)
                local_D=np.where(barrier,diffusivity_m2_s*float(permeability),diffusivity_m2_s)
                conc=np.zeros((n,n),dtype=np.float64)
                for _ in range(steps):
                    left=np.roll(conc,1,axis=1); right=np.roll(conc,-1,axis=1)
                    up=np.roll(conc,1,axis=0); down=np.roll(conc,-1,axis=0)
                    lap=(left+right+up+down-4*conc)/(dx*dx)
                    grad_x=(conc-np.roll(conc,1,axis=1))/dx
                    conc=conc+dt*(local_D*lap-velocity_m_s*grad_x)
                    conc[:,0]=1.0; conc[:,-1]=conc[:,-2]; conc[0,:]=conc[1,:]; conc[-1,:]=conc[-2,:]
                    conc=np.clip(conc,0,1)
                st.session_state["biofilm_sim_result"]={"concentration":conc,"barrier":barrier,"domain_mm":float(domain_mm),"duration_s":float(duration_s),"steps":steps,"dt":dt,"velocity_mm_s":float(velocity_mm_s),"diffusivity_um2_s":float(diffusivity_um2_s),"permeability":float(permeability)}
                execute("INSERT INTO simulation_runs(name,velocity,diffusivity,permeability,steps,notes) VALUES(?,?,?,?,?,?)",
                        (sim_name,velocity_m_s,diffusivity_m2_s,permeability,int(steps),f"SI advection-diffusion model; duration={duration_s} s; domain={domain_mm} mm; time_step={dt:.6g} s"))
                st.success("Simulation completed.")
        if "biofilm_sim_result" in st.session_state:
            result=st.session_state["biofilm_sim_result"]
            conc=result["concentration"]; barrier=result["barrier"]
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(9,4.8))
            extent=[0,result["domain_mm"],0,result["domain_mm"]]
            plot=ax.imshow(conc,origin="lower",cmap="viridis",vmin=0,vmax=1,extent=extent,aspect="equal")
            bx=np.linspace(0,result["domain_mm"],barrier.shape[1]); by=np.linspace(0,result["domain_mm"],barrier.shape[0])
            ax.contour(bx,by,barrier.astype(float),levels=[0.5],colors="white",linewidths=1.2)
            ax.set_title("Simulated relative concentration field")
            ax.set_xlabel("Distance (mm)"); ax.set_ylabel("Distance (mm)")
            fig.colorbar(plot,ax=ax,label="Relative concentration (C/C₀; dimensionless)")
            st.pyplot(fig); plt.close(fig)
            biofilm_mean=float(conc[barrier].mean())
            outside_mean=float(conc[~barrier].mean())
            r1,r2,r3=st.columns(3)
            r1.metric("Mean relative concentration in biofilm region",f"{biofilm_mean:.3f}")
            r2.metric("Mean relative concentration outside biofilm",f"{outside_mean:.3f}")
            r3.metric("Simulated time",f"{result['duration_s']:.1f} s")
            st.caption("Meaning: relative concentration is local concentration divided by the inlet reference concentration C₀, so it has no physical unit. Purpose: compare spatial access and transport patterns within this idealized model, not the actual drug concentration in a patient or culture.")
            st.write(f"**Model conditions:** flow velocity {result['velocity_mm_s']:.4g} mm/s; diffusion coefficient {result['diffusivity_um2_s']:.4g} µm²/s; relative permeability {result['permeability']:.2f}; {result['steps']:,} numerical steps.")
            export=pd.DataFrame(conc)
            st.download_button("Download relative concentration field (CSV)",export.to_csv(index=False).encode("utf-8-sig"),"MICROSCOPE360_transport_relative_concentration.csv","text/csv")
        simhist=df_query("SELECT id AS ID,name AS Name,CASE WHEN notes LIKE '%Dimensionless%' THEN printf('%.4g (legacy relative units)',velocity) ELSE printf('%.4g m/s',velocity) END AS 'Flow velocity',CASE WHEN notes LIKE '%Dimensionless%' THEN printf('%.4g (legacy relative units)',diffusivity) ELSE printf('%.4g m²/s',diffusivity) END AS 'Diffusion coefficient',permeability AS 'Relative permeability (dimensionless)',steps AS 'Calculation steps (count)',notes AS 'Model notes',created_at AS 'Created at' FROM simulation_runs ORDER BY id DESC")
        if not simhist.empty:
            st.subheader("Saved simulation runs")
            st.dataframe(simhist,use_container_width=True,hide_index=True)


    with tabs[5]:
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

    st.markdown("### Interactive animated practical")
    st.caption("Complete the visual simulation at your own pace. Your progress is retained when you submit the knowledge questions below.")
    bench_html = _interactive_bench_html(lab_name)
    components.html(bench_html, height=620, scrolling=True)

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
    st.markdown(""" - Crystal Violet stained-area percentage is an image-derived metric and does not distinguish viable from non-viable cells. - Pixel counts can be converted to physical dimensions only when a valid image calibration is supplied. - Morphology and staining observations alone do not establish species identity. - Treatment-group graphs are descriptive and require biological replication and appropriate statistical analysis. - Cloud reference comparison is a visual similarity aid, not a trained AI model or diagnostic classifier. """)
    st.subheader("AI module and limitations")
    st.markdown(""" - AI Laboratory groups dataset training, image predictions, biofilm segmentation, microbial morphology, transport simulation and model management in one workspace. - Baseline image classifiers and segmentation models are research prototypes, not validated diagnostic systems. Species predictions require independent reference confirmation. - Biofilm Transport Simulation provides a simplified 2D advection–diffusion exploration, not a validated CFD or pharmacokinetic model. - Avoid mixing images from the same biological replicate across training and test sets. Use independent experiments for final validation. """)
    st.caption("MICRO-SCOPE360 · Integrated microbiology, research, AI and learning platform")
