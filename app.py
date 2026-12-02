import streamlit as st
import sqlite3
import json
import csv
import hashlib
from io import BytesIO, StringIO
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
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
# BIOFILM360 | Integrated research and AI prototype
# ============================================================
st.set_page_config(
    page_title="BIOFILM360",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "biofilm360_data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "biofilm360.sqlite3"

st.markdown("""
<style>
.stApp {
    background: #f7faf9;
    overflow-x: hidden;
}

h1, h2, h3 {
    color: #17333A;
}

.block-container {
    width: 100%;
    max-width: 100%;
    padding: 1rem 1rem 3rem 1rem;
}

.stHorizontalBlock {
    flex-wrap: wrap !important;
}

.stColumn {
    min-width: 0 !important;
}

img, canvas {
    max-width: 100% !important;
}

div[data-testid="stDataFrame"] {
    max-width: 100%;
    overflow-x: auto;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #dce7e5;
    padding: 12px;
    border-radius: 12px;
}

.small-note {
    color: #52666a;
    font-size: 0.9rem;
}

@media (max-width: 900px) {
    .stHorizontalBlock > div {
        flex: 1 1 100% !important;
        width: 100% !important;
    }

    .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }
}
</style>
""", unsafe_allow_html=True)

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


# -------------------- NAVIGATION --------------------
st.sidebar.title("🔬 BIOFILM360")
st.sidebar.caption("Integrated Biofilm Research Platform · Full platform build")
page = st.sidebar.radio("Navigate", [
    "Home", "Research Sample Identification", "Image Upload", "Image Library",
    "Crystal Violet Analysis", "Microscopy & Morphology",
    "Organism Database", "Treatment Database", "Research Results",
    "AI Laboratory", "AI Predictions", "AI Segmentation",
    "Biofilm Transport Simulation", "AI Model Management",
    "Data Management", "About the Project"
])
st.sidebar.divider()
st.sidebar.caption("AI predictions are experimental and depend on labelled training images.")

# -------------------- HOME --------------------
if page == "Home":
    st.title("🔬 BIOFILM360")
    st.subheader("Optical Biofilm Assessment · Microbial Morphology · Research Data")
    st.write("A connected workspace for registering research samples, analysing Crystal Violet images, documenting microscopy observations and comparing experimental groups.")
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
    st.write("HSV threshold segmentation with a black-stain / white-background mask, optional polygon ROI, scale calibration and detailed image measurements.")
    st.warning("Crystal Violet estimates attached biomass-associated material, including cells and extracellular matrix. It does not distinguish living from dead cells and does not directly measure viable count or absolute biofilm mass.")
    f = st.file_uploader("Upload Crystal Violet image",type=["jpg","jpeg","png","tif","tiff"],key="cv_file")
    if f:
        try:
            original = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        except Exception:
            st.error("This image could not be opened.")
            st.stop()
        W,H = original.size
        rgb = np.asarray(original)
        st.subheader("1 · Original image and metadata")
        c1,c2 = st.columns([2,1])
        c1.image(original,use_container_width=True)
        c2.write({"File":f.name,"Width":f"{W:,} px","Height":f"{H:,} px","Pixels":f"{W*H:,}","Size":f"{len(f.getvalue()):,} bytes","Colour mode":"RGB"})
        st.subheader("2 · Region of interest")

        mode = st.radio(
    "Choose analysis area",
    [
        "Whole image",
        "Rectangular ROI using sliders",
        "Multi-well analysis (3 × 4)",
        "Draw polygon ROI using Apple Pencil / touch"
    ],
    key="cv_roi_mode"
)
        roi = np.ones((H, W), dtype=bool)
        roi_label = "Whole image"

        if mode == "Rectangular ROI using sliders":
            st.write("Adjust the horizontal and vertical boundaries.")

            x_range = st.slider(
                "Horizontal ROI — Left to Right (%)",
                min_value=0,
                max_value=100,
                value=(10, 90),
                key="cv_roi_x"
            )

            y_range = st.slider(
                "Vertical ROI — Top to Bottom (%)",
                min_value=0,
                max_value=100,
                value=(10, 90),
                key="cv_roi_y"
            )

            x0 = int(W * x_range[0] / 100)
            x1 = int(W * x_range[1] / 100)
            y0 = int(H * y_range[0] / 100)
            y1 = int(H * y_range[1] / 100)

            roi = np.zeros((H, W), dtype=bool)
            roi[y0:y1, x0:x1] = True

            roi_label = (
                f"Rectangular ROI: X {x_range[0]}–{x_range[1]}%, "
                f"Y {y_range[0]}–{y_range[1]}%"
            )

            # Show the selected ROI on the original image
            preview = np.asarray(
                original.convert("RGB")
            ).copy()

            # Add a translucent magenta tint inside the selected region
            tint = np.array([255, 0, 180], dtype=np.float32)

            preview[roi] = (
                preview[roi].astype(np.float32) * 0.65
                + tint * 0.35
            ).astype(np.uint8)

            # Draw a clear magenta border around the ROI
            border = np.array([255, 0, 180], dtype=np.uint8)
            thickness = 3

            preview[y0:min(y0+thickness, H), x0:x1] = border
            preview[max(y1-thickness, 0):y1, x0:x1] = border
            preview[y0:y1, x0:min(x0+thickness, W)] = border
            preview[y0:y1, max(x1-thickness, 0):x1] = border

            st.image(
                preview,
                caption="Selected ROI: magenta shading and border",
                use_container_width=True
            )

            st.caption(
                f"Selected region: {x1-x0} × {y1-y0} pixels"
            )

        elif mode == "Multi-well analysis (3 × 4)":
            
                        st.write("Configure the 12-well grid.")
                
                            st.caption(
                                "Adjust the grid boundaries and well size "
                                "to fit the circular wells in your image."
                            )
                
                            c1, c2 = st.columns(2)
                
                            with c1:
                                x_start = st.slider(
                                    "First well centre — horizontal (%)",
                                    0, 40, 12, key="mw_x_start"
                                )
                                x_end = st.slider(
                                    "Last well centre — horizontal (%)",
                                    60, 100, 88, key="mw_x_end"
                                )
                
                            with c2:
                                y_start = st.slider(
                                    "First well centre — vertical (%)",
                                    0, 40, 16, key="mw_y_start"
                                )
                                y_end = st.slider(
                                    "Last well centre — vertical (%)",
                                    60, 100, 84, key="mw_y_end"
                                )
                
                            radius_percent = st.slider(
                                "Well radius (% of grid spacing)",
                                25, 49, 42, key="mw_radius"
                            )
                
                            if x_start >= x_end or y_start >= y_end:
                                st.error("Adjust the grid boundaries.")
                                st.stop()
                
                            x_centres = np.linspace(
                                W * x_start / 100,
                                W * x_end / 100,
                                4
                            )
                
                            y_centres = np.linspace(
                                H * y_start / 100,
                                H * y_end / 100,
                                3
                            )
                
                            spacing_x = x_centres[1] - x_centres[0]
                            spacing_y = y_centres[1] - y_centres[0]
                
                            radius = int(
                                min(spacing_x, spacing_y)
                                * radius_percent / 100
                            )
                
                            yy, xx = np.ogrid[:H, :W]
                
                            roi = np.zeros((H, W), dtype=bool)
                            well_masks = []
                            preview = np.asarray(
                                original.convert("RGB")
                            ).copy()
                
                            well_names = [
                                "A1", "A2", "A3", "A4",
                                "B1", "B2", "B3", "B4",
                                "C1", "C2", "C3", "C4"
                            ]
                
                            index = 0
                
                            for cy in y_centres:
                                for cx in x_centres:
                
                                    circle = (
                                        (xx - cx) ** 2
                                        + (yy - cy) ** 2
                                    ) <= radius ** 2
                
                                    well_masks.append(
                                        (well_names[index], circle)
                                    )
                
                                    roi |= circle
                
                                    ring = (
                                        (xx - cx) ** 2
                                        + (yy - cy) ** 2
                                    )
                
                                    border = (
                                        (ring >= (radius - 2) ** 2)
                                        & (ring <= (radius + 2) ** 2)
                                    )
                
                                    preview[border] = [255, 0, 180]
                                    index += 1
                
                            roi_label = "12-well circular grid"
                
                            st.image(
                                preview,
                                caption="Detected well positions — magenta circles",
                                use_container_width=True
                            )
                
                            st.success(
                                "12 circular analysis regions generated."
                            )

        elif mode == "Draw polygon ROI using Apple Pencil / touch":
            if not CANVAS_AVAILABLE:
                st.error(
                    "ROI drawing is unavailable. Check the canvas installation."
                )
            else:
                factor = min(900/W, 650/H, 1.0)
                cw = max(1, int(W * factor))
                ch = max(1, int(H * factor))
                bg = original.resize((cw, ch), Image.Resampling.LANCZOS)

                st.caption(
                    "Draw a closed polygon around the area to analyse."
                )

                cr = st_canvas(
                    fill_color="rgba(255,0,180,0.30)",
                    stroke_width=2,
                    stroke_color="#ff00b4",
                    background_image=bg,
                    update_streamlit=True,
                    height=ch,
                    width=cw,
                    drawing_mode="polygon",
                    return_image_data=True,
                    key="biofilm_roi_canvas"
                )

                if cr.image_data is not None:
                    drawn = cr.image_data[:, :, :3].astype(np.int16)
                    base = np.asarray(bg).astype(np.int16)
                    changed = np.max(np.abs(drawn-base), axis=2) > 16

                    if int(changed.sum()) > 20:
                        small = Image.fromarray(
                            (changed*255).astype(np.uint8)
                        ).resize(
                            (W, H), Image.Resampling.NEAREST
                        )
                        roi = np.asarray(small) > 0
                        roi_label = "Polygon ROI"

                        st.image(
                            np.where(roi, 255, 0).astype(np.uint8),
                            caption="ROI preview: white = selected pixels",
                            use_container_width=True
                        )
        st.subheader("3 · HSV threshold settings")
        st.caption("This is the restored threshold-based method. Tune the thresholds for each imaging setup and keep settings consistent within an experiment.")
        q1,q2,q3 = st.columns(3)
        with q1:
            hue_range = st.slider("Hue range (Pillow HSV 0–255)",0,255,(175,235),key="cv_hue")
        with q2:
            min_sat = st.slider("Minimum saturation",0,255,35,key="cv_sat")
        with q3:
            max_bright = st.slider("Maximum brightness",0,255,255,key="cv_bright")
        hsv = np.asarray(original.convert("HSV"))
        h,s,v = hsv[:,:,0],hsv[:,:,1],hsv[:,:,2]
        colour = (h>=hue_range[0]) & (h<=hue_range[1]) & (s>=min_sat) & (v<=max_bright)
        if mode == "Multi-well analysis (3 × 4)":

            well_results = []

            for well_name, well_roi in well_masks:

                well_detected = colour & well_roi

                total_pixels = int(well_roi.sum())
                stained_pixels = int(well_detected.sum())

                well_coverage = (
                    100 * stained_pixels / total_pixels
                    if total_pixels > 0 else 0
                )

                well_results.append({
                    "Well": well_name,
                    "ROI pixels": total_pixels,
                    "Stained pixels": stained_pixels,
                    "Coverage (%)": round(well_coverage, 2)
                })

            well_df = pd.DataFrame(well_results)

            st.subheader("Individual well results")

            st.dataframe(
                well_df,
                use_container_width=True,
                hide_index=True
            )

            csv_data = well_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download 12-well results CSV",
                data=csv_data,
                file_name="BIOFILM360_multiwell_results.csv",
                mime="text/csv"
            )
        detected = colour & roi
        mask = Image.fromarray(
    np.where(detected, 255, 0).astype(np.uint8),
    mode="L"
)
        overlay = rgb.copy()
        overlay[detected] = (255,30,180)
        st.subheader("4 · Image, mask and overlay")
        p1,p2,p3 = st.columns(3)
        p1.image(original,caption="Original",use_container_width=True)
        p2.image(
    mask,
    caption="Mask: white = detected stained area",
    use_container_width=True
)
        p3.image(overlay,caption="Overlay: pink = detected stained area",use_container_width=True)
        roi_px = int(roi.sum())
        stain_px = int(detected.sum())
        bg_px = roi_px-stain_px
        coverage = 100*stain_px/roi_px if roi_px else 0.0
        stained_rgb = rgb[detected]
        stained_hsv = hsv[detected]
        gray = np.asarray(original.convert("L"))[detected]
        mrgb = stained_rgb.mean(axis=0) if stain_px else np.zeros(3)
        mhsv = stained_hsv.mean(axis=0) if stain_px else np.zeros(3)
        mgray = float(gray.mean()) if stain_px else 0.0
        details = [
            ("Image width",W,"px"),("Image height",H,"px"),("Total image pixels",W*H,"pixels"),
            ("ROI pixels",roi_px,"pixels"),("Detected stained pixels",stain_px,"pixels"),
            ("Background pixels inside ROI",bg_px,"pixels"),("Stained area coverage",coverage,"%"),
            ("Mean stained red channel",float(mrgb[0]),"0–255"),("Mean stained green channel",float(mrgb[1]),"0–255"),
            ("Mean stained blue channel",float(mrgb[2]),"0–255"),("Mean stained hue",float(mhsv[0]),"Pillow HSV 0–255"),
            ("Mean stained saturation",float(mhsv[1]),"0–255"),("Mean stained brightness",float(mhsv[2]),"0–255"),
            ("Mean stained grayscale intensity",mgray,"0–255"),("Hue lower threshold",hue_range[0],"0–255"),
            ("Hue upper threshold",hue_range[1],"0–255"),("Minimum saturation threshold",min_sat,"0–255"),
            ("Maximum brightness threshold",max_bright,"0–255"),("ROI selection",roi_label,"")
        ]
        st.subheader("5 · Detailed results")
        a,b,c,d = st.columns(4)
        a.metric("Stained coverage",f"{coverage:.2f}%")
        b.metric("Stained pixels",f"{stain_px:,}")
        c.metric("ROI pixels",f"{roi_px:,}")
        d.metric("Mean stained intensity",f"{mgray:.1f}/255")
        ddf = pd.DataFrame(details,columns=["Measurement","Value","Unit"])
        st.dataframe(ddf,use_container_width=True,hide_index=True)
        st.subheader("6 · Physical scale calibration")
        st.write("Enter a known distance visible in the image, such as a scale bar or stage micrometer. Pixel dimensions cannot be converted to physical units without calibration.")
        k1,k2 = st.columns(2)
        with k1:
            known_um = st.number_input("Known distance (µm)",min_value=0.0,value=0.0,step=0.5,format="%.5f",key="known_um")
        with k2:
            known_px = st.number_input("Pixels spanning that distance",min_value=0.0,value=0.0,step=1.0,format="%.2f",key="known_px")
        um_px = None
        roi_area = None
        stain_area = None
        if known_um>0 and known_px>0:
            um_px = known_um/known_px
            roi_area = roi_px*um_px**2
            stain_area = stain_px*um_px**2
            st.success(f"Calibration: {um_px:.7g} µm/px = {um_px*1e-6:.7g} m/px")
            st.write({"ROI area":f"{roi_area:.6g} µm² ({roi_area*1e-12:.6g} m²)",
                      "Detected stained area":f"{stain_area:.6g} µm² ({stain_area*1e-12:.6g} m²)"})
        else:
            st.info("No scale calibration supplied. Physical dimensions will remain unavailable; pixel counts and percentage are still reported.")
        st.subheader("7 · Link to sample and save")
        sid = st.selectbox("Sample ID",sample_options(),key="cv_sample_link")
        analysis_note = st.text_input("Analysis notes (optional)")
        if st.button("Save analysis to Research Results",type="primary"):
            sample = rows("SELECT organism,treatment_group FROM samples WHERE sample_id=?",(sid,))[0] if sid!="Not linked" else {}
            digest = hashlib.sha256(f.getvalue()).hexdigest()
            execute("""INSERT INTO analyses (sample_id,filename,image_hash,analysis_date,organism,treatment_group,roi_label,image_width,image_height,roi_pixels,stained_pixels,background_pixels,coverage,hue_low,hue_high,min_saturation,max_value,mean_r,mean_g,mean_b,mean_hue,mean_saturation,mean_value,mean_gray,um_per_pixel,roi_area_um2,stained_area_um2,notes,original_blob,mask_blob,overlay_blob) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (None if sid=="Not linked" else sid,f.name,digest,str(date.today()),sample.get("organism","Not specified"),sample.get("treatment_group","Unassigned"),roi_label,W,H,roi_px,stain_px,bg_px,coverage,hue_range[0],hue_range[1],min_sat,max_bright,
             float(mrgb[0]),float(mrgb[1]),float(mrgb[2]),float(mhsv[0]),float(mhsv[1]),float(mhsv[2]),mgray,um_px,roi_area,stain_area,analysis_note,
             f.getvalue(),image_bytes(mask),image_bytes(Image.fromarray(overlay))))
            st.success("Analysis saved to the local research database.")
        st.download_button("Download detailed measurements CSV",csv_download(ddf),"BIOFILM360PZ_CV_measurements.csv","text/csv")
        st.download_button("Download black-stain / white-background mask",image_bytes(mask),"BIOFILM360PZ_CV_mask.png","image/png")
        st.download_button("Download detection overlay",image_bytes(Image.fromarray(overlay)),"BIOFILM360PZ_CV_overlay.png","image/png")

# -------------------- MICROSCOPY --------------------
elif page == "Microscopy & Morphology":
    st.title("Microscopy & Morphology")
    st.write("Upload a microscopy image and save a structured observation. Morphology is descriptive and cannot independently confirm species.")
    f = st.file_uploader("Upload microscopy image",type=["jpg","jpeg","png","tif","tiff"],key="micro_image")
    if f:
        im = ImageOps.exif_transpose(Image.open(f))
        st.image(im,caption=f.name,use_container_width=True)
        st.write({"Width":f"{im.width} px","Height":f"{im.height} px","Total pixels":f"{im.width*im.height:,}"})
    with st.form("micro_form",clear_on_submit=True):
        sid = st.selectbox("Link to sample",sample_options(),key="micro_sid")
        org = st.selectbox("Organism",ORGANISMS,key="micro_org")
        stain = st.selectbox("Staining method",["Gram stain","Other stain","Unstained / phase contrast","Unknown"])
        morph = st.selectbox("Observed morphology",["Cocci","Bacilli","Coccobacilli","Yeast cells","Budding yeast","Pseudohyphae","Hyphae","Mixed / unclear"])
        arr = st.selectbox("Arrangement",["Single","Diplococci / pairs","Chains","Clusters","Tetrads","Palisades","Not applicable / unclear"])
        gram = st.selectbox("Staining appearance",["Gram-positive","Gram-negative","Variable / mixed","Not assessed / not applicable"])
        note = st.text_area("Observation notes")
        save = st.form_submit_button("Save microscopy record",type="primary")
    if save:
        execute("INSERT INTO microscopy(sample_id,filename,organism,stain,morphology,arrangement,gram_result,notes,image_blob) VALUES (?,?,?,?,?,?,?,?,?)",
                (None if sid=="Not linked" else sid,f.name if f else "",org,stain,morph,arr,gram,note,f.getvalue() if f else None))
        st.success("Microscopy observation saved.")
    mdf = df_query("SELECT id AS ID,sample_id AS 'Sample ID',filename AS Image,organism AS Organism,stain AS Stain,morphology AS Morphology,arrangement AS Arrangement,gram_result AS 'Staining appearance',notes AS Notes,created_at AS 'Created at' FROM microscopy ORDER BY id DESC")
    st.subheader("Saved microscopy observations")
    if not mdf.empty:
        st.dataframe(mdf,use_container_width=True,hide_index=True)
        st.download_button("Download microscopy records CSV",csv_download(mdf),"BIOFILM360PZ_microscopy.csv","text/csv")
    else:
        st.info("No microscopy records saved yet.")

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

# -------------------- ABOUT --------------------
elif page == "About the Project":
    st.title("About BIOFILM360")
    st.write("BIOFILM360 is a research platform for structured sample registration, Crystal Violet image segmentation, microscopy observations, organism and treatment reference records, and comparison of experimental groups.")
    st.subheader("Measurement interpretation")
    st.markdown(""" - Crystal Violet stained-area percentage is a threshold-based image metric. - Crystal Violet staining does not distinguish viable from non-viable cells. - Pixel counts can be converted to physical dimensions only when a known scale is supplied. - Area conversion assumes square pixels and a valid image calibration. - Morphology and staining observations alone do not establish species identity. - Treatment-group graphs are descriptive and require biological replication and appropriate statistical analysis. """)
    st.subheader("AI module and limitations")
    st.markdown(""" - AI Laboratory supports labelled image storage, baseline Random Forest training, hold-out evaluation and model saving for morphology, maturity and organism-image classification. - AI Predictions applies a saved model to a new image and displays class scores. - These baseline features are not a validated deep-learning diagnostic system. Species predictions require independent reference confirmation. - AI Segmentation provides a pixel-level Random Forest baseline trained from paired images and human-annotated binary masks. It requires representative annotations and independent validation. - Biofilm Transport Simulation provides a simplified 2D advection–diffusion exploration, not a validated CFD or pharmacokinetic model. - Avoid mixing images from the same biological replicate across training and test sets. Use independent experiments for final validation. """)
    st.caption("BIOFILM360 · Integrated research, AI training, segmentation and exploratory transport platform")
