import streamlit as st
import numpy as np
from PIL import Image
from io import BytesIO, StringIO
import csv
from datetime import date

try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_AVAILABLE = True
except ImportError:
    CANVAS_AVAILABLE = False


# ---------------------------------
# BIOFILM360PZ - Main Website
# ---------------------------------

st.set_page_config(
    page_title="BIOFILM360PZ",
    page_icon="🔬",
    layout="wide"
)

# Website styling
st.markdown(""" <style> .main { background-color: #f7faf9; } h1 { color: #17333A; } h2, h3 { color: #24545A; } .block-container { padding-top: 2rem; } </style> """, unsafe_allow_html=True)


def records_to_csv(records):
    """Convert a list of dictionaries into downloadable CSV text."""
    if not records:
        return ""
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


# Sidebar navigation
st.sidebar.title("🔬 BIOFILM 360")
st.sidebar.caption("Integrated Biofilm Research Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Research Sample Identification",
        "Image Upload",
        "Crystal Violet Analysis",
        "Microscopy & Morphology",
        "AI Laboratory",
        "Organism Database",
        "Treatment Database",
        "Research Results",
        "About the Project"
    ]
)


# ---------------------------------
# HOME PAGE
# ---------------------------------
if page == "Home":
    st.title("🔬 BIOFILM360PZ")
    st.subheader(
        "Optical Biofilm Assessment | Microbial Morphology | AI"
    )

    st.markdown(""" Welcome to BIOFILM360PZ. An integrated research platform designed to study microbial biofilms using image analysis, microscopy, experimental data and artificial intelligence. """)

    st.divider()
    st.header("Research Modules")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🧫 Crystal Violet Analysis")
        st.write("Measure image-based stained-area coverage.")
        st.info("🔬 Microscopy & Morphology")
        st.write("Explore bacterial and fungal forms.")

    with col2:
        st.info("🧪 Research Sample Identification")
        st.write("Register samples and experimental conditions.")
        st.info("📊 Research Results")
        st.write("Organise measurements and compare experimental groups.")

    st.divider()
    st.subheader("Project Organisms")
    st.write(
        "Staphylococcus aureus | Escherichia coli | Candida albicans"
    )
    st.caption("BIOFILM 360 — Research prototype")


# ---------------------------------
# RESEARCH SAMPLE IDENTIFICATION
# ---------------------------------
elif page == "Research Sample Identification":
    st.title("Research Sample Identification")
    st.write(
        "Register each research sample before image analysis. "
        "Use one unique Sample ID for every independent sample or replicate."
    )

    if "research_samples" not in st.session_state:
        st.session_state.research_samples = []

    with st.form("sample_identification_form", clear_on_submit=True):
        st.subheader("1. Sample identity")

        col1, col2 = st.columns(2)
        with col1:
            sample_id = st.text_input(
                "Sample ID *",
                placeholder="Example: SA-CV-001"
            )
            experiment_id = st.text_input(
                "Experiment / Study ID",
                placeholder="Example: EXP-01"
            )
            collection_date = st.date_input(
                "Analysis or collection date",
                value=date.today()
            )

        with col2:
            organism = st.selectbox(
                "Organism *",
                [
                    "Staphylococcus aureus",
                    "Escherichia coli",
                    "Candida albicans",
                    "Other / not specified"
                ]
            )
            strain = st.text_input(
                "Strain / isolate",
                placeholder="Enter strain or isolate code if known"
            )
            replicate = st.text_input(
                "Replicate number",
                placeholder="Example: 1, 2, 3"
            )

        st.subheader("2. Experimental condition")

        treatment_group = st.selectbox(
            "Treatment group *",
            [
                "Untreated control",
                "Probiotic",
                "Antibiotic",
                "Other / not specified"
            ]
        )

        treatment_name = st.text_input(
            "Treatment name / details",
            placeholder="Enter preparation or antibiotic name and recorded details"
        )

        image_type = st.selectbox(
            "Image type",
            [
                "Crystal Violet",
                "Bacterial Microscopy",
                "Fungal Microscopy",
                "Other"
            ]
        )

        notes = st.text_area(
            "Additional notes",
            placeholder="Optional: sample preparation, time point, batch, or observations"
        )

        submitted = st.form_submit_button(
            "Save research sample",
            type="primary"
        )

    if submitted:
        cleaned_id = sample_id.strip()
        if not cleaned_id:
            st.error("Please enter a Sample ID.")
        elif any(
            item["Sample ID"].casefold() == cleaned_id.casefold()
            for item in st.session_state.research_samples
        ):
            st.error(
                "That Sample ID already exists in this session. "
                "Please use a unique ID."
            )
        else:
            new_record = {
                "Sample ID": cleaned_id,
                "Experiment ID": experiment_id.strip(),
                "Date": collection_date.isoformat(),
                "Organism": organism,
                "Strain / isolate": strain.strip(),
                "Replicate": replicate.strip(),
                "Treatment group": treatment_group,
                "Treatment details": treatment_name.strip(),
                "Image type": image_type,
                "Notes": notes.strip()
            }
            st.session_state.research_samples.append(new_record)
            st.success(f"Sample {cleaned_id} has been added to this session.")

    st.divider()
    st.subheader("3. Registered samples")

    samples = st.session_state.research_samples
    if samples:
        st.dataframe(samples, use_container_width=True, hide_index=True)
        csv_samples = records_to_csv(samples)
        st.download_button(
            "Download sample register (CSV)",
            data=csv_samples,
            file_name="BIOFILM360PZ_sample_register.csv",
            mime="text/csv"
        )
        st.caption(
            "Important: this first version keeps records in the current "
            "Streamlit session. Download the CSV to keep a permanent copy. "
            "A database and automatic linking to image analysis can be added later."
        )
    else:
        st.info("No samples have been registered in this session yet.")


# ---------------------------------
# IMAGE UPLOAD PAGE
# ---------------------------------
elif page == "Image Upload":
    st.title("Image Upload")
    st.write("Upload original research images.")

    image_type = st.selectbox(
        "Image type",
        [
            "Crystal Violet",
            "Bacterial Microscopy",
            "Fungal Microscopy",
            "Other"
        ]
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="general_image_upload"
    )

    if uploaded_file:
        st.image(
            uploaded_file,
            caption=f"Uploaded research image — {image_type}",
            use_container_width=True
        )
        st.success("Image received successfully.")


# ---------------------------------
# CRYSTAL VIOLET ANALYSIS
# ---------------------------------
elif page == "Crystal Violet Analysis":
    st.title("Crystal Violet Analysis")
    st.write(
        "Estimate the percentage of an image region occupied by "
        "Crystal Violet-coloured pixels."
    )

    st.warning(
        "This is an image-segmentation measurement, not a direct measurement "
        "of bacterial viability or absolute biofilm mass. Crystal Violet "
        "can stain both living and dead cells and extracellular material."
    )

    uploaded_file = st.file_uploader(
        "Upload a Crystal Violet image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="cv_upload"
    )

    if uploaded_file is not None:
        try:
            original = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("The uploaded file could not be opened as an image.")
            st.stop()

        st.subheader("1. Original image")
        st.image(original, use_container_width=True)

        st.subheader("2. Select the analysis region (ROI)")
        roi_mode = st.radio(
            "ROI selection",
            [
                "Analyse the whole image",
                "Draw a polygon ROI with Apple Pencil / touch"
            ],
            horizontal=False,
            key="cv_roi_mode"
        )

        image_width, image_height = original.size
        roi_mask = np.ones((image_height, image_width), dtype=bool)
        roi_label = "Whole image"

        if roi_mode == "Draw a polygon ROI with Apple Pencil / touch":
            if not CANVAS_AVAILABLE:
                st.error(
                    "The drawing tool is not installed yet. Add "
                    "streamlit-drawable-canvas to requirements.txt and redeploy."
                )
                st.stop()

            max_canvas_width = 900
            max_canvas_height = 650
            scale = min(
                max_canvas_width / image_width,
                max_canvas_height / image_height,
                1.0
            )
            canvas_width = max(1, int(image_width * scale))
            canvas_height = max(1, int(image_height * scale))

            canvas_background = original.resize(
                (canvas_width, canvas_height),
                Image.Resampling.LANCZOS
            )

            st.caption(
                "Use your Apple Pencil or finger to tap the polygon boundary "
                "points around the area you want to analyse. Double-tap or "
                "double-click to finish the polygon. The tinted area is the "
                "selected ROI. You can clear and redraw it."
            )

            canvas_result = st_canvas(
                fill_color="rgba(255, 0, 255, 0.28)",
                stroke_width=3,
                stroke_color="#ff00ff",
                background_image=canvas_background,
                update_streamlit=True,
                height=canvas_height,
                width=canvas_width,
                drawing_mode="polygon",
                display_toolbar=True,
                key="cv_pencil_roi_canvas"
            )

            if canvas_result.image_data is not None:
                drawn = canvas_result.image_data[:, :, :3].astype(np.int16)
                background = np.asarray(canvas_background).astype(np.int16)

                # The polygon fill changes the canvas pixels relative to
                # the untouched background. This difference identifies ROI.
                difference = np.max(
                    np.abs(drawn - background),
                    axis=2
                )
                roi_small = difference > 12

                if np.count_nonzero(roi_small) > 20:
                    roi_image_pil = Image.fromarray(
                        (roi_small.astype(np.uint8) * 255),
                        mode="L"
                    )
                    roi_image_pil = roi_image_pil.resize(
                        (image_width, image_height),
                        Image.Resampling.NEAREST
                    )
                    roi_mask = np.asarray(roi_image_pil) > 0
                    roi_label = "Pencil-drawn polygon ROI"

                    st.success(
                        f"ROI selected: {np.count_nonzero(roi_mask):,} pixels "
                        f"({np.count_nonzero(roi_mask) / roi_mask.size * 100:.2f}% "
                        "of the full image)."
                    )
                else:
                    st.info(
                        "No completed ROI detected yet. Draw a closed polygon "
                        "around the sample. Until then, the whole image is used."
                    )

        st.subheader("3. Adjust Crystal Violet colour detection")

        col1, col2 = st.columns(2)
        with col1:
            hue_range = st.slider(
                "Violet hue range (Pillow HSV scale: 0–255)",
                min_value=0,
                max_value=255,
                value=(175, 235),
                key="cv_hue_range"
            )
            min_saturation = st.slider(
                "Minimum colour saturation",
                min_value=0,
                max_value=255,
                value=35,
                key="cv_min_saturation"
            )

        with col2:
            max_brightness = st.slider(
                "Maximum brightness (HSV value)",
                min_value=0,
                max_value=255,
                value=255,
                key="cv_max_brightness"
            )
            st.caption(
                "Lower the maximum brightness only if pale background areas "
                "are being detected. Adjust thresholds using representative "
                "images and controls."
            )

        rgb = np.asarray(original)
        hsv = np.asarray(original.convert("HSV"))

        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        brightness = hsv[:, :, 2]

        colour_mask = (
            (hue >= hue_range[0]) &
            (hue <= hue_range[1]) &
            (saturation >= min_saturation) &
            (brightness <= max_brightness)
        )

        # Only pixels inside the chosen ROI are counted as stained.
        detected_mask = colour_mask & roi_mask

        # Display convention requested by the user:
        # black = detected stained pixels; white = all other pixels.
        mask_display = np.where(detected_mask, 0, 255).astype(np.uint8)
        mask_image = Image.fromarray(mask_display, mode="L")

        st.subheader("4. Detection preview")
        preview_col1, preview_col2 = st.columns(2)

        with preview_col1:
            st.image(
                original,
                caption="Original Crystal Violet image",
                use_container_width=True
            )

        with preview_col2:
            st.image(
                mask_image,
                caption="Binary mask: black = detected stain; white = background",
                use_container_width=True
            )

        roi_pixels = int(np.count_nonzero(roi_mask))
        stained_pixels = int(np.count_nonzero(detected_mask))

        coverage = (
            stained_pixels / roi_pixels * 100
            if roi_pixels > 0 else 0.0
        )

        st.subheader("5. Image measurements")
        m1, m2, m3 = st.columns(3)
        m1.metric("Pixels in ROI", f"{roi_pixels:,}")
        m2.metric("Detected stained pixels", f"{stained_pixels:,}")
        m3.metric("Detected stained coverage", f"{coverage:.2f}%")

        st.caption(
            f"Analysis region: {roi_label}. Coverage = detected stained "
            "pixels inside the ROI ÷ total ROI pixels × 100. This is a "
            "threshold-based image estimate and should be checked against "
            "manually reviewed images and experimental controls."
        )

        st.subheader("6. Download results")

        csv_data = (
            "Measurement,Value\n"
            f"Analysis region,{roi_label}\n"
            f"Image width pixels,{image_width}\n"
            f"Image height pixels,{image_height}\n"
            f"ROI pixels,{roi_pixels}\n"
            f"Detected stained pixels,{stained_pixels}\n"
            f"Detected stained coverage percentage,{coverage:.2f}\n"
            f"Hue lower limit Pillow HSV,{hue_range[0]}\n"
            f"Hue upper limit Pillow HSV,{hue_range[1]}\n"
            f"Minimum saturation,{min_saturation}\n"
            f"Maximum brightness,{max_brightness}\n"
        )

        st.download_button(
            "Download measurements (CSV)",
            data=csv_data,
            file_name="BIOFILM360PZ_CV_results.csv",
            mime="text/csv"
        )

        mask_buffer = BytesIO()
        mask_image.save(mask_buffer, format="PNG")

        st.download_button(
            "Download detected mask (PNG)",
            data=mask_buffer.getvalue(),
            file_name="BIOFILM360PZ_CV_mask_black_stain_white_background.png",
            mime="image/png"
        )


# ---------------------------------
# MICROSCOPY PAGE
# ---------------------------------
elif page == "Microscopy & Morphology":
    st.title("Microscopy & Morphology")
    st.write("This module will analyse visible microbial forms.")
    st.info(
        "Planned classes include cocci (single, pairs, chains and clusters), "
        "bacilli, yeast, budding yeast, pseudohyphae and hyphae. "
        "Morphology alone cannot confirm species identity."
    )
    st.caption("Morphology recognition AI will be integrated after dataset preparation and validation.")


# ---------------------------------
# AI PAGE
# ---------------------------------
elif page == "AI Laboratory":
    st.title("AI Laboratory")
    st.write("Future AI modules:")
    st.markdown(""" - Biofilm segmentation AI - Microbial morphology recognition AI - Exploratory biofilm structure analysis """)
    st.warning(
        "AI models are not connected yet. Predictions will only be displayed "
        "after model training and validation."
    )


# ---------------------------------
# ORGANISM DATABASE
# ---------------------------------
elif page == "Organism Database":
    st.title("Organism Database")
    st.write("""
    - Staphylococcus aureus
    - Escherichia coli
    - Candida albicans
    """)
    st.caption(
        "Strain information and reference images will be added here."
    )


# ---------------------------------
# TREATMENT DATABASE
# ---------------------------------
elif page == "Treatment Database":
    st.title("Treatment Database")
    st.write("""
    - Untreated control
    - Probiotic preparations
    - Antibiotics
    """)
    st.caption(
        "Treatment details will be entered from approved experimental records."
    )


# ---------------------------------
# RESULTS
# ---------------------------------
elif page == "Research Results":
    st.title("Research Results")
    st.info(
        "Graphs, statistics and downloadable reports will be added after "
        "sample registration and image-analysis workflows are connected."
    )


# ---------------------------------
# ABOUT
# ---------------------------------
elif page == "About the Project":
    st.title("About BIOFILM360PZ")
    st.write(""" BIOFILM 360 is a research prototype combining optical image analysis, microbial morphology assessment and AI-assisted research. Its purpose is to investigate biofilm-associated changes following probiotic and antibiotic exposure. """)
    st.caption(
        "Research tool only. AI outputs require validation and human review."
