import streamlit as st
import numpy as np
from PIL import Image
from io import BytesIO

# ---------------------------------
# BIOFILM 360 - Main Website
# ---------------------------------

st.set_page_config(
    page_title="BIOFILM360PZ",
    page_icon="🔬",
    layout="wide"
)

# Website styling
st.markdown("""
<style>
.main {
    background-color: #f7faf9;
}
h1 {
    color: #17333A;
}
h2, h3 {
    color: #24545A;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("🔬 BIOFILM 360")
st.sidebar.caption("Integrated Biofilm Research Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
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

# HOME PAGE
if page == "Home":

    st.title("🔬 BIOFILM 360")
    st.subheader(
        "Optical Biofilm Assessment | Microbial Morphology | AI"
    )

    st.markdown("""
    Welcome to BIOFILM360PZ.

    An integrated research platform designed to study
    microbial biofilms using image analysis, microscopy,
    experimental data and artificial intelligence.
    """)

    st.divider()

    st.header("Research Modules")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🧫 Crystal Violet Analysis")
        st.write(
            "Measure biofilm-associated coverage and "
            "image intensity."
        )

        st.info("🔬 Microscopy & Morphology")
        st.write(
            "Explore cocci, clusters, pairs, chains, "
            "bacilli and fungal forms."
        )

    with col2:
        st.info("🧠 AI Laboratory")
        st.write(
            "Develop biofilm segmentation and "
            "microbial morphology recognition."
        )

        st.info("📊 Research Results")
        st.write(
            "Organise measurements and compare "
            "experimental groups."
        )

    st.divider()

    st.subheader("Project Organisms")

    st.write(
        "Staphylococcus aureus | Escherichia coli | "
        "Candida albicans"
    )

    st.caption(
        "BIOFILM 360 — Research prototype"
    )

# IMAGE UPLOAD PAGE
elif page == "Image Upload":

    st.title("Image Upload")
    st.write("Upload original research images.")

    image_type = st.selectbox(
        "Image type",
        ["Crystal Violet", "Bacterial Microscopy",
         "Fungal Microscopy", "Other"]
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "tif", "tiff"]
    )

    if uploaded_file:
        st.image(
            uploaded_file,
            caption="Uploaded research image",
            use_container_width=True
        )

        st.success("Image received successfully.")

# CRYSTAL VIOLET PAGE
elif page == "Crystal Violet Analysis":

    st.title("Crystal Violet Analysis")
    st.write(
        "Analyse Crystal Violet-stained biofilm images "
        "using adjustable colour segmentation."
    )

    st.warning(
        "This first version measures image-associated "
        "staining, not bacterial viability."
    )

    uploaded_file = st.file_uploader(
        "Upload a Crystal Violet image",
        type=["png", "jpg", "jpeg"],
        key="cv_upload"
    )

    if uploaded_file is not None:

        original = Image.open(uploaded_file).convert("RGB")
        rgb = np.array(original)

        st.subheader("1. Original image")
        st.image(original, use_container_width=True)

        st.subheader("2. Adjust detection settings")

        hue_range = st.slider(
            "Violet hue range",
            min_value=0,
            max_value=255,
            value=(175, 235)
        )

        min_saturation = st.slider(
            "Minimum colour saturation",
            min_value=0,
            max_value=255,
            value=35
        )

        st.subheader("2. Select analysis region (ROI)")
        
        left, right = st.slider(
            "Horizontal boundaries (%)",
            min_value=0,
            max_value=100,
            value=(0, 100)
        )

        top, bottom = st.slider(
            "Vertical boundaries (%)",
            min_value=0,
            max_value=100,
            value=(0, 100)
        )

        width, height = original.size

        x1 = int(width * left / 100)
        x2 = int(width * right / 100)
        y1 = int(height * top / 100)
        y2 = int(height * bottom / 100)

        if x2 <= x1 or y2 <= y1:
            st.error("Please select a valid ROI.")
            st.stop()

        roi_image = original.crop((x1, y1, x2, y2))

        st.image(
            roi_image,
            caption="Selected analysis region",
            use_container_width=True
        )

        st.subheader("3. Adjust detection settings")

        hue_range = st.slider(
            "Violet hue range",
            0,
            179,
            value=(175, 179),
            key="violet_hue_range"
        )

        min_saturation = st.slider(
            "Minimum colour saturation",
            min_value=0,
            max_value=255,
            value=35,
            key="minimum_colour_saturation"
        )

        hsv = np.array(roi_image.convert("HSV"))

        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]

        mask = (
            (hue >= hue_range[0]) &
            (hue <= hue_range[1]) &
            (saturation >= min_saturation)
        )

        mask_image = Image.fromarray(
            (mask * 255).astype(np.uint8)
        )

        st.subheader("3. Detected staining mask")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                roi_image,
                caption="Original image",
                use_container_width=True
            )

        with col2:
            st.image(
                mask_image,
                caption="Detected violet regions (white)",
                use_container_width=True
            )

        total_pixels = mask.size
        stained_pixels = int(np.count_nonzero(mask))

        coverage = (
            stained_pixels / total_pixels
        ) * 100

        st.subheader("4. Image measurements")

        m1, m2, m3 = st.columns(3)

        m1.metric("Total pixels", f"{total_pixels:,}")
        m2.metric("Detected pixels", f"{stained_pixels:,}")
        m3.metric("Detected coverage", f"{coverage:.2f}%")

        st.caption(
            "Coverage = detected violet pixels / total image "
            "pixels × 100. This version analyses the whole "
            "image; ROI selection will be added later."
        )

        st.subheader("5. Download results")

        csv_data = (
            "Measurement,Value\n"
            f"Total pixels,{total_pixels}\n"
            f"Detected pixels,{stained_pixels}\n"
            f"Detected coverage percentage,{coverage:.2f}\n"
            f"Hue lower limit,{hue_range[0]}\n"
            f"Hue upper limit,{hue_range[1]}\n"
            f"Minimum saturation,{min_saturation}\n"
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
            file_name="BIOFILM360PZ_mask.png",
            mime="image/png"
        )
        
# MICROSCOPY PAGE
elif page == "Microscopy & Morphology":

    st.title("Microscopy & Morphology")

    st.write(
        "This module will analyse visible microbial forms."
    )

    st.info(
        "Morphology recognition AI will be integrated later."
    )

# AI PAGE
elif page == "AI Laboratory":

    st.title("AI Laboratory")

    st.write("Future AI modules:")

    st.markdown("""
    - Biofilm segmentation AI
    - Microbial morphology recognition AI
    - Exploratory biofilm structure analysis
    """)

    st.warning(
        "AI models are not connected yet. "
        "Predictions will only be displayed after "
        "model training and validation."
    )

# ORGANISM DATABASE
elif page == "Organism Database":

    st.title("Organism Database")

    st.write("""
    - Staphylococcus aureus
    - Escherichia coli
    - Candida albicans
    """)
    st.caption(
        "Strain information and reference images "
        "will be added here."
    )

# TREATMENT DATABASE
elif page == "Treatment Database":

    st.title("Treatment Database")

    st.write("""
    - Untreated control
    - Probiotic preparations
    - Antibiotics
    """)

    st.caption(
        "Treatment details will be entered from "
        "approved experimental records."
    )

# RESULTS
elif page == "Research Results":

    st.title("Research Results")

    st.info(
        "Graphs, statistics and downloadable reports "
        "will be added after image analysis is implemented."
    )

# ABOUT
elif page == "About the Project":

    st.title("About BIOFILM 360")

    st.write("""
    BIOFILM 360 is a research prototype combining
    optical image analysis, microbial morphology
    assessment and AI-assisted research.

    Its purpose is to investigate biofilm-associated
    changes following probiotic and antibiotic exposure.
    """)

    st.caption(
        "Research tool only. AI outputs require validation "
        "and human review."
    )
