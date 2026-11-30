import streamlit as st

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
        "This module will measure biofilm-associated "
        "image features."
    )

    st.info(
        "Image segmentation and automatic measurements "
        "will be added in the next development stage."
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
