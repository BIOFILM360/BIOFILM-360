BIOFILM360PZ — FULL INTEGRATED WEBSITE BUILD

Files
- app.py: complete Streamlit application
- requirements.txt: Python dependencies

Included sections
- Home dashboard
- Research Sample Identification
- Image Upload and persistent Image Library
- Crystal Violet Analysis (HSV thresholding, ROI, mask, overlay, scale calibration, measurements)
- Microscopy & Morphology (image-linked observations)
- Organism Database
- Treatment Database
- Research Results and descriptive comparison charts
- AI Laboratory (labelled image datasets, Random Forest classification training/evaluation/model saving)
- AI Predictions
- AI Segmentation (paired annotated masks, pixel classifier training, prediction masks/overlays)
- Biofilm Transport Simulation (simplified 2D advection-diffusion demonstration)
- AI Model Management
- Data Management and SQLite backup
- About / methodology

Deployment
1. Replace the repository's app.py with this app.py.
2. Replace requirements.txt with this requirements.txt.
3. Commit both files to the main branch.
4. Wait for Streamlit Community Cloud to install dependencies and restart.
5. Check deployment logs if installation fails.

Important scientific and technical notes
- This is an integrated research prototype, not a clinically validated diagnostic platform.
- Classification models need representative, correctly labelled images. Confidence scores are not calibrated probabilities.
- AI segmentation needs paired original images and human-checked binary masks (white foreground, black background).
- Keep images from the same biological replicate/experiment together during final validation to avoid data leakage.
- The transport simulation is a simplified dimensionless 2D advection-diffusion demonstration, not validated CFD or pharmacokinetic modelling.
- Crystal Violet coverage is a threshold-based image metric; it does not measure viability or absolute biofilm mass.
- Pixel measurements convert to physical units only with a valid image scale calibration.
- SQLite is stored in the app's local directory. Streamlit Community Cloud local storage is not a guaranteed archival database. Download backups regularly and use managed external storage before relying on the platform for irreplaceable research data.
- The application passed Python syntax parsing and database-schema initialization checks in the build environment. Full live Streamlit deployment and device interaction still require testing in the user's deployment.
