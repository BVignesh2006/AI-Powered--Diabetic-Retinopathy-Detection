# AI-Powered Diabetic Retinopathy Detection

This project uses deep learning to detect Diabetic Retinopathy from retinal images.

## Features
- Diabetic Retinopathy classification.
- Flask-based web interface for easy uploading and analysis.
- Grad-CAM visualization to explain model predictions (Heatmaps).
- History tracking of previous scans.

## Project Structure
- `dr_detection_app/`: Main web application.
- `dr_model_winning.pth`: The trained deep learning model.
- `static/`: Contains uploaded and processed images.
- `templates/`: HTML templates for the UI.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r dr_detection_app/requirements.txt
   ```
2. Run the application:
   ```bash
   python dr_detection_app/app.py
   ```
3. Open `http://localhost:5000` in your browser.

## Dataset
This project was trained on retinal image datasets categorized by severity.
