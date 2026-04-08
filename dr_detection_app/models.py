import torch
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class PatientRecord(db.Model):
    """
    SQLAlchemy Database Model for storing Patient Diagnosis Records.
    
    Attributes:
        id (int): Primary key.
        patient_name (str): Name of the patient.
        image_filename (str): Name structure for the uploaded fundus image.
        heatmap_filename (str): Name structure for the generated Grad-CAM heatmap.
        prediction (str): Diagnosis result ('Healthy' or 'Diabetic Retinopathy').
        confidence_score (float): Probability percentage of the prediction.
        timestamp (datetime): Auto-generated time of the record creation.
    """
    __tablename__ = 'patient_records'
    
    id = db.Column(db.Integer, primary_key=True)
    patient_name = db.Column(db.String(100), nullable=False)
    patient_email = db.Column(db.String(120), nullable=True) # Email for sending reports
    image_filename = db.Column(db.String(100), nullable=False)
    heatmap_filename = db.Column(db.String(100), nullable=False)
    prediction = db.Column(db.String(50), nullable=False)  # 'Healthy' or 'Diabetic Retinopathy'
    confidence_score = db.Column(db.Float, nullable=False) # Percentage (e.g. 95.4)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<PatientRecord {self.patient_name} - {self.prediction}>"
