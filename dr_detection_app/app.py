import os
import cv2
import threading
import smtplib
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

# Import database models and ML engine functions
from models import db, PatientRecord
from ml_engine import apply_ben_graham_filter, predict_dr, generate_heatmap

# Flask app configuration
app = Flask(__name__)
basedir = os.path.abspath(os.path.dirname(__file__))

# Security settings for file uploads and sessions
app.config['SECRET_KEY'] = '6fc77d949c5e40ba814f3ba3a533ff53' # Static secure key 
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'dr_database.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join(basedir, 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload limit

# Email Configuration Settings
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'vigneshit053@gmail.com'
app.config['MAIL_PASSWORD'] = 'jnvsouopxmeqzumr'
app.config['MAIL_DEFAULT_SENDER'] = 'vigneshit053@gmail.com'

# Clinic Information Details (For Email Footer & Header layout models)
app.config['CLINIC_NAME'] = 'RetinaAI Specialist and Vision Center'
app.config['CLINIC_PHONE'] = '+1 (234) 567-890'
app.config['CLINIC_ADDRESS'] = '789 Medical Parkway Suite 101, Diagnostics'




# Bind DB configuration to application
db.init_app(app)

# Create mandatory asset upload endpoints on startup
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Application Context handling for table initiation
with app.app_context():
    db.create_all()

# Validate formats
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename: str) -> bool:
    """Checks if uploaded asset contains valid image extensions"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def send_email_report(patient_email, patient_name, prediction, confidence_score):
    """Sends diagnosis summary to patient's address using smtplib layer"""
    if not patient_email:
        return
        
    sender = app.config.get('MAIL_USERNAME')
    pwd = app.config.get('MAIL_PASSWORD')
    
    if sender == 'your-sender-email@gmail.com' or not pwd:
         print("SMTP Pipeline Error - Update app.config to execute email logic.")
         return

    msg = MIMEMultipart()
    msg['From'] = app.config.get('MAIL_DEFAULT_SENDER')
    msg['To'] = patient_email
    msg['Subject'] = f"RetinaAI Automated Diagnosis Report - {patient_name}"
    
    html_body = f"""
    <html>
      <body style="font-family: 'Segoe UI', Arial, sans-serif; color: #1e293b; margin: 0; padding: 25px; background-color: #f1f5f9;">
        <div style="max-width: 600px; margin: 0 auto; background: #ffffff; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 12px rgba(0,0,0,0.08);">
          <div style="background: linear-gradient(135deg, #020617 0%, #1e1b4b 100%); color: #ffffff; padding: 32px; text-align: center;">
            <h1 style="margin: 0; font-size: 26px; font-weight: 800; letter-spacing: -0.5px;">Retinal Diagnostics Report</h1>
            <p style="margin: 6px 0 0; opacity: 0.85; font-size: 14px;">Powered by {app.config.get('CLINIC_NAME')}</p>
          </div>
          <div style="padding: 35px;">
            <p style="font-size: 16px; font-weight: 600; margin-bottom: 20px;">Dear {patient_name},</p>
            <p style="line-height: 1.6; color: #475569;">Your retinal fundus scan analysis has been successfully executed through our Neural Matrix pipeline execution models configuration benchmarks.</p>
            
            <table style="width: 100%; border-collapse: separate; border-spacing: 0; margin: 25px 0; background: #f8fafc; border-radius: 8px; border: 1px solid #e2e8f0; overflow: hidden;">
              <tr style="border-bottom: 1px solid #e2e8f0;">
                <td style="padding: 16px; font-weight: 600; width: 45%; color: #64748b; background: #f1f5f9;">Diagnosis Category</td>
                <td style="padding: 16px; font-weight: 800; font-size: 15px; color: { '#ef4444' if prediction == 'Diabetic Retinopathy' else '#10b981' };">{prediction}</td>
              </tr>
              <tr>
                <td style="padding: 16px; font-weight: 600; color: #64748b; background: #f1f5f9;">Engine Confidence</td>
                <td style="padding: 16px; font-weight: 700; color: #0f172a;">{confidence_score:.2f}% Match</td>
              </tr>
            </table>

            <div style="padding: 16px; background: #fffbeb; border-left: 4px solid #f59e0b; margin-bottom: 30px; border-radius: 6px;">
              <p style="margin: 0; font-size: 13px; color: #78350f; line-height: 1.6;">💡 <strong>Important Medical Information:</strong> This automated layout matrices support decisionaid support mesh node architecture config indicators should not bypass specialized direct consulting streams with certified ophthalmic physicians.</p>
            </div>

            <div style="border-top: 1px solid #e2e8f0; padding-top: 25px; margin-top: 30px;">
              <p style="margin: 0; font-size: 14px; font-weight: 700; color: #0f172a;">Best Regards Support,</p>
              <p style="margin: 4px 0; font-size: 15px; font-weight: 500; color: #1e1b4b;">{app.config.get('CLINIC_NAME')}</p>
              <p style="margin: 4px 0; font-size: 12px; color: #64748b;">📍 {app.config.get('CLINIC_ADDRESS')}</p>
              <p style="margin: 2px 0; font-size: 12px; color: #64748b;">📞 Support Contact: {app.config.get('CLINIC_PHONE')}</p>
            </div>
          </div>
        </div>
      </body>
    </html>
    """
    msg.attach(MIMEText(html_body, 'html'))


    try:
        server = smtplib.SMTP(app.config.get('MAIL_SERVER'), app.config.get('MAIL_PORT'))
        server.starttls()
        server.login(sender, pwd)
        server.sendmail(sender, patient_email, msg.as_string())
        server.quit()
        print(f"Email report successfully streamed to {patient_email}")
    except Exception as e:
         print(f"Mail pipeline disruption trigger exception: {str(e)}")


@app.route('/')
def index():
    """Renders user landing and interface interface"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles POST execution file uploads for inference generation"""
    if 'image' not in request.files:
        flash('Data streaming mismatch - no image buffer found', 'danger')
        return redirect(url_for('index'))
        
    patient_name = request.form.get('patient_name')
    patient_email = request.form.get('patient_email')
    file = request.files['image']

    
    # Input parameter validation 
    if not patient_name or file.filename == '':
        flash('Fields are empty, both Patient Name and Fundus scan are mandatory.', 'warning')
        return redirect(url_for('index'))
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        
        # Adding timestamp hash to prevent absolute file duplicates
        unique_prefix = datetime.now().strftime("%Y%m%d%H%M%S_")
        unique_filename = unique_prefix + filename
        
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(file_path)
        
        try:
            # 1. Pipeline Segment 1: Ben Graham intensity correction 
            processed_img_np = apply_ben_graham_filter(file_path)
            
            # Save processed image buffer for result dashboarding comparison
            processed_filename = f"processed_{unique_filename}"
            processed_path = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)
            
            # Covert RGB back to BGR formatting for OpenCV writing stream
            processed_bgr = cv2.cvtColor(processed_img_np, cv2.COLOR_RGB2BGR)
            cv2.imwrite(processed_path, processed_bgr)
            
            # 2. Pipeline Segment 2: Prediction Layer
            prediction_label, confidence_score = predict_dr(processed_img_np)
            
            # 3. Pipeline Segment 3: Explainable AI heatmap integration
            heatmap_name = generate_heatmap(unique_filename, processed_img_np, app.config['UPLOAD_FOLDER'])
            
            # Database commitment segment
            record = PatientRecord(
                patient_name=patient_name,
                patient_email=patient_email,
                image_filename=unique_filename, # Original image
                heatmap_filename=heatmap_name,
                prediction=prediction_label,
                confidence_score=confidence_score
            )
            db.session.add(record)
            db.session.commit()
            
            # Asynchronous email triggering cascade 
            if patient_email:
                 threading.Thread(target=send_email_report, args=(
                     patient_email, patient_name, prediction_label, confidence_score
                 )).start()

            
            return redirect(url_for('result', id=record.id))
            
        except Exception as e:
            flash(f'Hardware pipeline processing failure: {str(e)}', 'danger')
            return redirect(url_for('index'))
            
    flash('Asset format error - acceptable types include [PNG, JPG, JPEG]', 'danger')
    return redirect(url_for('index'))

@app.route('/result/<int:id>')
def result(id):
    """Visualizes specific diagnosis diagnostic parameters and CAM maps"""
    record = PatientRecord.query.get_or_404(id)
    # Define processed filename configuration that aligns with app stream
    processed_filename = f"processed_{record.image_filename}"
    return render_template('result.html', record=record, processed_filename=processed_filename)

@app.route('/history')
def history():
    """Renders list configuration dashboard matrix for all stored configurations"""
    records = PatientRecord.query.order_by(PatientRecord.timestamp.desc()).all()
    
    # Simple Dashboard aggregator variables
    total = len(records)
    dr_cases = sum(1 for r in records if r.prediction == 'Diabetic Retinopathy')
    healthy_cases = total - dr_cases
    accuracy_sum = sum( r.confidence_score for r in records ) if total > 0 else 0
    avg_conf = accuracy_sum / total if total > 0 else 0
    
    return render_template('history.html', 
                          records=records, 
                          total=total, 
                          dr_cases=dr_cases, 
                          healthy_cases=healthy_cases,
                          avg_conf=avg_conf)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
