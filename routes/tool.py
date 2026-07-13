import os
import secrets
from flask import Blueprint, render_template, url_for, flash, redirect, request, current_app
from flask_login import current_user, login_required
from extensions import db
from models import Prediction
from PIL import Image
from model_loader import predict_spiral as ai_predict_spiral, predict_brain as ai_predict_brain

tool = Blueprint('tool', __name__)

def save_picture(form_picture):
    random_hex = secrets.token_hex(8)
    _, f_ext = os.path.splitext(form_picture.filename)
    picture_fn = random_hex + f_ext
    picture_path = os.path.join(current_app.root_path, 'static/uploads', picture_fn)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(picture_path), exist_ok=True)
    
    # In a real app we might resize, but for analysis keeping original quality might be important.
    # We'll save a thumbnail for display maybe? Or just save as is.
    # Let's save a reasonable size for web display.
    output_size = (800, 800) 
    i = Image.open(form_picture)
    i.thumbnail(output_size)
    i.save(picture_path)
    
    return picture_fn

def get_recommendations(result, confidence, scan_type):
    """Generate personalized recommendations based on analysis results"""
    recommendations = {
        'actions': [],
        'lifestyle': [],
        'monitoring': [],
        'disclaimer': 'This AI analysis is for informational purposes only and should not replace professional medical advice. Please consult with a qualified neurologist for proper diagnosis and treatment.'
    }
    
    if scan_type == 'spiral':
        if result == "Parkinson's":
            recommendations['actions'] = [
                "Schedule an appointment with a neurologist as soon as possible",
                "Bring this analysis and your drawing to your appointment",
                "Consider getting a comprehensive neurological examination"
            ]
            recommendations['lifestyle'] = [
                "Maintain regular physical exercise to help with motor symptoms",
                "Practice fine motor skills through activities like writing or drawing",
                "Join a Parkinson's support group for emotional support"
            ]
            recommendations['monitoring'] = [
                "Track your symptoms daily using a journal",
                "Perform spiral drawing tests weekly to monitor progression",
                "Note any changes in tremor patterns or severity"
            ]
        else:
            recommendations['actions'] = [
                "Continue regular health check-ups",
                "Monitor for any changes in motor control",
                "Maintain a healthy lifestyle"
            ]
            recommendations['lifestyle'] = [
                "Stay physically active with regular exercise",
                "Maintain a balanced diet rich in antioxidants",
                "Get adequate sleep and manage stress"
            ]
            recommendations['monitoring'] = [
                "Perform periodic self-assessments",
                "Be aware of early warning signs",
                "Schedule annual neurological screenings if over 60"
            ]
    
    elif scan_type == 'brain':
        if result == "Advanced":
            recommendations['actions'] = [
                "URGENT: Consult with a movement disorder specialist immediately",
                "Discuss advanced treatment options including medication adjustment",
                "Consider deep brain stimulation (DBS) evaluation"
            ]
            recommendations['lifestyle'] = [
                "Work with a physical therapist for mobility exercises",
                "Consult an occupational therapist for daily living adaptations",
                "Ensure proper nutrition and hydration"
            ]
            recommendations['monitoring'] = [
                "Regular MRI scans as recommended by your neurologist",
                "Daily symptom tracking and medication response",
                "Caregiver support and safety measures at home"
            ]
        elif result == "Moderate":
            recommendations['actions'] = [
                "Schedule follow-up with your neurologist within 2-4 weeks",
                "Discuss medication optimization",
                "Consider enrolling in clinical trials"
            ]
            recommendations['lifestyle'] = [
                "Engage in regular physical therapy",
                "Practice balance and coordination exercises",
                "Maintain social connections and mental stimulation"
            ]
            recommendations['monitoring'] = [
                "Monitor symptom progression monthly",
                "Track medication effectiveness",
                "Regular brain imaging every 6-12 months"
            ]
        elif result == "Early Stage":
            recommendations['actions'] = [
                "Consult with a neurologist for early intervention strategies",
                "Discuss neuroprotective treatment options",
                "Get a comprehensive baseline assessment"
            ]
            recommendations['lifestyle'] = [
                "Start a regular exercise program (aerobic and strength training)",
                "Maintain cognitive activities (puzzles, reading, learning)",
                "Optimize diet with anti-inflammatory foods"
            ]
            recommendations['monitoring'] = [
                "Quarterly neurological check-ups",
                "Annual brain imaging",
                "Track subtle changes in motor function"
            ]
        else:  # Healthy
            recommendations['actions'] = [
                "Continue preventive health measures",
                "Stay informed about Parkinson's risk factors",
                "Maintain regular medical check-ups"
            ]
            recommendations['lifestyle'] = [
                "Regular aerobic exercise (30+ minutes, 5 days/week)",
                "Mediterranean diet for brain health",
                "Adequate sleep (7-9 hours nightly)"
            ]
            recommendations['monitoring'] = [
                "Annual health screenings after age 60",
                "Be aware of early symptoms",
                "Periodic brain health assessments"
            ]
    
    return recommendations

# Mock prediction functions kept for reference
# Now using real AI models via model_loader.py



@tool.route("/predict", methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        if file:
            filename = save_picture(file)
            
            # --- AI PREDICTION LOGIC (REAL MODEL) ---
            full_path = os.path.join(current_app.root_path, 'static/uploads', filename)
            result, confidence = ai_predict_spiral(full_path)
            # ----------------------------------------
            
            # Save to database
            prediction = Prediction(image_file=filename, scan_type='spiral', result=result, confidence=confidence, user_id=current_user.id)
            db.session.add(prediction)
            db.session.commit()
            
            # Get previous scans for comparison
            previous_scans = Prediction.query.filter_by(
                user_id=current_user.id, 
                scan_type='spiral'
            ).order_by(Prediction.date_posted.desc()).limit(5).all()
            
            # Calculate risk level
            risk_level = "Low" if result == "Healthy" else "High"
            if confidence < 0.7:
                risk_level = "Medium"
            
            # Generate recommendations
            recommendations = get_recommendations(result, confidence, 'spiral')
            
            # Render results on same page
            return render_template('tool/predict.html', 
                                 title='Spiral Analysis Results',
                                 show_results=True,
                                 result=result,
                                 confidence=confidence,
                                 risk_level=risk_level,
                                 image_file=filename,
                                 recommendations=recommendations,
                                 previous_scans=previous_scans)
            
    return render_template('tool/predict.html', title='New Prediction', show_results=False)

@tool.route("/predict/brain", methods=['GET', 'POST'])
@login_required
def predict_brain():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        if file:
            filename = save_picture(file)
            
            # --- BRAIN SCAN AI PREDICTION LOGIC (REAL MODEL) ---
            full_path = os.path.join(current_app.root_path, 'static/uploads', filename)
            result, confidence = ai_predict_brain(full_path)
            # ---------------------------------------------------
            
            # Save to database
            prediction = Prediction(image_file=filename, scan_type='brain', result=result, confidence=confidence, user_id=current_user.id)
            db.session.add(prediction)
            db.session.commit()
            
            # Get previous scans for comparison
            previous_scans = Prediction.query.filter_by(
                user_id=current_user.id, 
                scan_type='brain'
            ).order_by(Prediction.date_posted.desc()).limit(5).all()
            
            # Calculate risk level based on severity
            risk_level = "Low" if result == "Healthy" else ("Medium" if result == "Early Stage" else "High")
            
            # Generate recommendations
            recommendations = get_recommendations(result, confidence, 'brain')
            
            # Render results on same page
            return render_template('tool/predict_brain.html', 
                                 title='Brain Scan Analysis Results',
                                 show_results=True,
                                 result=result,
                                 confidence=confidence,
                                 risk_level=risk_level,
                                 image_file=filename,
                                 recommendations=recommendations,
                                 previous_scans=previous_scans)
            
    return render_template('tool/predict_brain.html', title='Brain Scan Analysis', show_results=False)
    """Generate personalized recommendations based on analysis results"""
    recommendations = {
        'actions': [],
        'lifestyle': [],
        'monitoring': [],
        'disclaimer': 'This AI analysis is for informational purposes only and should not replace professional medical advice. Please consult with a qualified neurologist for proper diagnosis and treatment.'
    }
    
    if scan_type == 'spiral':
        if result == "Parkinson's":
            recommendations['actions'] = [
                "Schedule an appointment with a neurologist as soon as possible",
                "Bring this analysis and your drawing to your appointment",
                "Consider getting a comprehensive neurological examination"
            ]
            recommendations['lifestyle'] = [
                "Maintain regular physical exercise to help with motor symptoms",
                "Practice fine motor skills through activities like writing or drawing",
                "Join a Parkinson's support group for emotional support"
            ]
            recommendations['monitoring'] = [
                "Track your symptoms daily using a journal",
                "Perform spiral drawing tests weekly to monitor progression",
                "Note any changes in tremor patterns or severity"
            ]
        else:
            recommendations['actions'] = [
                "Continue regular health check-ups",
                "Monitor for any changes in motor control",
                "Maintain a healthy lifestyle"
            ]
            recommendations['lifestyle'] = [
                "Stay physically active with regular exercise",
                "Maintain a balanced diet rich in antioxidants",
                "Get adequate sleep and manage stress"
            ]
            recommendations['monitoring'] = [
                "Perform periodic self-assessments",
                "Be aware of early warning signs",
                "Schedule annual neurological screenings if over 60"
            ]
    
    elif scan_type == 'brain':
        if result == "Advanced":
            recommendations['actions'] = [
                "URGENT: Consult with a movement disorder specialist immediately",
                "Discuss advanced treatment options including medication adjustment",
                "Consider deep brain stimulation (DBS) evaluation"
            ]
            recommendations['lifestyle'] = [
                "Work with a physical therapist for mobility exercises",
                "Consult an occupational therapist for daily living adaptations",
                "Ensure proper nutrition and hydration"
            ]
            recommendations['monitoring'] = [
                "Regular MRI scans as recommended by your neurologist",
                "Daily symptom tracking and medication response",
                "Caregiver support and safety measures at home"
            ]
        elif result == "Moderate":
            recommendations['actions'] = [
                "Schedule follow-up with your neurologist within 2-4 weeks",
                "Discuss medication optimization",
                "Consider enrolling in clinical trials"
            ]
            recommendations['lifestyle'] = [
                "Engage in regular physical therapy",
                "Practice balance and coordination exercises",
                "Maintain social connections and mental stimulation"
            ]
            recommendations['monitoring'] = [
                "Monitor symptom progression monthly",
                "Track medication effectiveness",
                "Regular brain imaging every 6-12 months"
            ]
        elif result == "Early Stage":
            recommendations['actions'] = [
                "Consult with a neurologist for early intervention strategies",
                "Discuss neuroprotective treatment options",
                "Get a comprehensive baseline assessment"
            ]
            recommendations['lifestyle'] = [
                "Start a regular exercise program (aerobic and strength training)",
                "Maintain cognitive activities (puzzles, reading, learning)",
                "Optimize diet with anti-inflammatory foods"
            ]
            recommendations['monitoring'] = [
                "Quarterly neurological check-ups",
                "Annual brain imaging",
                "Track subtle changes in motor function"
            ]
        else:  # Healthy
            recommendations['actions'] = [
                "Continue preventive health measures",
                "Stay informed about Parkinson's risk factors",
                "Maintain regular medical check-ups"
            ]
            recommendations['lifestyle'] = [
                "Regular aerobic exercise (30+ minutes, 5 days/week)",
                "Mediterranean diet for brain health",
                "Adequate sleep (7-9 hours nightly)"
            ]
            recommendations['monitoring'] = [
                "Annual health screenings after age 60",
                "Be aware of early symptoms",
                "Periodic brain health assessments"
            ]
    
    return recommendations
