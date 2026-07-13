from flask import Blueprint, render_template, redirect, url_for
from flask_login import login_required, current_user
from models import Prediction

main = Blueprint('main', __name__)

@main.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for('main.dashboard'))
    return render_template('landing.html', title='Welcome')

@main.route("/dashboard")
@login_required
def dashboard():
    predictions = Prediction.query.filter_by(author=current_user).order_by(Prediction.date_posted.desc()).all()
    total_scans = len(predictions)
    # Simple logic for "at risk" count
    risk_count = sum(1 for p in predictions if p.result == "Parkinson's")
    
    return render_template('dashboard/index.html', title='Dashboard', 
                           predictions=predictions, 
                           total_scans=total_scans,
                           risk_count=risk_count)
