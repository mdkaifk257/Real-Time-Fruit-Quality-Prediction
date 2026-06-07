from flask import Flask, request, render_template, redirect, url_for, session, flash, Response
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO
import mysql.connector
import numpy as np
import cv2
import torch
import os
import logging
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'fruitqualitykey'

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# YOLO class labels from your model
YOLO_LABELS = [
    'Apple_Bad', 'Apple_Good', 'Banana_Bad', 'Banana_Good', 'Good_Apple-Bad_Apple', 
    'Guava_Bad', 'Guava_Good', 'Lime_Bad', 'Lime_Good', 'Orange_Bad', 'Orange_Good', 
    'Pomegranate_Bad', 'Pomegranate_Good'
]

# Load models
try:
    model = load_model('fruitnet_model.h5')
    yolo_model = YOLO('best.pt')
    logger.info('Models loaded successfully')
except Exception as e:
    logger.error(f'Model loading failed: {e}')
    raise

class_labels = [
    "Apple_Bad", "Apple_Good", "Apple_mixed", "Banana_Bad", "Banana_Good", "Banana_mixed",
    "Guava_Bad", "Guava_Good", "Guava_mixed", "Lemon_mixed", "Lime_Bad", "Lime_Good",
    "Orange_Bad", "Orange_Good", "Orange_mixed", "Pomegranate_Bad", "Pomegranate_Good", "Pomegranate_mixed"
]

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# MySQL DB config
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': 'Kaif@821',
    'database': 'fruit_quality_db'
}

def get_db_connection():
    return mysql.connector.connect(**db_config)

def initialize_database():
    # First, connect to MySQL without specifying a database to create it if it doesn't exist
    temp_config = db_config.copy()
    temp_config.pop('database', None)
    conn = mysql.connector.connect(**temp_config)
    cursor = conn.cursor()
    cursor.execute("CREATE DATABASE IF NOT EXISTS fruit_quality_db")
    cursor.close()
    conn.close()

    # Now, connect to the database to create tables
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(255),
            email VARCHAR(255) UNIQUE,
            password VARCHAR(255),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            filename VARCHAR(255),
            prediction VARCHAR(50),
            probability FLOAT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')
    conn.commit()
    cursor.close()
    conn.close()

initialize_database()

fruit_info = {
    "Apple_Bad": {"cause": "Overripe, bruised or fungus-affected.", "treatment": "Discard or compost."},
    "Apple_Good": {"cause": "Fresh and good quality.", "treatment": "Ready to eat or sell."},
    "Apple_mixed": {"cause": "Contains both good and bad parts.", "treatment": "Manually sort the bad ones."},
    "Banana_Bad": {"cause": "Overripe or fungal spots.", "treatment": "Not good for consumption."},
    "Banana_Good": {"cause": "Proper ripeness and color.", "treatment": "Good for consumption or market."},
    "Banana_mixed": {"cause": "Partial ripeness or early decay.", "treatment": "Use in processing or sort manually."},
    "Guava_Bad": {"cause": "Soft spots or worm infestation.", "treatment": "Dispose properly."},
    "Guava_Good": {"cause": "Fresh, firm, and clean skin.", "treatment": "Good for direct consumption."},
    "Guava_mixed": {"cause": "Some blemishes or early ripening.", "treatment": "Consider juice or pulp extraction."},
    "Lemon_mixed": {"cause": "Size or ripeness variation.", "treatment": "Sort based on intended use."},
    "Lime_Bad": {"cause": "Dry, shriveled, or mold spots.", "treatment": "Unsuitable for use."},
    "Lime_Good": {"cause": "Bright skin and firm touch.", "treatment": "High quality for kitchen or export."},
    "Orange_Bad": {"cause": "Soft spots, dull color.", "treatment": "Discard or juice with caution."},
    "Orange_Good": {"cause": "Bright color, smooth skin.", "treatment": "Ideal for consumption."},
    "Orange_mixed": {"cause": "Mixed quality in batch.", "treatment": "Manual quality segregation required."},
    "Pomegranate_Bad": {"cause": "Cracks, fungal spots.", "treatment": "Not suitable for sale."},
    "Pomegranate_Good": {"cause": "Tight skin, deep color.", "treatment": "Ideal for market."},
    "Pomegranate_mixed": {"cause": "Partial damage or over-ripeness.", "treatment": "Sort or use in processing."}
}

# YOLO Live Detection Functions
def draw_professional_bbox(image, x1, y1, x2, y2, label, confidence):
    """Draw professional YOLO-style bounding box with color coding for fruit quality"""
    
    # Color scheme based on fruit quality and type
    color_map = {
        'Good': (0, 255, 0),        # Green for good quality
        'Bad': (0, 0, 255),         # Red for bad quality
        'Apple': (255, 100, 0),     # Blue-ish for Apple
        'Banana': (0, 255, 255),    # Yellow for Banana
        'Guava': (128, 255, 0),     # Light green for Guava
        'Lime': (0, 255, 128),      # Lime green for Lime
        'Orange': (0, 165, 255),    # Orange color for Orange
        'Pomegranate': (128, 0, 128) # Purple for Pomegranate
    }
    
    # Determine color based on label
    box_color = (255, 255, 255)  # Default white
    
    # Priority: Bad takes precedence, then Good, then fruit type
    if 'Bad' in label:
        box_color = color_map['Bad']
    elif 'Good' in label:
        box_color = color_map['Good']
    else:
        # Check for fruit type
        for fruit in ['Apple', 'Banana', 'Guava', 'Lime', 'Orange', 'Pomegranate']:
            if fruit in label:
                box_color = color_map.get(fruit, (255, 255, 255))
                break
    
    # Calculate adaptive thickness based on image size
    img_height, img_width = image.shape[:2]
    thickness = max(2, int((img_width + img_height) / 1000))
    
    # Draw main bounding box
    cv2.rectangle(image, (x1, y1), (x2, y2), box_color, thickness)
    
    # Add corner accents for modern look
    corner_length = min(25, (x2-x1)//6, (y2-y1)//6)
    accent_thickness = thickness + 1
    
    # Top-left corner
    cv2.line(image, (x1, y1), (x1 + corner_length, y1), box_color, accent_thickness)
    cv2.line(image, (x1, y1), (x1, y1 + corner_length), box_color, accent_thickness)
    
    # Top-right corner
    cv2.line(image, (x2, y1), (x2 - corner_length, y1), box_color, accent_thickness)
    cv2.line(image, (x2, y1), (x2, y1 + corner_length), box_color, accent_thickness)
    
    # Bottom-left corner
    cv2.line(image, (x1, y2), (x1 + corner_length, y2), box_color, accent_thickness)
    cv2.line(image, (x1, y2), (x1, y2 - corner_length), box_color, accent_thickness)
    
    # Bottom-right corner
    cv2.line(image, (x2, y2), (x2 - corner_length, y2), box_color, accent_thickness)
    cv2.line(image, (x2, y2), (x2, y2 - corner_length), box_color, accent_thickness)
    
    # Prepare label text with confidence
    confidence_percent = int(confidence * 100)
    label_text = f"{label.replace('_', ' ')} {confidence_percent}%"
    
    # Font settings - adaptive to image size
    font = cv2.FONT_HERSHEY_SIMPLEX
    base_font_scale = (img_width + img_height) / 2000
    font_scale = max(0.5, min(1.0, base_font_scale))
    font_thickness = max(1, int(font_scale * 2))
    
    # Get text dimensions
    (text_width, text_height), baseline = cv2.getTextSize(
        label_text, font, font_scale, font_thickness
    )
    
    # Calculate label rectangle dimensions with padding
    padding_x, padding_y = 10, 6
    label_width = text_width + (padding_x * 2)
    label_height = text_height + (padding_y * 2)
    
    # Position label rectangle (above the bounding box)
    label_x1 = x1
    label_y1 = max(y1 - label_height - 5, 0)
    label_x2 = min(x1 + label_width, img_width)
    label_y2 = y1
    
    # If label goes outside image bounds, position it inside the bbox
    if label_y1 < 0:
        label_y1 = y1 + 5
        label_y2 = y1 + label_height + 5
    
    # Create filled rectangle background for label
    overlay = image.copy()
    cv2.rectangle(overlay, (label_x1, label_y1), (label_x2, label_y2), box_color, -1)
    cv2.addWeighted(overlay, 0.8, image, 0.2, 0, image)
    
    # Draw label rectangle border
    cv2.rectangle(image, (label_x1, label_y1), (label_x2, label_y2), box_color, 2)
    
    # Calculate text position (centered in rectangle)
    text_x = label_x1 + padding_x
    text_y = label_y1 + padding_y + text_height
    
    # Draw text shadow for better readability
    cv2.putText(image, label_text, 
                (text_x + 1, text_y + 1), 
                font, font_scale, (0, 0, 0), font_thickness + 1)
    
    # Draw main text in white
    cv2.putText(image, label_text, (text_x, text_y), 
                font, font_scale, (255, 255, 255), font_thickness)
    
    # Add confidence indicator bar
    confidence_bar_height = max(3, thickness)
    confidence_bar_width = int((x2 - x1) * confidence)
    
    # Color code the confidence bar
    if confidence > 0.8:
        conf_color = (0, 255, 0)      # Green for high confidence
    elif confidence > 0.6:
        conf_color = (0, 255, 255)    # Yellow for medium confidence
    else:
        conf_color = (0, 0, 255)      # Red for low confidence
    
    # Draw confidence bar
    cv2.rectangle(image, (x1, y2 - confidence_bar_height), 
                  (x1 + confidence_bar_width, y2), conf_color, -1)

def gen_frames():
    """Generate frames for live YOLO detection"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error('No camera found')
        return
        
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        with torch.no_grad():
            results = yolo_model.predict(source=frame, conf=0.3)[0]
            
            if results.boxes is not None:
                for b in results.boxes:
                    bbox_coords = b.xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = bbox_coords.tolist()
                    
                    cls = int(b.cls[0].cpu().numpy())
                    label = YOLO_LABELS[cls] if cls < len(YOLO_LABELS) else 'Unknown'
                    conf = float(b.conf[0].cpu().numpy())
                    
                    draw_professional_bbox(frame, x1, y1, x2, y2, label, conf)
        
        ret, buf = cv2.imencode('.jpg', frame)
        if not ret: 
            break
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
    cap.release()

@app.template_filter('humanize')
def humanize_time(dt):
    now = datetime.now()
    diff = now - dt
    
    if diff.days > 0:
        return f"{diff.days} days ago"
    elif diff.seconds > 3600:
        return f"{diff.seconds // 3600} hours ago"
    elif diff.seconds > 60:
        return f"{diff.seconds // 60} minutes ago"
    else:
        return "Just now"

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = generate_password_hash(request.form['password'])

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE email = %s', (email,))
        if cursor.fetchone():
            flash('Email already registered. Please log in.', 'warning')
        else:
            cursor.execute('INSERT INTO users (username, email, password) VALUES (%s, %s, %s)',
                           (username, email, password))
            conn.commit()
            flash('Signup successful! Please login.', 'success')
        cursor.close()
        conn.close()
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT * FROM users WHERE username = %s', (username,))
        user = cursor.fetchone()
        cursor.close()
        conn.close()

        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('upload'))
        else:
            flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('login'))

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user_id' not in session:
        flash('Please login to continue.', 'danger')
        return redirect(url_for('login'))

    if request.method == 'POST':
        file = request.files.get('image')

        if not file or file.filename == '':
            flash('No image selected.', 'danger')
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        try:
            file.save(filepath)
            img = load_img(filepath, target_size=(256, 256))
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            predictions = model.predict(img_array)
            predicted_class = np.argmax(predictions[0])
            label = class_labels[predicted_class]
            probability = float(predictions[0][predicted_class]) * 100
            formatted_prob = f"{probability:.2f}"

            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                'INSERT INTO predictions (user_id, filename, prediction, probability) VALUES (%s, %s, %s, %s)',
                (session['user_id'], filename, label, formatted_prob)
            )
            conn.commit()
            cursor.close()
            conn.close()

            result = {
                'filename': filename,
                'label': label,
                'probability': formatted_prob,
                'cause': fruit_info[label]['cause'],
                'treatment': fruit_info[label]['treatment']
            }
            return render_template('result.html', result=result)

        except Exception as e:
            flash('Prediction failed. Please try again.', 'danger')
            app.logger.error(f"Upload error: {e}")
            return redirect(request.url)

    return render_template('upload.html')

# YOLO Live Detection Routes
@app.route('/live_detection')
def live_detection():
    if 'user_id' not in session:
        flash('Please login to continue.', 'danger')
        return redirect(url_for('login'))
    return render_template('live_detection.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/admin', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username == 'admin' and password == 'admin':
            session['admin_logged_in'] = True
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Invalid admin credentials', 'danger')
    return render_template('admin_login.html')

@app.route('/admin/dashboard')
def admin_dashboard():
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))
    
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    
    # Get total users
    cursor.execute('SELECT COUNT(*) as total_users FROM users')
    total_users = cursor.fetchone()['total_users']
    
    # Get today's predictions
    cursor.execute('SELECT COUNT(*) as today_predictions FROM predictions WHERE DATE(created_at) = CURDATE()')
    today_predictions = cursor.fetchone()['today_predictions']
    
    # Get yesterday's predictions for comparison
    cursor.execute('SELECT COUNT(*) as yesterday_predictions FROM predictions WHERE DATE(created_at) = DATE_SUB(CURDATE(), INTERVAL 1 DAY)')
    yesterday_predictions = cursor.fetchone()['yesterday_predictions']
    prediction_diff = today_predictions - yesterday_predictions
    
    # Get quality distribution
    cursor.execute('''
        SELECT 
            SUM(CASE WHEN prediction LIKE '%Good' THEN 1 ELSE 0 END) as good,
            SUM(CASE WHEN prediction LIKE '%Bad' THEN 1 ELSE 0 END) as bad,
            SUM(CASE WHEN prediction LIKE '%mixed' THEN 1 ELSE 0 END) as mixed,
            COUNT(*) as total
        FROM predictions
    ''')
    quality_stats = cursor.fetchone()
    
    # Calculate percentages
    if quality_stats['total'] > 0:
        good_pct = round((quality_stats['good'] / quality_stats['total']) * 100)
        bad_pct = round((quality_stats['bad'] / quality_stats['total']) * 100)
        mixed_pct = round((quality_stats['mixed'] / quality_stats['total']) * 100)
    else:
        good_pct = bad_pct = mixed_pct = 0
    
    # Get recent activities
    cursor.execute('''
        SELECT 
            u.username,
            p.prediction,
            p.created_at
        FROM predictions p
        JOIN users u ON p.user_id = u.id
        ORDER BY p.created_at DESC
        LIMIT 5
    ''')
    recent_activities = []
    for row in cursor.fetchall():
        recent_activities.append({
            'activity': f"User {row['username']} predicted {row['prediction']}",
            'timestamp': row['created_at']
        })
    
    cursor.close()
    conn.close()
    
    return render_template('admin_dashboard.html',
                         total_users=total_users,
                         today_predictions=today_predictions,
                         prediction_diff=prediction_diff,
                         bad_quality_pct=bad_pct,
                         quality_stats={
                             'good': good_pct,
                             'bad': bad_pct,
                             'mixed': mixed_pct
                         },
                         recent_activities=recent_activities)

@app.route('/admin/user-details')
def user_details():
    if not session.get('admin_logged_in'):
        return redirect(url_for('admin_login'))

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute('''
        SELECT u.id, u.username, u.email,
               p.id AS prediction_id, p.filename, p.prediction, p.probability, p.created_at
        FROM users u
        LEFT JOIN predictions p ON u.id = p.user_id
        ORDER BY u.username, p.created_at DESC
    ''')

    users = {}
    for row in cursor.fetchall():
        user_id = row['id']
        if user_id not in users:
            users[user_id] = {
                'id': user_id,
                'username': row['username'],
                'email': row['email'],
                'predictions': []
            }
        if row['prediction_id']:
            users[user_id]['predictions'].append({
                'filename': row['filename'],
                'prediction': row['prediction'],
                'probability': row['probability'],
                'created_at': row['created_at']
            })

    cursor.close()
    conn.close()
    return render_template('user_details.html', users=users.values())

@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_logged_in', None)
    flash('Admin logged out.', 'info')
    return redirect(url_for('admin_login'))

@app.route('/analysis')
def analysis():
    if 'user_id' not in session:
        flash('Please login to continue.', 'danger')
        return redirect(url_for('login'))
    return render_template('analysis.html')


if __name__ == '__main__':
    app.run(debug=True)
