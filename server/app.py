from flask import Flask, request, jsonify, send_file # ✨ New import
from flask_cors import CORS
import sqlite3
import json
from report_generator import generate_report # ✨ New import
import os # ✨ New import

# =====================================
# 🔹 App Initialization
# =====================================
app = Flask(__name__)
CORS(app)

DATABASE_FILE = 'proctoring_data.db'

# =====================================
# 🔹 Scoring Logic
# =====================================
ALERT_WEIGHTS = {
    # Critical Alerts (High Impact)
    "Multiple faces detected!": 25,
    "CELL PHONE detected!": 20,
    # Major Alerts (Medium Impact)
    "Distraction: Looking away while talking": 10,
    "No person detected!": 15,
    # Minor Alerts (Low Impact)
    "Someone is talking!": 5,
    "Suspicious micro gesture detected!": 5,
    "Hand on mouse/keyboard detected!": 2,
}

def calculate_integrity_score(alerts):
    """Calculates a score from 100 based on the weights of triggered alerts."""
    score = 100
    if not alerts:
        return score
    
    # Use a set to count each unique alert type only once per event
    unique_alerts = set(alerts)
    for alert in unique_alerts:
        # We look for substrings to catch variations like "CELL PHONE detected!"
        for key, weight in ALERT_WEIGHTS.items():
            if key in alert:
                score -= weight
                break # Move to the next alert once a match is found
    
    # The score cannot go below zero
    return max(0, score)

# =====================================
# 🔹 Database Setup
# =====================================
def init_db():
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        cursor = conn.cursor()
        print("Successfully Connected to SQLite")
        # We store the emotion inside the 'metrics' JSON blob
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            alerts TEXT,
            metrics TEXT,
            integrity_score REAL
        );
        """)
        conn.commit()
        print("SQLite 'events' table is ready.")
    except sqlite3.Error as error:
        print("Error while creating a sqlite table", error)
    finally:
        if conn:
            conn.close()

# =====================================
# 🔹 API Endpoints
# =====================================
@app.route('/')
def index():
    return "Proctoring Server is running and calculating scores!"

@app.route('/log_data', methods=['POST'])
def log_data():
    data = request.json
    conn = None
    try:
        student_id = data.get('student_id')
        timestamp = data.get('timestamp')
        alerts = data.get('alerts', [])
        
        # Calculate and add the score
        score = calculate_integrity_score(alerts)
        
        # The new emotion data is already inside data.get('metrics', {})
        alerts_json = json.dumps(alerts)
        metrics_json = json.dumps(data.get('metrics', {}))

        conn = sqlite3.connect(DATABASE_FILE)
        cursor = conn.cursor()
        # Insert the new score into the database
        sql = "INSERT INTO events (student_id, timestamp, alerts, metrics, integrity_score) VALUES (?, ?, ?, ?, ?)"
        cursor.execute(sql, (student_id, timestamp, alerts_json, metrics_json, score))
        conn.commit()
        
        return jsonify({"status": "success", "message": "Data and score logged"}), 200

    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"status": "error", "message": "An internal error occurred"}), 500
    finally:
        if conn:
            conn.close()

@app.route('/get_latest_data', methods=['GET'])
def get_latest_data():
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM events ORDER BY timestamp DESC LIMIT 500")
        rows = cursor.fetchall()
        data = [dict(row) for row in rows]
        return jsonify(data)
    except Exception as e:
        print(f"Database error: {e}")
        return jsonify([]), 500
    finally:
        if conn:
            conn.close()

# ✨ NEW ENDPOINT
@app.route('/generate_report/<student_id>', methods=['GET'])
def download_report(student_id):
    """Generates a PDF report and serves it for download."""
    # Define a temporary file path for the report
    report_path = f"temp_report_{student_id}.pdf"
    
    # Generate the PDF
    generated_file = generate_report(student_id, report_path)
    
    if generated_file:
        # Serve the file for download and then delete it
        response = send_file(generated_file, as_attachment=True)
        # os.remove(generated_file) # Temporarily disable auto-delete for debugging
        return response
    else:
        return "Could not generate report: No data for student.", 404

# =====================================
# 🔹 Main Execution
# =====================================
if __name__ == '__main__':
    init_db()
    app.run(host='0.0.0.0', port=5000, debug=True)
