from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import sqlite3
import json
import os
from report_generator import generate_report

app = Flask(__name__)
CORS(app)
DATABASE_FILE = 'proctoring_data.db'
# (ALERT_WEIGHTS and calculate_integrity_score function remain the same)
ALERT_WEIGHTS = {"Multiple faces detected!": 25, "CELL PHONE detected!": 20, "Distraction: Looking away while talking": 10, "No person detected!": 15, "Someone is talking!": 5, "Suspicious micro gesture detected!": 5, "Hand on mouse/keyboard detected!": 2}
def calculate_integrity_score(alerts):
    score = 100
    if not alerts: return score
    for alert in set(alerts):
        for key, weight in ALERT_WEIGHTS.items():
            if key in alert: score -= weight; break
    return max(0, score)

def init_db():
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    # ✨ Add 'session_id' column
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        session_id TEXT NOT NULL, 
        timestamp TEXT NOT NULL,
        alerts TEXT,
        metrics TEXT,
        integrity_score REAL
    );
    """)
    conn.commit()
    conn.close()
    print("SQLite database is ready with 'session_id' column.")

@app.route('/log_data', methods=['POST'])
def log_data():
    data = request.json
    # ✨ Get session_id from payload
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({"status": "error", "message": "session_id is required"}), 400
    
    # (The rest of the logic is the same, just add session_id to the INSERT statement)
    student_id = data.get('student_id')
    timestamp = data.get('timestamp')
    alerts = data.get('alerts', [])
    score = calculate_integrity_score(alerts)
    alerts_json = json.dumps(alerts)
    metrics_json = json.dumps(data.get('metrics', {}))

    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    sql = "INSERT INTO events (student_id, session_id, timestamp, alerts, metrics, integrity_score) VALUES (?, ?, ?, ?, ?, ?)"
    cursor.execute(sql, (student_id, session_id, timestamp, alerts_json, metrics_json, score))
    conn.commit()
    conn.close()
    return jsonify({"status": "success", "message": "Data logged"}), 200

# ✨ NEW ENDPOINT to get all sessions for a student
@app.route('/get_sessions/<student_id>', methods=['GET'])
def get_sessions(student_id):
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT session_id FROM events WHERE student_id = ? ORDER BY session_id DESC", (student_id,))
    sessions = [row[0] for row in cursor.fetchall()]
    conn.close()
    return jsonify(sessions)

# ✨ MODIFIED ENDPOINT to filter data by session
@app.route('/get_data/<student_id>/<session_id>', methods=['GET'])
def get_data(student_id, session_id):
    conn = sqlite3.connect(DATABASE_FILE)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM events WHERE student_id = ? AND session_id = ? ORDER BY timestamp DESC", (student_id, session_id))
    rows = cursor.fetchall()
    data = [dict(row) for row in rows]
    conn.close()
    return jsonify(data)

# ✨ MODIFIED to accept session_id in the URL
@app.route('/generate_report/<student_id>/<session_id>', methods=['GET'])
def download_report(student_id, session_id):
    """Generates a PDF report for a specific session and serves it."""
    report_path = f"temp_report_{student_id}_{session_id}.pdf"
    
    # ✨ Pass the session_id to the generator
    generated_file = generate_report(student_id, session_id, report_path)
    
    if generated_file:
        return send_file(generated_file, as_attachment=True, download_name=f"Report_{student_id}_{session_id}.pdf")
    else:
        return "Could not generate report: No data for this session.", 404

if __name__ == '__main__':
    init_db()
    app.run(host='0.0.0.0', port=5000, debug=True)
