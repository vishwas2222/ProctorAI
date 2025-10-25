from flask import Flask, request, jsonify
from flask_cors import CORS 
import sqlite3            
import json               

# =====================================
# 🔹 App Initialization
# =====================================
app = Flask(__name__)
CORS(app) # ✨ Enable CORS for all routes

DATABASE_FILE = 'proctoring_data.db'

# =====================================
# 🔹 Database Setup
# =====================================

def init_db():
    """
    Initializes the database and creates the 'events' table if it doesn't exist.
    """
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        cursor = conn.cursor()
        print("Successfully Connected to SQLite")
        
        # Create table with columns for ID, student ID, timestamp, alerts, and metrics
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            alerts TEXT,
            metrics TEXT
        );
        """)
        conn.commit()
        print("SQLite 'events' table created or already exists.")
        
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
    return "Proctoring Server is running and connected to the database!"

@app.route('/log_data', methods=['POST'])
def log_data():
    """
    Receives proctoring data and inserts it into the SQLite database.
    """
    data = request.json
    print(f"Received data: {data}") # Keep this for debugging

    try:
        # Extract data from the payload
        student_id = data.get('student_id')
        timestamp = data.get('timestamp')
        
        # Convert lists and dicts to JSON strings for database storage
        alerts_json = json.dumps(data.get('alerts', []))
        metrics_json = json.dumps(data.get('metrics', {}))

        # Connect to the database and insert the new record
        conn = sqlite3.connect(DATABASE_FILE)
        cursor = conn.cursor()
        
        sql = "INSERT INTO events (student_id, timestamp, alerts, metrics) VALUES (?, ?, ?, ?)"
        cursor.execute(sql, (student_id, timestamp, alerts_json, metrics_json))
        
        conn.commit()
        
        return jsonify({"status": "success", "message": "Data logged to database"}), 200

    except sqlite3.Error as e:
        print(f"Database error: {e}")
        return jsonify({"status": "error", "message": "Failed to write to database"}), 500
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return jsonify({"status": "error", "message": "An internal error occurred"}), 500
    finally:
        if conn:
            conn.close()

@app.route('/get_latest_data', methods=['GET'])
def get_latest_data():
    """
    Retrieves the last 50 proctoring events from the database.
    """
    conn = None
    try:
        conn = sqlite3.connect(DATABASE_FILE)
        # This makes the cursor return rows that can be accessed by column name
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Fetch the most recent 50 records
        cursor.execute("SELECT * FROM events ORDER BY timestamp DESC LIMIT 50")
        rows = cursor.fetchall()
        
        # Convert the row objects to a list of dictionaries
        data = [dict(row) for row in rows]
        
        return jsonify(data)

    except sqlite3.Error as e:
        print(f"Database error: {e}")
        return jsonify({"status": "error", "message": "Failed to read from database"}), 500
    finally:
        if conn:
            conn.close()


if __name__ == '__main__':
    init_db()
    app.run(host='0.0.0.0', port=5000, debug=True)