from flask import Flask, request, jsonify

# Initialize the Flask application
app = Flask(__name__)

@app.route('/')
def index():
    return "Proctoring Server is running!"

@app.route('/log_data', methods=['POST'])
def log_data():
    """
    This endpoint will receive proctoring data from the client.
    For now, it just prints the received data.
    """
    data = request.json
    print(f"Received data: {data}")
    return jsonify({"status": "success", "message": "Data received"}), 200

if __name__ == '__main__':
    # Running on 0.0.0.0 makes it accessible from other devices on the same network
    app.run(host='0.0.0.0', port=5000, debug=True)