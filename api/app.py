# File: api/app.py
"""
Flask Web Application for Multi-Modal Misinformation Detection.
Features:
- File Upload (Text, Image, Video, Audio)
- Prediction with Confidence & Category Breakdown
- Attention Heatmap & Probability Visualizations
- Real-time Inference Latency Counter
- RESTful API Endpoints (/api/predict, /api/health)
"""

import os
import time
import json
import numpy as np
from flask import Flask, render_template, request, jsonify

from api.predict import predict_sample

app = Flask(__name__, template_folder="../templates", static_folder="../static")
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/")
def index():
    """Render modern web UI dashboard."""
    return render_template("index.html")

@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check API endpoint."""
    return jsonify({"status": "healthy", "service": "Multimodal Misinformation Detection System"})

@app.route("/api/predict", methods=["POST"])
def predict_endpoint():
    """
    Inference Endpoint accepting form-data or JSON with text, image, video, audio.
    """
    start_time = time.time()
    text = request.form.get("text", "")
    
    image_file = request.files.get("image")
    video_file = request.files.get("video")
    audio_file = request.files.get("audio")

    img_path, vid_path, aud_path = None, None, None

    if image_file and image_file.filename != "":
        img_path = os.path.join(app.config["UPLOAD_FOLDER"], image_file.filename)
        image_file.save(img_path)

    if video_file and video_file.filename != "":
        vid_path = os.path.join(app.config["UPLOAD_FOLDER"], video_file.filename)
        video_file.save(vid_path)

    if audio_file and audio_file.filename != "":
        aud_path = os.path.join(app.config["UPLOAD_FOLDER"], audio_file.filename)
        audio_file.save(aud_path)

    res = predict_sample(
        text=text,
        image_path=img_path,
        video_path=vid_path,
        audio_path=aud_path
    )

    return jsonify(res)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    print(f"🚀 Starting Multi-Modal Misinformation Flask Web App on port {args.port}...")
    app.run(host="0.0.0.0", port=args.port, debug=True)
