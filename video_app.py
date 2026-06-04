from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import tempfile
import uuid
from werkzeug.utils import secure_filename

from deepfake_detector import detect_deepfake

app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = tempfile.mkdtemp()
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}

# Global variables
video_detector = None

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def init_detector():
    """Initialize the video detection system"""
    global video_detector
    if video_detector is None:
        video_detector = VideoDetectionSystem(
            model_path='trained_video_model.pth' if os.path.exists('trained_video_model.pth') else None
        )
    return video_detector

# Global variables
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def home():
    """Serve the home page"""
    return render_template('video_index.html')

@app.route('/predict_video', methods=['POST'])
def predict_video():
    """Video deepfake detection endpoint"""
    try:
        # Check if video file is present
        if 'video' not in request.files:
            return jsonify({
                'error': 'No video file provided'
            }), 400
        
        video_file = request.files['video']
        
        if video_file.filename == '':
            return jsonify({
                'error': 'No video file selected'
            }), 400
        
        if not allowed_file(video_file.filename):
            return jsonify({
                'error': f'File type not allowed. Allowed types: {", ".join(app.config["ALLOWED_EXTENSIONS"])}'
            }), 400
        
        # Save uploaded video temporarily
        filename = secure_filename(video_file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        video_file.save(video_path)
        
        try:
            # Make prediction using improved detector
            result = detect_deepfake(video_path)
            
            # Add metadata
            result.update({
                'filename': filename,
                'file_size': os.path.getsize(video_path),
                'model_type': 'Advanced Deepfake Detection',
                'detection_methods': [
                    'Facial Inconsistency Analysis',
                    'Blink Pattern Detection',
                    'Compression Artifact Analysis',
                    'Temporal Consistency Check',
                    'Facial Feature Analysis'
                ]
            })
            
            return jsonify(result)
            
        finally:
            # Clean up temporary file
            try:
                os.remove(video_path)
            except:
                pass
    
    except Exception as e:
        return jsonify({
            'error': f'Video analysis failed: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_type': 'Advanced Deepfake Detection',
        'supported_formats': list(app.config['ALLOWED_EXTENSIONS']),
        'max_file_size': '100MB'
    })

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        'model_type': 'Advanced Deepfake Detection',
        'architecture': 'Multi-method Analysis',
        'detection_methods': [
            'Facial Inconsistency Analysis',
            'Blink Pattern Detection', 
            'Compression Artifact Analysis',
            'Temporal Consistency Check',
            'Facial Feature Analysis'
        ],
        'input_formats': list(app.config['ALLOWED_EXTENSIONS']),
        'max_file_size': '100MB',
        'output': 'Binary classification (Real/Fake)',
        'confidence_threshold': 0.5
    })

@app.route('/supported_formats', methods=['GET'])
def supported_formats():
    """Get supported video formats"""
    return jsonify({
        'formats': [
            {'extension': 'mp4', 'description': 'MPEG-4 Video'},
            {'extension': 'avi', 'description': 'Audio Video Interleave'},
            {'extension': 'mov', 'description': 'QuickTime Movie'},
            {'extension': 'mkv', 'description': 'Matroska Video'},
            {'extension': 'wmv', 'description': 'Windows Media Video'},
            {'extension': 'flv', 'description': 'Flash Video'},
            {'extension': 'webm', 'description': 'WebM Video'}
        ],
        'max_file_size': '100MB',
        'recommended_formats': ['mp4', 'mov', 'avi']
    })

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({
        'error': 'File too large. Maximum size is 100MB.'
    }), 413

if __name__ == '__main__':
    # Create upload directory
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    print("Advanced Deepfake Detection System")
    print("=" * 40)
    print("Starting Flask server...")
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"Max file size: {app.config['MAX_CONTENT_LENGTH'] / (1024*1024):.0f}MB")
    
    app.run(debug=True, host='0.0.0.0', port=5001)
