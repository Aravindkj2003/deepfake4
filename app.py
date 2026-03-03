"""
Flask backend for deepfake audio detection web app
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
import librosa
import torchaudio
import torchaudio.transforms as T
from pathlib import Path
import os
from datetime import datetime
from werkzeug.utils import secure_filename

# Import model classes
from train import ResNetClassifier, CONFIG

# Get the directory where this script is located
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / 'static'

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg'}
MAX_FILE_SIZE = 50 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Load model
print("Loading deepfake detector model...")
detector_model = ResNetClassifier(pretrained=True, num_classes=2, freeze_backbone=True)

best_model_path = Path('outputs/best_model.pt')
if best_model_path.exists():
    detector_model.load_state_dict(torch.load(best_model_path, map_location=CONFIG['device']))
    print(f"✓ Loaded best model from {best_model_path}")
else:
    print("⚠️ Warning: best_model.pt not found.")

detector_model.to(CONFIG['device'])
detector_model.eval()

# Transforms
mel_transform = T.MelSpectrogram(
    sample_rate=CONFIG['sample_rate'],
    n_mels=CONFIG['n_mels'],
    n_fft=CONFIG['n_fft'],
    hop_length=CONFIG['hop_length'],
    f_min=CONFIG['f_min'],
    f_max=CONFIG['f_max'],
)
amplitude_to_db = T.AmplitudeToDB()


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_audio(filepath):
    try:
        audio, sr = librosa.load(filepath, sr=CONFIG['sample_rate'])
        max_samples = int(CONFIG['max_duration'] * CONFIG['sample_rate'])
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        else:
            audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
        return audio.astype(np.float32), True
    except Exception as e:
        print(f"Error loading audio: {str(e)}")
        return None, False


def audio_to_spectrogram(audio):
    try:
        audio_tensor = torch.FloatTensor(audio).unsqueeze(0)
        mel_spec = mel_transform(audio_tensor)
        db_mel_spec = amplitude_to_db(mel_spec)
        mean = db_mel_spec.mean()
        std = db_mel_spec.std()
        if std != 0:
            db_mel_spec = (db_mel_spec - mean) / std
        db_mel_spec = db_mel_spec.squeeze(0)
        db_mel_spec = db_mel_spec.unsqueeze(0)
        db_mel_spec = db_mel_spec.repeat(3, 1, 1)
        return db_mel_spec
    except Exception as e:
        print(f"Error converting to spectrogram: {str(e)}")
        return None


def predict_audio(audio_path):
    try:
        audio, success = load_audio(audio_path)
        if not success or audio is None:
            return None, "Failed to load audio file"
        
        spectrogram = audio_to_spectrogram(audio)
        if spectrogram is None:
            return None, "Failed to process audio"
        
        with torch.no_grad():
            spec_tensor = spectrogram.unsqueeze(0).to(CONFIG['device'])
            outputs = detector_model(spec_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            real_score = probabilities[0, 0].item()
            fake_score = probabilities[0, 1].item()
            prediction = torch.argmax(outputs, dim=1).item()
        
        is_fake = prediction == 1
        confidence = float(max(real_score, fake_score))
        label = "FAKE" if is_fake else "REAL"
        
        return {
            'is_fake': is_fake,
            'label': label,
            'confidence': confidence,
            'real_score': real_score,
            'fake_score': fake_score,
        }, None
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return None, f"Error during prediction: {str(e)}"


@app.route('/')
def index():
    """Serve index.html from root directory"""
    try:
        html_path = BASE_DIR / 'index.html'
        if html_path.exists():
            html_content = html_path.read_text(encoding='utf-8')
            return html_content, 200, {'Content-Type': 'text/html; charset=utf-8'}
        else:
            return '<h1>index.html not found</h1>', 404
    except Exception as e:
        return f'<h1>Error: {str(e)}</h1>', 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model': 'ResNet50',
        'device': CONFIG['device'],
        'model_loaded': best_model_path.exists()
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        file = request.files['audio']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': f'Allowed formats: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
        
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{timestamp}_{filename}")
        file.save(filepath)
        
        result, error = predict_audio(filepath)
        
        if error:
            return jsonify({'error': error}), 500
        
        return jsonify({
            'success': True,
            'filename': filename,
            'prediction': result,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    try:
        if 'audios' not in request.files:
            return jsonify({'error': 'No audio files provided'}), 400
        
        files = request.files.getlist('audios')
        results = []
        
        for file in files:
            if file.filename == '' or not allowed_file(file.filename):
                continue
            
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{timestamp}_{filename}")
            file.save(filepath)
            
            result, error = predict_audio(filepath)
            if not error:
                results.append({'filename': filename, 'prediction': result})
        
        return jsonify({
            'success': True,
            'count': len(results),
            'results': results,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Deepfake Audio Detection API")
    print("="*60)
    print(f"Device: {CONFIG['device']}")
    print(f"Model: ResNet50 (Fine-tuned)")
    print(f"Validation Accuracy: 93.61%")
    print("="*60)
    print("\n✓ Open http://localhost:5000 in your browser\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)
