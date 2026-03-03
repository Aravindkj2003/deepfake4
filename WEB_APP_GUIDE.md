# 🌐 Web App Setup Guide

This guide explains how to run the Deepfake Audio Detector web application with a Flask backend and React frontend.

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- Trained model file: `outputs/best_model.pt`

### Installation

1. **Install/Update Flask dependencies:**
```bash
pip install -r requirements.txt
```

This installs:
- `flask>=2.0.0` - Web server
- `flask-cors>=3.0.10` - Cross-origin requests
- All ML dependencies (torch, librosa, etc.)

### Running the Web App

1. **Start the Flask server:**
```bash
python app.py
```

You should see:
```
============================================================
🚀 Deepfake Audio Detection API
============================================================
Device: cuda
Model: ResNet50 (Fine-tuned)
Validation Accuracy: 93.61%
============================================================

Starting Flask server on http://localhost:5000
```

2. **Open your browser:**
```
http://localhost:5000
```

3. **Upload and analyze audio:**
   - Drag & drop or click to upload audio files
   - Choose between Single Audio or Batch Processing
   - View instant predictions with confidence scores

## 📁 Project Structure

```
deepfake4/
├── app.py                      # Flask backend API
├── static/
│   └── index.html             # React frontend (all-in-one HTML)
├── static/uploads/            # Uploaded audio files (auto-created)
├── outputs/
│   ├── best_model.pt          # Trained model weights
│   ├── final_model.pt         # Final model weights
│   └── results.json           # Training metrics
├── requirements.txt           # Python dependencies
├── train.py                   # Training script
├── inference.py               # Standalone inference
├── config.py                  # Configuration
└── visualize.py               # Data visualization
```

## 🎨 Web Features

### Dark Theme UI
- Modern dark gradient background
- Cyan/blue accent colors (#00d4ff)
- Smooth animations and transitions
- Mobile-responsive design

### Single Audio Mode
- Drag & drop or click to upload
- Real-time analysis
- Confidence bar visualization
- Detailed scores display
- Result statistics

### Batch Processing
- Upload multiple files at once
- Process multiple audios in one request
- View all results together
- Efficient for testing multiple samples

## 📊 API Endpoints

### Health Check
```bash
curl http://localhost:5000/api/health
```

Response:
```json
{
  "status": "ok",
  "model": "ResNet50",
  "device": "cuda",
  "model_loaded": true
}
```

### Single Prediction
```bash
curl -X POST -F "audio=@sample.wav" http://localhost:5000/api/predict
```

Response:
```json
{
  "success": true,
  "filename": "sample.wav",
  "prediction": {
    "is_fake": false,
    "label": "REAL",
    "confidence": 0.9825,
    "real_score": 0.9825,
    "fake_score": 0.0175
  },
  "timestamp": "2026-03-03T10:30:45.123456"
}
```

### Batch Prediction
```bash
curl -X POST -F "audios=@file1.wav" -F "audios=@file2.wav" http://localhost:5000/api/batch-predict
```

## 🔒 Security & Privacy

- **Local Processing**: Audio files are processed on your machine
- **No Persistent Storage**: Uploaded files are stored temporarily in `uploads/` folder
- **GPU Acceleration**: Uses CUDA if available, falls back to CPU
- **CORS Enabled**: Can be integrated with other front-end applications

## ⚙️ Configuration

Modify `app.py` to change:

```python
UPLOAD_FOLDER = 'uploads'              # Where to save uploads
ALLOWED_EXTENSIONS = {'wav', 'mp3', ...}  # Accepted formats
MAX_FILE_SIZE = 50 * 1024 * 1024       # Max file size (50MB)
```

## 🐛 Troubleshooting

### Port Already in Use
```bash
# Run on different port
python -c "
import app
app.app.run(port=5001)
"
```

### Model Not Loading
- Ensure `outputs/best_model.pt` exists
- Run training first: `python train.py`
- Check CUDA/device status in console output

### Audio Not Uploading
- Check file format (WAV, MP3, FLAC, OGG)
- Ensure file size < 50MB
- Check browser console for errors

### Connection Refused
- Verify Flask server is running
- Check if port 5000 is accessible
- Try `http://127.0.0.1:5000` instead

## 📤 Deployment

### Production Server (Gunicorn)
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Docker
```dockerfile
FROM python:3.9
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "app.py"]
```

## 🎯 Model Performance

The web app uses the fine-tuned ResNet50 model with:
- **Validation Accuracy**: 93.61%
- **Test AUC**: 97.91%
- **Training Epochs**: 11 (of 20)
- **Frozen Backbone**: ResNet layers 1-3
- **Batch Size**: 32
- **Architecture**: ResNet50 → Custom Classifier

## 📝 Notes

- First request may be slow (model loading)
- GPU processing is 10x faster than CPU
- Larger batch sizes = faster processing but more VRAM
- Monitor `uploads/` folder and clean periodically

---

**Ready to detect deepfakes?** 🎵
Start the server and open `http://localhost:5000`
