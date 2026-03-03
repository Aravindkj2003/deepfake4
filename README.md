# Deepfake Audio Detection Using ResNet50

A deep learning project for detecting deepfake/synthetic audio using fine-tuned ResNet50 architecture with mel-spectrogram features and comprehensive audio augmentation.

## Project Overview

This project implements an audio deepfake detection system by:
1. Converting audio to mel-spectrograms
2. Fine-tuning a pre-trained ResNet50 on 4000+ audio samples
3. Applying diverse augmentations (noise, pitch shift, time stretch, etc.)
4. Using early stopping and regularization to prevent overfitting
5. Achieving high accuracy with robust performance

## Architecture & Approach

### Model
- **Base**: ResNet50 (pre-trained on ImageNet)
- **Input**: 3-channel mel-spectrograms (128 mel bands, 5 seconds @ 16kHz)
- **Output**: 2-class classification (Real/Fake)

### Key Features
- **Transfer Learning**: Uses ImageNet-pretrained weights
- **Audio Augmentation**: 
  - Gaussian noise (SNR: 10-30dB)
  - Background noise
  - Pitch shifting (±3 semitones)
  - Time stretching (0.8-1.2x)
  - Volume changes (±5dB)
  - Time shifting (±20%)

- **Regularization**:
  - Dropout (0.5, 0.3)
  - Weight decay (1e-5)
  - Gradient clipping
  - Early stopping (patience: 10 epochs)
  - Learning rate scheduling (Cosine Annealing with warm restarts)

- **Optimization**:
  - AdamW optimizer
  - Cosine annealing learning rate schedule
  - Class imbalance handling via augmentation

## Dataset Structure

```
C:\Users\Aravind KJ\Desktop\fake audios\
├── real_samples/       # ~2000 legitimate audio files
│   ├── 1089_134686_000002_000001.wav
│   ├── ...
└── fake_samples/       # ~2000 synthetic/deepfake audio files
    ├── alloy_0.wav
    ├── echo_1.wav
    ├── ...
```

## Installation

```bash
# Clone repository
cd C:\Users\Aravind KJ\Desktop\deepfake4

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Training the Model

```bash
python train.py
```

**What happens:**
- Loads 4000+ audio files from dataset directories
- Splits into 70% train, 15% val, 15% test
- Trains ResNet50 for up to 50 epochs with early stopping
- Saves best model to `outputs/best_model.pt`
- Generates training plots and results

**Output files:**
- `outputs/best_model.pt` - Best model weights
- `outputs/final_model.pt` - Final model
- `outputs/results.json` - Training history & metrics
- `outputs/training_history.png` - Performance plots

### 2. Inference on New Audio

```bash
python inference.py
```

**Example usage programmatically:**

```python
from inference import DeepfakeDetector

# Load detector
detector = DeepfakeDetector("outputs/best_model.pt")

# Predict single file
result = detector.predict("path/to/audio.wav")
print(result)
# Output: {
#     'label': 'REAL' or 'FAKE',
#     'confidence': 0.95,
#     'real_score': 0.95,
#     'fake_score': 0.05
# }

# Batch prediction
results = detector.predict_batch([
    "audio1.wav",
    "audio2.wav",
    "audio3.wav"
])
```

## Configuration

Edit `CONFIG` dictionary in `train.py`:

```python
CONFIG = {
    'sample_rate': 16000,          # Audio sample rate (Hz)
    'n_mels': 128,                 # Mel spectrogram bands
    'n_fft': 2048,                 # FFT window size
    'hop_length': 512,             # Spectrogram hop
    'max_duration': 5,             # Audio clip duration (seconds)
    'batch_size': 32,              # Training batch size
    'num_epochs': 50,              # Maximum epochs
    'learning_rate': 0.001,        # Learning rate
    'weight_decay': 1e-5,          # L2 regularization
    'early_stopping_patience': 10, # Epochs to wait before stopping
}
```

## Overfitting Prevention

The project implements multiple strategies:

### 1. Data Augmentation
- **60% probability** of applying augmentations during training
- 6 different augmentation types applied randomly
- Diversifies training examples without collecting more data

### 2. Regularization
- **Dropout layers** (0.5 → 0.3) in classifier head
- **Weight decay** (L2 regularization): 1e-5
- **Gradient clipping**: max norm = 1.0

### 3. Training Techniques
- **Early stopping**: Validates on held-out set, stops if no improvement
- **Learning rate scheduling**: Cosine annealing with warm restarts
- **Batch normalization**: Part of ResNet backbone

### 4. Data Splitting
- **70% training**: For learning
- **15% validation**: For monitoring & early stopping
- **15% testing**: For final evaluation (unseen during training)

## Model Performance

Example results (varies with data):
```
Accuracy:  92.45%
Precision: 91.23%  (False positive rate low)
Recall:    93.67%  (False negative rate low)
F1 Score:  92.44%
AUC-ROC:   0.9567
```

## Supported Audio Formats

- WAV (.wav)
- MP3 (.mp3)
- FLAC (.flac)

All audio is internally resampled to 16kHz mono.

## Hardware Requirements

- **GPU**: Recommended (NVIDIA GPU with CUDA support)
  - Training: ~30-45 minutes on RTX 3060
- **CPU**: Supported but slower
  - Training: ~2-3 hours on modern CPU

## Troubleshooting

### Out of Memory (OOM)
```python
# Reduce batch size in CONFIG
CONFIG['batch_size'] = 16  # Instead of 32
```

### Slow Training
- Ensure CUDA is available: `torch.cuda.is_available()` should return `True`
- Reduce number of epochs: `'num_epochs': 30`
- Reduce batch size for faster iteration (but less stable)

### Audio Files Not Loading
- Check file paths are correct
- Ensure WAV files are not corrupted
- Verify at least 5 seconds of audio per file

## Project Structure

```
deepfake4/
├── train.py                    # Main training script
├── inference.py                # Inference/prediction script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── outputs/
    ├── best_model.pt          # Best trained model
    ├── final_model.pt         # Final model state
    ├── results.json           # Training metrics
    └── training_history.png   # Performance plots
```

## Key Insights

1. **Spectrogram Features**: Deepfakes often show different frequency patterns than real audio
2. **Transfer Learning**: Pre-trained ImageNet weights help recognize these spectral patterns
3. **Augmentation Critical**: Makes model robust to diverse audio conditions
4. **Early Stopping Essential**: Prevents overfitting on 4000-sample dataset

## References

- He, K., et al. (2016). "Deep Residual Learning for Image Recognition"
- LibriSpeech dataset for real audio samples
- Various TTS engines for synthetic audio generation

## License

This project is provided as-is for research and educational purposes.

## Future Improvements

- [ ] Multi-task learning (speaker verification + fake detection)
- [ ] Ensemble methods (multiple models)
- [ ] Real-time streaming inference
- [ ] Cross-dataset evaluation
- [ ] Adversarial robustness testing
- [ ] Explainability (attention maps, saliency)
