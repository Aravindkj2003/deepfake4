import os
import torch
import numpy as np
import librosa
import torchaudio.transforms as T
from train import ResNetClassifier, CONFIG
from pathlib import Path

class DeepfakeDetector:
    """Inference class for deepfake detection"""
    
    def __init__(self, model_path, config=None):
        self.config = config or CONFIG
        self.device = torch.device('cpu')  # Use CPU for inference
        
        # Load model
        self.model = ResNetClassifier(pretrained=False, num_classes=2)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # Setup transforms
        self.mel_transform = T.MelSpectrogram(
            sample_rate=self.config['sample_rate'],
            n_mels=self.config['n_mels'],
            n_fft=self.config['n_fft'],
            hop_length=self.config['hop_length'],
            f_min=self.config['f_min'],
            f_max=self.config['f_max'],
        )
        self.amplitude_to_db = T.AmplitudeToDB()
    
    def load_audio(self, filepath):
        """Load audio file"""
        try:
            audio, sr = librosa.load(filepath, sr=self.config['sample_rate'])
            
            # Pad or trim
            max_samples = int(self.config['max_duration'] * self.config['sample_rate'])
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            else:
                audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
            
            return audio.astype(np.float32)
        except Exception as e:
            print(f"Error loading audio: {e}")
            return None
    
    def audio_to_spectrogram(self, audio):
        """Convert audio to mel spectrogram"""
        audio_tensor = torch.FloatTensor(audio).unsqueeze(0)
        mel_spec = self.mel_transform(audio_tensor)
        db_mel_spec = self.amplitude_to_db(mel_spec)
        
        # Normalize
        mean = db_mel_spec.mean()
        std = db_mel_spec.std()
        if std != 0:
            db_mel_spec = (db_mel_spec - mean) / std
        
        # Remove batch dimension and add channel dimension
        db_mel_spec = db_mel_spec.squeeze(0)  # (n_mels, time_steps)
        db_mel_spec = db_mel_spec.unsqueeze(0)  # (1, n_mels, time_steps)
        db_mel_spec = db_mel_spec.repeat(3, 1, 1)  # (3, n_mels, time_steps)
        
        return db_mel_spec
    
    def predict(self, audio_path, return_confidence=True):
        """Predict if audio is deepfake or real
        
        Returns:
            dict: {
                'is_fake': bool,
                'confidence': float (0-1),
                'real_score': float,
                'fake_score': float,
                'label': str ('REAL' or 'FAKE')
            }
        """
        # Load and preprocess
        audio = self.load_audio(audio_path)
        if audio is None:
            return {'error': 'Failed to load audio'}
        
        spectrogram = self.audio_to_spectrogram(audio)
        spectrogram = spectrogram.unsqueeze(0).to(self.device)  # Add batch dimension
        
        # Predict
        with torch.no_grad():
            outputs = self.model(spectrogram)
            probabilities = torch.softmax(outputs, dim=1)[0]
        
        real_score = probabilities[0].item()
        fake_score = probabilities[1].item()
        is_fake = fake_score > 0.5
        confidence = max(real_score, fake_score)
        
        return {
            'is_fake': is_fake,
            'confidence': confidence,
            'real_score': real_score,
            'fake_score': fake_score,
            'label': 'FAKE' if is_fake else 'REAL'
        }
    
    def predict_batch(self, audio_files):
        """Predict batch of files"""
        results = []
        for audio_file in audio_files:
            result = self.predict(audio_file)
            result['file'] = audio_file
            results.append(result)
        return results


def main():
    """Example usage"""
    
    # Path to trained model
    model_path = "outputs/best_model.pt"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first using train.py")
        return
    
    # Initialize detector
    print("Loading detector...")
    detector = DeepfakeDetector(model_path)
    
    # Example: Predict single file
    print("\nExample: Single file prediction")
    print("-" * 50)
    
    test_file = r"C:\Users\Aravind KJ\Desktop\fake audios\real_samples\1089_134686_000002_000001.wav"
    
    if os.path.exists(test_file):
        result = detector.predict(test_file)
        print(f"File: {test_file}")
        print(f"Result: {result['label']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Real Score: {result['real_score']:.4f}")
        print(f"Fake Score: {result['fake_score']:.4f}")
    else:
        print(f"Test file not found: {test_file}")
    
    # Example: Batch prediction
    print("\n\nBatch Prediction Example")
    print("-" * 50)
    
    real_dir = r"C:\Users\Aravind KJ\Desktop\fake audios\real_samples"
    fake_dir = r"C:\Users\Aravind KJ\Desktop\fake audios\fake_samples"
    
    # Get sample files
    real_files = [os.path.join(real_dir, f) for f in os.listdir(real_dir) if f.endswith('.wav')][:5]
    fake_files = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir) if f.endswith('.wav')][:5]
    
    print("\nReal Samples:")
    for file in real_files:
        result = detector.predict(file)
        print(f"  {os.path.basename(file)}: {result['label']} (conf: {result['confidence']:.4f})")
    
    print("\nFake Samples:")
    for file in fake_files:
        result = detector.predict(file)
        print(f"  {os.path.basename(file)}: {result['label']} (conf: {result['confidence']:.4f})")


if __name__ == "__main__":
    main()
