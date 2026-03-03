import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import librosa
import librosa.display
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
from pathlib import Path
import torchaudio
import torchaudio.transforms as T
import warnings
import json
from datetime import datetime
from tqdm import tqdm

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Configuration
CONFIG = {
    'sample_rate': 16000,
    'n_mels': 128,
    'n_fft': 2048,
    'hop_length': 512,
    'f_min': 0,
    'f_max': 8000,
    'max_duration': 5,  # seconds
    'batch_size': 32,
    'num_epochs': 20,  # Fine-tuning uses fewer epochs than training from scratch
    'learning_rate': 0.001,
    'weight_decay': 1e-5,
    'early_stopping_patience': 10,
    'train_val_test_split': (0.7, 0.15, 0.15),
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

print(f"Using device: {CONFIG['device']}")
print(f"CUDA Available: {torch.cuda.is_available()}")


class AudioAugmentationPipeline:
    """Apply various augmentations to audio"""
    
    def __init__(self, sr=16000, aug_prob=0.5):
        self.sr = sr
        self.aug_prob = aug_prob
    
    def add_gaussian_noise(self, audio, snr_db=20):
        """Add Gaussian noise"""
        if np.random.rand() > self.aug_prob:
            return audio
        signal_power = np.mean(audio ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.random.normal(0, np.sqrt(noise_power), len(audio))
        return audio + noise.astype(np.float32)
    
    def add_background_noise(self, audio, noise_factor=0.005):
        """Add background noise"""
        if np.random.rand() > self.aug_prob:
            return audio
        noise = np.random.randn(len(audio))
        augmented = audio + noise_factor * noise
        return augmented.astype(np.float32)
    
    def pitch_shift(self, audio, n_steps=None):
        """Shift pitch with length preservation"""
        if np.random.rand() > self.aug_prob:
            return audio
        original_len = len(audio)
        if n_steps is None:
            n_steps = np.random.randint(-3, 4)
        shifted = librosa.effects.pitch_shift(audio, sr=self.sr, n_steps=n_steps)
        # Ensure same length
        if len(shifted) > original_len:
            shifted = shifted[:original_len]
        else:
            shifted = np.pad(shifted, (0, original_len - len(shifted)), mode='constant')
        return shifted.astype(np.float32)
    
    def time_stretch(self, audio, rate=None):
        """Time stretch with length preservation"""
        if np.random.rand() > self.aug_prob:
            return audio
        original_len = len(audio)
        if rate is None:
            rate = np.random.uniform(0.8, 1.2)
        stretched = librosa.effects.time_stretch(audio, rate=rate)
        # Ensure same length
        if len(stretched) > original_len:
            stretched = stretched[:original_len]
        else:
            stretched = np.pad(stretched, (0, original_len - len(stretched)), mode='constant')
        return stretched.astype(np.float32)
    
    def random_volume_change(self, audio, db_range=5):
        """Change volume randomly"""
        if np.random.rand() > self.aug_prob:
            return audio
        db = np.random.uniform(-db_range, db_range)
        factor = 10 ** (db / 20)
        return (audio * factor).astype(np.float32)
    
    def time_shift(self, audio, max_shift_ratio=0.2):
        """Shift audio in time"""
        if np.random.rand() > self.aug_prob:
            return audio
        max_shift = int(len(audio) * max_shift_ratio)
        shift = np.random.randint(-max_shift, max_shift)
        return np.roll(audio, shift).astype(np.float32)
    
    def apply_augmentation(self, audio, is_training=True, aug_type='all'):
        """Apply random augmentations"""
        if not is_training:
            return audio
        
        # Apply augmentations randomly
        if aug_type in ['all', 'noise']:
            audio = self.add_gaussian_noise(audio)
            audio = self.add_background_noise(audio)
        if aug_type in ['all', 'pitch']:
            audio = self.pitch_shift(audio)
        if aug_type in ['all', 'time']:
            audio = self.time_stretch(audio)
        if aug_type in ['all', 'volume']:
            audio = self.random_volume_change(audio)
        if aug_type in ['all', 'shift']:
            audio = self.time_shift(audio)
        
        return audio


class AudioDataset(Dataset):
    """Custom dataset for audio files"""
    
    def __init__(self, file_paths, labels, config, is_training=True, augmentor=None):
        self.file_paths = file_paths
        self.labels = labels
        self.config = config
        self.is_training = is_training
        self.augmentor = augmentor or AudioAugmentationPipeline(sr=config['sample_rate'])
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config['sample_rate'],
            n_mels=config['n_mels'],
            n_fft=config['n_fft'],
            hop_length=config['hop_length'],
            f_min=config['f_min'],
            f_max=config['f_max'],
        )
        self.amplitude_to_db = T.AmplitudeToDB()
    
    def load_audio(self, filepath):
        """Load audio file"""
        try:
            # Try with librosa first
            audio, sr = librosa.load(filepath, sr=self.config['sample_rate'])
            
            # Resample if needed
            if sr != self.config['sample_rate']:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.config['sample_rate'])
            
            # Trim or pad to max duration
            max_samples = int(self.config['max_duration'] * self.config['sample_rate'])
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            else:
                audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
            
            return audio.astype(np.float32)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return np.zeros(int(self.config['max_duration'] * self.config['sample_rate']), dtype=np.float32)
    
    def audio_to_spectrogram(self, audio):
        """Convert audio to mel spectrogram"""
        # Convert to torch tensor
        audio_tensor = torch.FloatTensor(audio).unsqueeze(0)
        
        # Apply mel spectrogram
        mel_spec = self.mel_transform(audio_tensor)
        db_mel_spec = self.amplitude_to_db(mel_spec)
        
        # Normalize
        mean = db_mel_spec.mean()
        std = db_mel_spec.std()
        if std != 0:
            db_mel_spec = (db_mel_spec - mean) / std
        
        return db_mel_spec.squeeze(0)
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        filepath = self.file_paths[idx]
        label = self.labels[idx]
        
        # Load audio
        audio = self.load_audio(filepath)
        
        # Apply augmentation during training
        if self.is_training:
            audio = self.augmentor.apply_augmentation(audio, is_training=self.is_training)
        
        # Convert to mel spectrogram
        spectrogram = self.audio_to_spectrogram(audio)
        
        # Add channel dimension for RGB (repeat for 3 channels)
        spectrogram = spectrogram.unsqueeze(0)  # (1, n_mels, time_steps)
        spectrogram = spectrogram.repeat(3, 1, 1)  # (3, n_mels, time_steps) for ResNet
        
        return spectrogram, torch.tensor(label, dtype=torch.long)


class ResNetClassifier(nn.Module):
    """ResNet50 for audio deepfake detection"""
    
    def __init__(self, pretrained=True, num_classes=2, freeze_backbone=True):
        super(ResNetClassifier, self).__init__()
        
        # Load pretrained ResNet50
        self.resnet = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=pretrained)
        
        # Freeze backbone layers for fine-tuning (only train final layers)
        if freeze_backbone:
            for param in self.resnet.layer1.parameters():
                param.requires_grad = False
            for param in self.resnet.layer2.parameters():
                param.requires_grad = False
            # Optionally, also freeze layer3 early blocks for more stability
            for i, block in enumerate(self.resnet.layer3):
                if i < 5:  # Freeze first 5 blocks of layer3
                    for param in block.parameters():
                        param.requires_grad = False
        
        # Replace final FC layer with custom classifier
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=10, verbose=True, delta=0.001):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta
        self.best_epoch = 0
    
    def __call__(self, val_loss, epoch):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            self.best_epoch = epoch


def load_dataset():
    """Load dataset from directories"""
    real_dir = r"C:\Users\Aravind KJ\Desktop\fake audios\real_samples"
    fake_dir = r"C:\Users\Aravind KJ\Desktop\fake audios\fake_samples"
    
    file_paths = []
    labels = []
    
    # Load real samples (label = 0)
    if os.path.exists(real_dir):
        for file in os.listdir(real_dir):
            if file.endswith(('.wav', '.mp3', '.flac')):
                file_paths.append(os.path.join(real_dir, file))
                labels.append(0)
    
    # Load fake samples (label = 1)
    if os.path.exists(fake_dir):
        for file in os.listdir(fake_dir):
            if file.endswith(('.wav', '.mp3', '.flac')):
                file_paths.append(os.path.join(fake_dir, file))
                labels.append(1)
    
    print(f"Total samples loaded: {len(file_paths)}")
    print(f"Real samples: {sum(1 for l in labels if l == 0)}")
    print(f"Fake samples: {sum(1 for l in labels if l == 1)}")
    
    return np.array(file_paths), np.array(labels)


def train_epoch(model, train_loader, criterion, optimizer, device, scheduler=None):
    """Train one epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(train_loader, desc='Training')
    for spectrograms, labels in pbar:
        spectrograms = spectrograms.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(spectrograms)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
        optimizer.step()
        
        if scheduler:
            scheduler.step()
        
        running_loss += loss.item()
        
        # Get predictions
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': loss.item()})
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for spectrograms, labels in tqdm(val_loader, desc='Validation'):
            spectrograms = spectrograms.to(device)
            labels = labels.to(device)
            
            outputs = model(spectrograms)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            # Get predictions
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    try:
        epoch_auc = roc_auc_score(all_labels, all_probs)
    except:
        epoch_auc = 0.0
    
    return epoch_loss, epoch_acc, epoch_auc


def test(model, test_loader, device):
    """Test model"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for spectrograms, labels in tqdm(test_loader, desc='Testing'):
            spectrograms = spectrograms.to(device)
            labels = labels.to(device)
            
            outputs = model(spectrograms)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0
    
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }


def main():
    """Main training loop"""
    
    print("=" * 80)
    print("Deepfake Audio Detection - ResNet50 Fine-tuning")
    print("=" * 80)
    
    # Create output directory
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset
    print("\nLoading dataset...")
    file_paths, labels = load_dataset()
    
    # Split dataset
    total_samples = len(file_paths)
    train_size = int(total_samples * CONFIG['train_val_test_split'][0])
    val_size = int(total_samples * CONFIG['train_val_test_split'][1])
    test_size = total_samples - train_size - val_size
    
    indices = np.random.permutation(total_samples)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    train_paths, train_labels = file_paths[train_indices], labels[train_indices]
    val_paths, val_labels = file_paths[val_indices], labels[val_indices]
    test_paths, test_labels = file_paths[test_indices], labels[test_indices]
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_paths)} samples")
    print(f"  Val: {len(val_paths)} samples")
    print(f"  Test: {len(test_paths)} samples")
    
    # Create datasets and dataloaders
    print("\nCreating datasets...")
    augmentor = AudioAugmentationPipeline(sr=CONFIG['sample_rate'], aug_prob=0.6)
    
    train_dataset = AudioDataset(
        train_paths, train_labels, CONFIG, 
        is_training=True, augmentor=augmentor
    )
    val_dataset = AudioDataset(
        val_paths, val_labels, CONFIG, 
        is_training=False, augmentor=augmentor
    )
    test_dataset = AudioDataset(
        test_paths, test_labels, CONFIG, 
        is_training=False, augmentor=augmentor
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG['batch_size'], 
        shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=CONFIG['batch_size'], 
        shuffle=False, num_workers=0, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=CONFIG['batch_size'], 
        shuffle=False, num_workers=0, pin_memory=True
    )
    
    # Create model
    print("\nCreating model...")
    model = ResNetClassifier(pretrained=True, num_classes=2)
    model = model.to(CONFIG['device'])
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters - Total: {total_params:,}, Trainable: {trainable_params:,}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    early_stopping = EarlyStopping(patience=CONFIG['early_stopping_patience'], verbose=True)
    
    # Training loop
    print("\n" + "=" * 80)
    print("Starting training...")
    print("=" * 80)
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_auc': [],
        'test_metrics': {}
    }
    
    best_val_acc = 0
    best_model_path = os.path.join(output_dir, 'best_model.pt')
    
    try:
        for epoch in range(CONFIG['num_epochs']):
            print(f"\nEpoch [{epoch+1}/{CONFIG['num_epochs']}]")
            print("-" * 40)
            
            # Train
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, CONFIG['device'], scheduler)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # Validate
            val_loss, val_acc, val_auc = validate(model, val_loader, criterion, CONFIG['device'])
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['val_auc'].append(val_auc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val AUC: {val_auc:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_model_path)
                print(f"✓ Best model saved (Val Acc: {val_acc:.4f})")
            
            # Early stopping
            early_stopping(val_loss, epoch)
            if early_stopping.early_stop:
                print(f"\n✓ Early stopping at epoch {epoch+1}")
                break
    
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    
    # Load best model
    print("\nLoading best model...")
    model.load_state_dict(torch.load(best_model_path))
    
    # Test
    print("\n" + "=" * 80)
    print("Testing...")
    print("=" * 80)
    test_metrics = test(model, test_loader, CONFIG['device'])
    history['test_metrics'] = {
        k: v.tolist() if isinstance(v, np.ndarray) else v 
        for k, v in test_metrics.items() if k != 'confusion_matrix'
    }
    history['test_metrics']['confusion_matrix'] = test_metrics['confusion_matrix'].tolist()
    
    # Print results
    print("\n" + "=" * 80)
    print("TEST RESULTS")
    print("=" * 80)
    print(f"Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall:    {test_metrics['recall']:.4f}")
    print(f"F1 Score:  {test_metrics['f1']:.4f}")
    print(f"AUC-ROC:   {test_metrics['auc']:.4f}")
    print(f"\nConfusion Matrix:")
    print(test_metrics['confusion_matrix'])
    print("\n" + "=" * 80)
    
    # Save results
    results_file = os.path.join(output_dir, 'results.json')
    with open(results_file, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"Results saved to {results_file}")
    
    # Save model
    model_file = os.path.join(output_dir, 'final_model.pt')
    torch.save(model.state_dict(), model_file)
    print(f"Model saved to {model_file}")
    
    # Plot results
    plot_training_history(history, output_dir)
    
    return model, history, test_metrics


def plot_training_history(history, output_dir):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Acc')
    axes[0, 1].plot(history['val_acc'], label='Val Acc')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # AUC
    axes[1, 0].plot(history['val_auc'], label='Val AUC')
    axes[1, 0].set_title('AUC-ROC')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUC')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Test metrics
    test_metrics = history.get('test_metrics', {})
    if test_metrics:
        metrics_names = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        metrics_values = [test_metrics.get(m, 0) for m in metrics_names]
        axes[1, 1].bar(metrics_names, metrics_values)
        axes[1, 1].set_title('Test Metrics')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].grid(True, axis='y')
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'training_history.png')
    plt.savefig(plot_file, dpi=100, bbox_inches='tight')
    print(f"Plot saved to {plot_file}")
    plt.close()


if __name__ == "__main__":
    model, history, test_metrics = main()
