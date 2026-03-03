# Configuration file for deepfake detection model
# Modify these settings to customize training behavior

import torch

# ============================================================================
# AUDIO PROCESSING CONFIGURATION
# ============================================================================

AUDIO_CONFIG = {
    'sample_rate': 16000,     # Hz - Standard for speech (8kHz min, 16kHz recommended)
    'n_mels': 128,            # Number of mel-spectogram bands (64-256 typical)
    'n_fft': 2048,            # FFT window size (512-4096)
    'hop_length': 512,        # Samples between frames
    'f_min': 0,               # Minimum frequency (Hz)
    'f_max': 8000,            # Maximum frequency (Hz) - captures human speech
    'max_duration': 5,        # Maximum audio duration in seconds
}

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

MODEL_CONFIG = {
    'pretrained': True,       # Use ImageNet pre-trained ResNet50
    'num_classes': 2,         # Binary classification (Real vs Fake)
    'dropout_1': 0.5,         # First dropout rate (50%)
    'dropout_2': 0.3,         # Second dropout rate (30%)
}

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    # Learning and optimization
    'batch_size': 32,         # Batch size (reduce if OOM: 16, 8)
    'num_epochs': 20,         # Maximum training epochs (fine-tuning uses fewer)
    'learning_rate': 0.001,   # Initial learning rate (0.0005 - 0.002 typical)
    'weight_decay': 1e-5,     # L2 regularization (1e-6 to 1e-4)
    
    # Learning rate scheduling
    'scheduler_T0': 10,       # Cosine annealing restart period (epochs)
    'scheduler_Tmult': 2,     # Multiply restart period by this
    
    # Regularization
    'gradient_clip_norm': 1.0, # Maximum gradient norm
    
    # Early stopping
    'early_stopping_patience': 10,  # Epochs to wait without improvement
    'early_stopping_delta': 0.001,  # Minimum improvement threshold
    
    # Data splitting
    'train_split': 0.70,      # 70% training
    'val_split': 0.15,        # 15% validation
    'test_split': 0.15,       # 15% testing
}

# ============================================================================
# AUGMENTATION CONFIGURATION
# ============================================================================

AUGMENTATION_CONFIG = {
    'augmentation_probability': 0.6,  # Probability of applying augmentation (0-1)
    
    # Gaussian noise
    'gaussian_noise_snr_db': 20,  # Signal-to-Noise Ratio in dB (10-30 typical)
    
    # Background noise
    'noise_factor': 0.005,  # Background noise amplitude factor (0.001-0.01)
    
    # Pitch shifting
    'pitch_shift_steps': 3,  # Number of semitones (±n)
    
    # Time stretching
    'time_stretch_rate_min': 0.8,  # Minimum stretch factor
    'time_stretch_rate_max': 1.2,  # Maximum stretch factor
    
    # Volume changes
    'volume_change_db': 5,  # dB range (±n)
    
    # Time shifting
    'time_shift_ratio': 0.2,  # Shift up to 20% of audio length
}

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================

DEVICE_CONFIG = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'pin_memory': True,       # Speed up data loading (if RAM available)
    'num_workers': 0,         # Number of data loading workers (0 = main process)
}

# ============================================================================
# PATHS CONFIGURATION
# ============================================================================

PATHS_CONFIG = {
    'real_samples_dir': r"C:\Users\Aravind KJ\Desktop\fake audios\real_samples",
    'fake_samples_dir': r"C:\Users\Aravind KJ\Desktop\fake audios\fake_samples",
    'output_dir': "outputs",
    'model_name': 'deepfake_detector',
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOGGING_CONFIG = {
    'verbose': True,          # Print detailed messages
    'save_interval': 5,       # Save checkpoint every N epochs
    'plot_interval': 1,       # Update plots every N epochs
}

# ============================================================================
# HYPERPARAMETER TUNING RECOMMENDATIONS
# ============================================================================

"""
Different configurations for different scenarios:

SCENARIO 1: QUICK EXPERIMENT (20 min training)
    batch_size: 64
    num_epochs: 20
    learning_rate: 0.002
    weight_decay: 1e-6

SCENARIO 2: BALANCED (45 min training)
    batch_size: 32          # (DEFAULT)
    num_epochs: 50
    learning_rate: 0.001    # (DEFAULT)
    weight_decay: 1e-5      # (DEFAULT)

SCENARIO 3: ROBUST (2 hour training)
    batch_size: 16
    num_epochs: 100
    learning_rate: 0.0005
    weight_decay: 1e-4
    early_stopping_patience: 20

SCENARIO 4: LIMITED DATA (small dataset)
    batch_size: 16
    learning_rate: 0.0005
    weight_decay: 1e-4
    augmentation_probability: 0.9  # More aggressive augmentation
    early_stopping_patience: 15

SCENARIO 5: OUT OF MEMORY
    batch_size: 8
    num_workers: 0
    pin_memory: False

----

FINE-TUNING TIPS:

If validation loss increases (overfitting):
    ↓ Increase weight_decay (1e-5 → 1e-4)
    ↓ Increase augmentation_probability (0.6 → 0.8)
    ↓ Increase dropout rates (0.5 → 0.6)
    ↓ Reduce batch_size (32 → 16)

If training is too slow or underperforming:
    ↑ Increase batch_size (32 → 64)
    ↑ Increase learning_rate (0.001 → 0.002)
    ↑ Decrease weight_decay (1e-5 → 1e-6)
    ↑ Decrease augmentation_probability (0.6 → 0.4)

For better convergence:
    ↓ Reduce learning_rate by 10x (very stable but slow)
    ↑ Increase learning_rate by 2x (faster but less stable)

For stronger regularization:
    ↑ Increase weight_decay (1e-5 → 1e-4)
    ↑ Increase dropout rates
    ↑ Increase augmentation_probability
"""

# ============================================================================
# COMBINE ALL CONFIGURATIONS
# ============================================================================

CONFIG = {
    'audio': AUDIO_CONFIG,
    'model': MODEL_CONFIG,
    'training': TRAINING_CONFIG,
    'augmentation': AUGMENTATION_CONFIG,
    'device': DEVICE_CONFIG,
    'paths': PATHS_CONFIG,
    'logging': LOGGING_CONFIG,
}
