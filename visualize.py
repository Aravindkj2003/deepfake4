import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from pathlib import Path

def visualize_audio_and_spectrogram(audio_path, output_dir="outputs"):
    """Visualize audio waveform and spectrogram"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load audio
    try:
        audio, sr = librosa.load(audio_path, sr=16000)
        print(f"Loaded: {os.path.basename(audio_path)}")
        print(f"Duration: {len(audio)/sr:.2f} seconds")
        print(f"Sample rate: {sr} Hz")
    except Exception as e:
        print(f"Error loading audio: {e}")
        return
    
    # Trim to 5 seconds
    max_samples = int(5 * sr)
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    else:
        audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Plot 1: Waveform
    time = np.arange(len(audio)) / sr
    axes[0].plot(time, audio, color='steelblue', linewidth=0.5)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'Waveform: {os.path.basename(audio_path)}')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Magnitude Spectrogram
    D = librosa.stft(audio)
    S = np.abs(D)
    S_db = librosa.power_to_db(S ** 2, ref=np.max)
    
    img1 = librosa.display.specshow(
        S_db, sr=sr, x_axis='time', y_axis='hz',
        ax=axes[1], cmap='magma'
    )
    axes[1].set_title('Magnitude Spectrogram (0-8000 Hz)')
    axes[1].set_ylim([0, 8000])
    plt.colorbar(img1, ax=axes[1], format='%+2.0f dB')
    
    # Plot 3: Mel Spectrogram
    S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    
    img2 = librosa.display.specshow(
        S_db, sr=sr, x_axis='time', y_axis='mel',
        ax=axes[2], cmap='magma'
    )
    axes[2].set_title('Mel Spectrogram (128 bands)')
    plt.colorbar(img2, ax=axes[2], format='%+2.0f dB')
    
    plt.tight_layout()
    
    # Save
    filename = os.path.splitext(os.path.basename(audio_path))[0]
    output_path = os.path.join(output_dir, f"{filename}_visualization.png")
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()


def compare_augmentations(audio_path, output_dir="outputs"):
    """Show original and augmented versions side by side"""
    from train import AudioAugmentationPipeline
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load audio
    audio, sr = librosa.load(audio_path, sr=16000)
    max_samples = int(5 * sr)
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    else:
        audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
    
    augmentor = AudioAugmentationPipeline(sr=sr, aug_prob=1.0)  # Always augment
    
    # Create augmented versions
    fig, axes = plt.subplots(4, 2, figsize=(14, 12))
    
    # Original
    time = np.arange(len(audio)) / sr
    axes[0, 0].plot(time, audio, color='steelblue')
    axes[0, 0].set_title('Original Audio')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Spectrogram of original
    S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, sr=sr, x_axis='time', ax=axes[0, 1], cmap='magma')
    axes[0, 1].set_title('Original Mel Spectrogram')
    
    augmentations = [
        ('Gaussian Noise', augmentor.add_gaussian_noise),
        ('Pitch Shift', augmentor.pitch_shift),
        ('Time Stretch', augmentor.time_stretch),
        ('Volume Change', augmentor.random_volume_change),
    ]
    
    for idx, (aug_name, aug_func) in enumerate(augmentations, 1):
        augmented = aug_func(audio.copy())
        
        # Ensure same length for plotting
        if len(augmented) > len(audio):
            augmented = augmented[:len(audio)]
        else:
            augmented = np.pad(augmented, (0, len(audio) - len(augmented)), mode='constant')
        
        # Create time array for this augmentation
        time_aug = np.arange(len(augmented)) / sr
        
        # Waveform
        axes[idx, 0].plot(time_aug, augmented, color='steelblue')
        axes[idx, 0].set_title(f'{aug_name}')
        axes[idx, 0].set_ylabel('Amplitude')
        axes[idx, 0].grid(True, alpha=0.3)
        
        # Spectrogram
        S = librosa.feature.melspectrogram(y=augmented, sr=sr, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        librosa.display.specshow(S_db, sr=sr, x_axis='time', ax=axes[idx, 1], cmap='magma')
        axes[idx, 1].set_title(f'{aug_name} Mel Spec')
    
    plt.tight_layout()
    
    filename = os.path.splitext(os.path.basename(audio_path))[0]
    output_path = os.path.join(output_dir, f"{filename}_augmentations.png")
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()


def analyze_dataset_statistics(real_dir, fake_dir, output_dir="outputs"):
    """Analyze and visualize dataset statistics"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("Analyzing dataset statistics...")
    
    durations_real = []
    durations_fake = []
    
    # Analyze real samples
    for file in os.listdir(real_dir)[:100]:  # Sample first 100
        if file.endswith('.wav'):
            try:
                audio, sr = librosa.load(os.path.join(real_dir, file), sr=16000)
                durations_real.append(len(audio) / sr)
            except:
                pass
    
    # Analyze fake samples
    for file in os.listdir(fake_dir)[:100]:  # Sample first 100
        if file.endswith('.wav'):
            try:
                audio, sr = librosa.load(os.path.join(fake_dir, file), sr=16000)
                durations_fake.append(len(audio) / sr)
            except:
                pass
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Duration distribution
    axes[0, 0].hist(durations_real, bins=20, alpha=0.7, label='Real', color='green')
    axes[0, 0].hist(durations_fake, bins=20, alpha=0.7, label='Fake', color='red')
    axes[0, 0].set_xlabel('Duration (seconds)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Audio Duration Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Box plot
    axes[0, 1].boxplot([durations_real, durations_fake], labels=['Real', 'Fake'])
    axes[0, 1].set_ylabel('Duration (seconds)')
    axes[0, 1].set_title('Duration Box Plot')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Statistics
    real_stats = {
        'Count': len(durations_real),
        'Mean': np.mean(durations_real),
        'Median': np.median(durations_real),
        'Min': np.min(durations_real),
        'Max': np.max(durations_real),
        'Std': np.std(durations_real),
    }
    
    fake_stats = {
        'Count': len(durations_fake),
        'Mean': np.mean(durations_fake),
        'Median': np.median(durations_fake),
        'Min': np.min(durations_fake),
        'Max': np.max(durations_fake),
        'Std': np.std(durations_fake),
    }
    
    # Text summary
    axes[1, 0].axis('off')
    stats_text = "REAL SAMPLES\n" + "-" * 30 + "\n"
    for k, v in real_stats.items():
        if k == 'Count':
            stats_text += f"{k}: {v}\n"
        else:
            stats_text += f"{k}: {v:.3f}s\n"
    
    stats_text += "\n\nFAKE SAMPLES\n" + "-" * 30 + "\n"
    for k, v in fake_stats.items():
        if k == 'Count':
            stats_text += f"{k}: {v}\n"
        else:
            stats_text += f"{k}: {v:.3f}s\n"
    
    axes[1, 0].text(0.1, 0.5, stats_text, fontfamily='monospace', fontsize=10)
    
    # Sample counts
    counts = [real_stats['Count'], fake_stats['Count']]
    colors = ['green', 'red']
    axes[1, 1].bar(['Real', 'Fake'], counts, color=colors, alpha=0.7)
    axes[1, 1].set_ylabel('Number of Samples')
    axes[1, 1].set_title('Dataset Composition')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    # Add counts on bars
    for i, (label, count) in enumerate(zip(['Real', 'Fake'], counts)):
        axes[1, 1].text(i, count + 5, str(count), ha='center', fontweight='bold')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'dataset_statistics.png')
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()
    
    print("\nDataset Statistics:")
    print(f"Real samples: {real_stats['Count']} | Duration: {real_stats['Mean']:.2f}±{real_stats['Std']:.2f}s")
    print(f"Fake samples: {fake_stats['Count']} | Duration: {fake_stats['Mean']:.2f}±{fake_stats['Std']:.2f}s")


if __name__ == "__main__":
    # Create outputs directory
    os.makedirs("outputs", exist_ok=True)
    
    # Example 1: Visualize a sample real audio
    print("\n" + "=" * 60)
    print("Example 1: Visualize Audio")
    print("=" * 60)
    
    real_sample = r"C:\Users\Aravind KJ\Desktop\fake audios\real_samples"
    if os.path.exists(real_sample):
        sample_file = os.path.join(real_sample, os.listdir(real_sample)[0])
        visualize_audio_and_spectrogram(sample_file)
    else:
        print("Real samples directory not found")
    
    # Example 2: Show augmentations
    print("\n" + "=" * 60)
    print("Example 2: Augmentation Comparison")
    print("=" * 60)
    
    if os.path.exists(real_sample):
        compare_augmentations(sample_file)
    
    # Example 3: Dataset statistics
    print("\n" + "=" * 60)
    print("Example 3: Dataset Statistics")
    print("=" * 60)
    
    real_dir = r"C:\Users\Aravind KJ\Desktop\fake audios\real_samples"
    fake_dir = r"C:\Users\Aravind KJ\Desktop\fake audios\fake_samples"
    
    if os.path.exists(real_dir) and os.path.exists(fake_dir):
        analyze_dataset_statistics(real_dir, fake_dir)
    
    print("\n✓ Visualization complete! Check outputs/ folder.")
