# Overfitting Prevention Strategies

This document explains all the techniques implemented to prevent overfitting in the deepfake detection model.

## Problem: Why Overfitting Happens

With only ~4000 samples and a large model like ResNet50 (millions of parameters), the model can:
- Memorize training examples
- Learn noise instead of real patterns
- Fail on new, unseen audio

## Solution: Multi-Layered Approach

### 1. DATA AUGMENTATION (Most Important)

**What it does:** Artificially creates new training examples by modifying existing ones.

**Techniques implemented:**

#### a) Gaussian Noise (SNR: 10-30dB)
```python
signal_power = np.mean(audio ** 2)
noise_power = signal_power / (10 ** (snr_db / 10))
noise = np.random.normal(0, np.sqrt(noise_power), len(audio))
augmented = audio + noise
```
**Purpose:** Makes model robust to background noise

#### b) Background Noise
```python
noise_factor = 0.005
noise = np.random.randn(len(audio))
augmented = audio + noise_factor * noise
```
**Purpose:** Simulates real-world recording conditions

#### c) Pitch Shifting (±3 semitones)
```python
librosa.effects.pitch_shift(audio, sr=16000, n_steps=n_steps)
```
**Purpose:** Different speakers/tones, robustness to frequency shifts

#### d) Time Stretching (0.8-1.2x)
```python
librosa.effects.time_stretch(audio, rate=rate)
```
**Purpose:** Handles faster/slower speech, various speech rates

#### e) Volume Changes (±5dB)
```python
db = np.random.uniform(-5, 5)
factor = 10 ** (db / 20)
augmented = audio * factor
```
**Purpose:** Different microphones and recording levels

#### f) Time Shifting (±20%)
```python
max_shift = int(len(audio) * 0.2)
shift = np.random.randint(-max_shift, max_shift)
augmented = np.roll(audio, shift)
```
**Purpose:** Temporal invariance, robustness to timing variations

**Augmentation Probability:** 60% per sample
- Prevents repeating identical examples
- Creates diverse training set from limited data

**Expected Effect:**
- ✅ Increases effective training set size
- ✅ Model learns general patterns, not memorization
- ✅ Better generalization to new audio

---

### 2. ARCHITECTURE REGULARIZATION

#### a) Dropout Layers
```python
nn.Sequential(
    nn.Linear(2048, 512),
    nn.ReLU(),
    nn.Dropout(0.5),  # ← 50% of neurons randomly disabled
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.3),  # ← 30% of neurons randomly disabled
    nn.Linear(256, 2)
)
```

**How it works:**
- During training: Randomly disable 50% (then 30%) of neurons
- Forces network to learn redundant features
- Prevents co-adaptation of neurons
- Acts like ensemble of networks

**Effect on overfitting:**
- ✅ Reduces complex co-adapted patterns
- ✅ Encourages robust feature learning
- ✅ Similar to training multiple models

#### b) Weight Decay (L2 Regularization)
```python
optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5  # ← L2 penalty
)
```

**How it works:**
```
Loss = CrossEntropyLoss + λ * Σ(w²)
```
- Penalizes large weights proportionally to their size
- Encourages smaller, simpler weights
- Reduces model capacity

**Effect:**
- ✅ Prevents weights from becoming too extreme
- ✅ Simpler models generalize better
- ✅ More uniform feature learning

#### c) Gradient Clipping
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

**How it works:**
- Limits maximum gradient magnitude during backprop
- Prevents exploding gradients that can cause instability
- Stabilizes learning dynamics

**Effect:**
- ✅ More stable training
- ✅ Prevents wild parameter updates
- ✅ Better convergence

---

### 3. TRAINING DYNAMICS

#### a) Learning Rate Scheduling
```python
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=10, T_mult=2
)
```

**How it works:**
- Learning rate starts high (exploration)
- Gradually decreases following cosine curve
- Periodically restarts higher (escaping local minima)

**Cosine Annealing:**
```
LR(t) = LR_min + 0.5 * (LR_max - LR_min) * (1 + cos(π*t/T))
```

**Warm Restarts:**
- After 10 epochs, reset to higher LR
- After 20 epochs, reset again
- Helps find better minima

**Effect:**
- ✅ Better convergence to flatter minima
- ✅ Flatter minima generalize better
- ✅ Escapes sharp minima (overfitting regions)

#### b) Optimizer: AdamW
```python
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
```

**Why AdamW (not Adam)?**
- Adam with proper weight decay decoupling
- Adaptive learning rates per parameter
- Better generalization than vanilla Adam

---

### 4. DATA SPLITTING

**Train/Val/Test Split:**
```
Total: 4000 samples
├── Training: 2800 (70%)   ← Learn patterns
├── Validation: 600 (15%)  ← Monitor overfitting
└── Test: 600 (15%)        ← Final evaluation
```

**Purpose:**
- ✅ Prevents information leakage
- ✅ Validation set detects overfitting in real-time
- ✅ Test set is truly unseen

**How validation prevents overfitting:**
```
If Val Loss ↑ while Train Loss ↓  → Overfitting!
Use Early Stopping to halt training
```

---

### 5. EARLY STOPPING

```python
class EarlyStopping:
    def __init__(self, patience=10):
        self.patience = 10  # Stop after 10 epochs of no improvement
        self.counter = 0
        self.best_score = None
    
    def __call__(self, val_loss):
        if val_loss < best_score:
            self.best_score = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True  # Stop training
```

**How it works:**
- Monitor validation loss every epoch
- If no improvement for 10 epochs → stop
- Save model from best epoch (not last epoch)

**Example:**
```
Epoch 1: Val Loss = 0.50 (Best)
Epoch 2: Val Loss = 0.48 (Best)
...
Epoch 15: Val Loss = 0.45 (Best)
Epoch 16: Val Loss = 0.46 (No improvement) ← Counter = 1
Epoch 17: Val Loss = 0.47 (No improvement) ← Counter = 2
...
Epoch 25: Val Loss = 0.50 (No improvement) ← Counter = 10 → STOP!
Load model from Epoch 15 (best validation)
```

**Why it's crucial:**
- ✅ Stops before overfitting occurs
- ✅ Uses best validation model, not last model
- ✅ Prevents wasting computation on degrading performance

---

### 6. PRE-TRAINED WEIGHTS (Transfer Learning)

```python
self.resnet = torch.hub.load('pytorch/vision:v0.10.0', 
                             'resnet50', 
                             pretrained=True)  # ImageNet weights
```

**How it helps with overfitting:**
- ResNet50 pre-trained on 1M+ ImageNet images
- Already learned good feature representations
- Only fine-tune final layers (layers closer to output)
- Requires fewer parameters to learn

**Effect:**
- ✅ Better initialization than random weights
- ✅ Faster convergence to good solution
- ✅ Generalizes better with limited data

---

## Monitoring & Detecting Overfitting

### Metrics to Watch

**During Training (console output):**
```
Epoch 1:
  Train Loss: 0.543 ✓ Decreasing
  Val Loss:   0.412 ✓ Decreasing        → Good generalization

Epoch 15:
  Train Loss: 0.123 ✓ Still decreasing
  Val Loss:   0.450 ⚠ Increasing        → OVERFITTING!
  
Solution: Early stopping triggers at Epoch 25 (patience=10)
```

**Key indicators:**
- ✅ Good: Train and Val loss both decrease
- ⚠️ Warning: Train ↓, Val ↑ (overfitting)
- ❌ Bad: Both increasing (underfitting or learning problem)

### Checking Results Post-Training

```json
{
  "train_loss": [0.543, 0.421, 0.234, ...],  // Should decrease
  "val_loss": [0.412, 0.389, 0.345, ...],    // Should decrease
  "test_metrics": {
    "accuracy": 0.9245,   // Close to val accuracy?
    "precision": 0.9123,  // Balanced with recall?
    "recall": 0.9367,     // Not too low?
    "f1": 0.9244,         // High?
    "auc": 0.9567         // >0.90?
  }
}
```

**Interpretation:**
- ✅ Val accuracy ≈ Test accuracy → No overfitting
- ⚠️ Val accuracy >> Test accuracy → Overfitting occurred
- ✅ Balanced precision/recall → Good generalization

---

## Practical Recommendations

### If You're Getting Overfitting:
1. **Increase augmentation probability** (from 0.6 to 0.8)
2. **Increase dropout rates** (0.5 → 0.6, 0.3 → 0.4)
3. **Increase weight decay** (1e-5 → 1e-4)
4. **Reduce learning rate** (0.001 → 0.0005)
5. **Reduce batch size** (32 → 16) for noisier gradients
6. **Collect more training data**

### If Model Is Underfitting (poor overall performance):
1. **Decrease augmentation probability** (0.6 → 0.4)
2. **Decrease dropout rates** (0.5 → 0.3, 0.3 → 0.1)
3. **Decrease weight decay** (1e-5 → 1e-6)
4. **Increase learning rate** (0.001 → 0.002)
5. **Increase batch size** (32 → 64) for more stable gradients
6. **Train longer** (increase num_epochs)

---

## Summary

| Technique | Type | How It Helps |
|-----------|------|-------------|
| Audio Augmentation (6 types) | Data | Creates diverse examples from limited data |
| Dropout (0.5, 0.3) | Architecture | Prevents co-adaptation of neurons |
| Weight Decay (1e-5) | Optimization | Penalizes large weights |
| Gradient Clipping | Optimization | Prevents instability |
| Learning Rate Scheduling | Optimization | Better convergence |
| Data Splitting (70/15/15) | Methodology | Monitors generalization in real-time |
| Early Stopping | Methodology | Stops before overfitting |
| Pre-trained Weights | Model | Better initialization, fewer parameters |

**Most Important:**
1. **Audio Augmentation** - Multiplies effective dataset size
2. **Early Stopping** - Prevents training past optimal point
3. **Data Splitting** - Enables real-time overfitting detection
4. **Dropout + Weight Decay** - Architectural regularization

These techniques work together to create a robust model that generalizes well to new audio!
