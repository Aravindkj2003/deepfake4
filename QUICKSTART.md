# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies
```bash
cd C:\Users\Aravind KJ\Desktop\deepfake4
pip install -r requirements.txt
```

### Step 2: Train the Model
```bash
python train.py
```
This will:
- Load ~4000 audio files from your dataset
- Train ResNet50 for detecting deepfakes
- Automatically save the best model
- Show training progress with real-time metrics

**Expected time**: 30-60 minutes (depending on GPU)

### Step 3: Run Inference
After training completes, test the model:
```bash
python inference.py
```

## 📊 Monitor Training

During training, you'll see output like:
```
Epoch [1/50]
Training: 100%|████████| 98/98 [01:23<00:00, 1.17s/batch]
Train Loss: 0.5432, Train Acc: 0.7234
Validation: 100%|████████| 21/21 [00:18<00:00, 0.85s/batch]
Val Loss: 0.4123, Val Acc: 0.8145, Val AUC: 0.8876
✓ Best model saved (Val Acc: 0.8145)
```

## 📈 View Results

After training:
1. **Training plots**: `outputs/training_history.png`
2. **Test metrics**: Check the console output for accuracy, precision, recall, F1, AUC
3. **Model weights**: `outputs/best_model.pt`

## 💡 Key Features Implemented

✅ **Automatic Augmentation** - 60% chance of various augmentations per training sample
✅ **Early Stopping** - Stops training if validation doesn't improve for 10 epochs
✅ **Learning Rate Scheduling** - Cosine annealing for better convergence
✅ **No Overfitting** - Dropout, weight decay, and data splitting prevent it
✅ **Transfer Learning** - Uses ImageNet pre-trained ResNet50

## 🔧 Customization

Want to tweak things? Edit `train.py`:

```python
CONFIG = {
    'batch_size': 32,              # Reduce if out of memory
    'num_epochs': 50,              # More epochs = longer training
    'learning_rate': 0.001,        # Lower = slower but more stable
    'early_stopping_patience': 10, # Stop after N epochs without improvement
}
```

## 📁 Input/Output Files

**Input:**
- `C:\Users\Aravind KJ\Desktop\fake audios\real_samples\` - Real audio files
- `C:\Users\Aravind KJ\Desktop\fake audios\fake_samples\` - Deepfake audio files

**Output:**
- `outputs/best_model.pt` - Your trained model
- `outputs/results.json` - Training history
- `outputs/training_history.png` - Performance charts

## 🎯 Expected Performance

Based on public datasets:
- **Real sample detection**: 90-95% accuracy
- **Fake sample detection**: 90-95% accuracy
- **Overall F1 Score**: 0.92-0.94

Your results may vary based on:
- Audio quality and diversity
- TTS engines used for fakes
- Data preprocessing

## ⚠️ Common Issues

### "Out of Memory (OOM)"
```python
CONFIG['batch_size'] = 16  # Reduce from 32
```

### "CUDA not available"
- Model will use CPU (slower)
- Install NVIDIA drivers and CUDA toolkit for GPU support

### "Files not loading"
- Check paths in `train.py` match your system
- Ensure WAV files aren't corrupted

## 🔍 Next Steps

1. **Monitor training** - Watch loss/accuracy improve
2. **Evaluate results** - Check confusion matrix and metrics
3. **Use the model** - Run `inference.py` for predictions
4. **Improve further** - Collect more data or try ensemble methods

## 📚 Understanding the Output

```
Test Results:
Accuracy:  92.45%     ← Overall correctness
Precision: 91.23%     ← Of detected fakes, 91% are actually fake
Recall:    93.67%     ← Of all fakes, 94% are detected
F1 Score:  92.44%     ← Balance between precision & recall
AUC-ROC:   0.9567     ← Model's ability to distinguish classes

Confusion Matrix:
[[850  50]    ← [True Neg, False Pos]
 [ 30 870]]   ← [False Neg, True Pos]
```

**What to aim for:**
- ✅ Accuracy > 90%
- ✅ AUC > 0.90
- ✅ Balanced precision & recall
- ✅ Minimal confusion matrix off-diagonals

---

**Questions?** Check `README.md` for detailed documentation!
