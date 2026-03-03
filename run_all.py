#!/usr/bin/env python3
"""
Complete automation script for deepfake detection project
Handles: Installation, training, inference, visualization
"""

import subprocess
import sys
import os
import json
from pathlib import Path

def run_command(cmd, description=""):
    """Run a command and handle errors"""
    if description:
        print(f"\n{'='*70}")
        print(f"► {description}")
        print(f"{'='*70}")
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
        if result.returncode != 0:
            print(f"⚠️ Warning: Command may have failed: {cmd}")
        return True
    except Exception as e:
        print(f"❌ Error running: {cmd}")
        print(f"   {str(e)}")
        return False

def python_cmd():
    """Get properly quoted Python executable path"""
    return f'"{sys.executable}"'

def main():
    print("\n" + "="*70)
    print("🚀 DEEPFAKE AUDIO DETECTION - COMPLETE AUTOMATION")
    print("="*70)
    
    workspace = Path(r"C:\Users\Aravind KJ\Desktop\deepfake4")
    os.chdir(workspace)
    
    py = python_cmd()
    
    # Step 1: Install dependencies
    print("\n" + "▶"*35)
    print("\n📦 STEP 1: Installing Dependencies\n")
    run_command(
        f"{py} -m pip install -q -r requirements.txt",
        "Installing Python packages (this may take 2-3 minutes)..."
    )
    
    # Step 2: Verify installation
    print("\n" + "▶"*35)
    print("\n✓ STEP 2: Verifying Installation\n")
    run_command(
        f"{py} -c \"import torch, librosa, numpy; print('✓ All dependencies loaded successfully')\"",
        "Checking all required packages..."
    )
    
    # Step 3: Check GPU availability
    print("\n" + "▶"*35)
    print("\n🖥️  STEP 3: Checking Hardware\n")
    run_command(
        f"{py} -c \"import torch; print(f'✓ CUDA Available: {{torch.cuda.is_available()}}'); print(f'✓ GPU Device: {{torch.cuda.get_device_name(0) if torch.cuda.is_available() else \\\"CPU\\\"}}')\"",
        "Detecting GPU/CPU setup..."
    )
    
    # Step 4: Visualize dataset
    print("\n" + "▶"*35)
    print("\n📊 STEP 4: Analyzing Dataset\n")
    run_command(
        f"{py} visualize.py",
        "Creating dataset visualization and statistics..."
    )
    
    # Step 5: Train model
    print("\n" + "▶"*35)
    print("\n🤖 STEP 5: Training Deepfake Detector\n")
    print("⏱️  This will take 30-60 minutes on GPU (2-3 hours on CPU)")
    print("   You can monitor progress below...\n")
    
    run_command(
        f"{py} train.py",
        "Starting model training with ResNet50 fine-tuning..."
    )
    
    # Step 6: Run inference
    print("\n" + "▶"*35)
    print("\n🔍 STEP 6: Testing Predictions\n")
    run_command(
        f"{py} inference.py",
        "Running inference on sample audio files..."
    )
    
    # Step 7: Summary
    print("\n" + "="*70)
    print("✅ COMPLETE AUTOMATION FINISHED!")
    print("="*70)
    
    print("\n📁 Output Files Generated:")
    output_dir = workspace / "outputs"
    if output_dir.exists():
        for file in output_dir.glob("*"):
            size_mb = file.stat().st_size / (1024*1024)
            print(f"   ✓ {file.name} ({size_mb:.2f} MB)")
    
    print("\n📊 Results Summary:")
    results_file = output_dir / "results.json"
    if results_file.exists():
        with open(results_file, 'r') as f:
            results = json.load(f)
            if 'test_metrics' in results:
                metrics = results['test_metrics']
                print(f"   ✓ Test Accuracy:  {metrics.get('accuracy', 0):.4f}")
                print(f"   ✓ Test Precision: {metrics.get('precision', 0):.4f}")
                print(f"   ✓ Test Recall:    {metrics.get('recall', 0):.4f}")
                print(f"   ✓ Test F1 Score:  {metrics.get('f1', 0):.4f}")
                print(f"   ✓ Test AUC-ROC:   {metrics.get('auc', 0):.4f}")
    
    print("\n🎯 Next Steps:")
    print("   1. Check outputs/training_history.png for performance plots")
    print("   2. View outputs/results.json for detailed metrics")
    print("   3. Use inference.py to predict on new audio files")
    print("   4. Read documentation files (README.md, QUICKSTART.md)")
    
    print("\n" + "="*70)
    print("🎉 Your deepfake detector is ready to use!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
