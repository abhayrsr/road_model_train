"""
Simple training script for Google Colab
Upload this file to Colab and run it!
"""

# Step 1: Install ultralytics
print("📦 Installing dependencies...")
import subprocess
import sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

# Step 2: Import libraries
print("\n📚 Importing libraries...")
from ultralytics import YOLO
import torch
from google.colab import drive, files
import os

# Step 3: Check GPU
print("\n🎮 Checking GPU...")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ WARNING: No GPU detected!")

# Step 4: Mount Google Drive
print("\n💾 Mounting Google Drive...")
drive.mount('/content/drive')

# Step 5: Configure dataset path
print("\n📁 Configuring dataset...")
DATASET_PATH = input("Enter dataset path in Google Drive (e.g., /content/drive/MyDrive/road_model_train/dataset): ").strip()

if not DATASET_PATH:
    DATASET_PATH = '/content/drive/MyDrive/road_model_train/dataset'
    print(f"Using default path: {DATASET_PATH}")

# Verify dataset exists
if not os.path.exists(DATASET_PATH):
    print(f"\n❌ ERROR: Dataset not found at {DATASET_PATH}")
    print("Please check the path and try again.")
    sys.exit(1)

print(f"✅ Dataset found!")

# Step 6: Create data.yaml
print("\n📝 Creating configuration file...")
data_yaml_content = f"""path: {DATASET_PATH}
train: train/images
val: valid/images
test: test/images

nc: 5
names: ['alligator crack', 'longitudinal crack', 'other corruption', 'pothole', 'transverse crack']
"""

with open('/content/data.yaml', 'w') as f:
    f.write(data_yaml_content)

print("✅ Configuration created!")

# Step 7: Load model
print("\n🤖 Loading YOLO model...")
model = YOLO('yolo11n.pt')
print("✅ Model loaded!")

# Step 8: Train
print("\n🚀 Starting training...")
print("=" * 60)
print("TRAINING IN PROGRESS - This will take 30-60 minutes")
print("You can monitor the progress below")
print("=" * 60)

results = model.train(
    data='/content/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,  # GPU
    patience=20,
    save=True,
    name='road_defects',
    augment=True,
    plots=True,
    cache=True,
    workers=2,
    verbose=True
)

print("\n✅ Training complete!")

# Step 9: Evaluate
print("\n📊 Evaluating model...")
metrics = model.val()

print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)
print(f"mAP@50:        {metrics.box.map50:.3f}")
print(f"mAP@50-95:     {metrics.box.map:.3f}")
print(f"Precision:     {metrics.box.mp:.3f}")
print(f"Recall:        {metrics.box.mr:.3f}")
print("=" * 60)

# Step 10: Save to Google Drive
print("\n💾 Saving results to Google Drive...")
subprocess.run(['cp', '-r', 'runs/detect/road_defects', f'{DATASET_PATH}/../trained_model/'], check=False)
print(f"✅ Results saved to: {DATASET_PATH}/../trained_model/")

# Step 11: Download best model
print("\n⬇️ Downloading best model...")
try:
    files.download('runs/detect/road_defects/weights/best.pt')
    print("✅ Model downloaded!")
except:
    print("⚠️ Could not auto-download. Manually download from:")
    print("   runs/detect/road_defects/weights/best.pt")

print("\n" + "=" * 60)
print("🎉 ALL DONE!")
print("=" * 60)
print("\nYour trained model:")
print("  - Downloaded as: best.pt")
print(f"  - Backed up to Drive: {DATASET_PATH}/../trained_model/")
print("\nUse it with:")
print("  model = YOLO('best.pt')")
print("  results = model('image.jpg')")
print("\n🚀 Happy detecting!")

