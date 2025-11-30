from ultralytics import YOLO

# Load a pretrained YOLO model (recommended for training)
model = YOLO("yolo11n.pt")

# Train the model on road defects dataset
# Dataset classes: alligator crack, longitudinal crack, other corruption, pothole, transverse crack
print("🚀 Starting training on Road Defects Dataset...")
print("   - Train: 644 images")
print("   - Valid: 160 images")
print("   - Test: 190 images")
print("   - Classes: 5 (alligator crack, longitudinal crack, other corruption, pothole, transverse crack)")

results = model.train(
    data="dataset/data.yaml",
    epochs=100,              # More epochs for better accuracy
    imgsz=640,              # Image size
    batch=16,               # Batch size (adjust based on your RAM)
    device='cpu',           # CPU training
    patience=20,            # Early stopping if no improvement
    save=True,              # Save checkpoints
    name='road_defects',    # Experiment name
    augment=True,           # Enable augmentation
    plots=True              # Generate plots
)

print("\n✅ Training complete!")

# Evaluate the model's performance on the validation set
print("\n📊 Evaluating model on validation set...")
metrics = model.val()

print(f"\n📈 Results:")
print(f"   mAP@50: {metrics.box.map50:.3f}")
print(f"   mAP@50-95: {metrics.box.map:.3f}")

# Test on a sample image from test set
print("\n🔍 Testing on sample images...")
results = model.predict(
    source='dataset/test/images',
    save=True,
    conf=0.5,  # Confidence threshold
    max_det=10  # Maximum detections per image
)

print(f"\n💾 Results saved to: runs/detect/road_defects/")
print(f"   - Best model: runs/detect/road_defects/weights/best.pt")
print(f"   - Training plots: runs/detect/road_defects/results.png")