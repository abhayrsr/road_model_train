#!/usr/bin/env python3
"""
Quick test script - Simple and easy to modify
"""

from ultralytics import YOLO

# ============= CONFIGURATION =============
MODEL_PATH = "best.pt"
IMAGE_PATH = "20251117125733_000021A_0001_image_24.jpg"  # Change this!
CONFIDENCE = 0.1 # Lower = more detections, Higher = fewer but more certain
# =========================================

print("🚀 Loading model...")
model = YOLO("best.pt")

print(f"🔍 Testing on: {IMAGE_PATH}")
print(f"   Confidence threshold: {CONFIDENCE}")

# Run prediction
results = model.predict(
    source=IMAGE_PATH,
    conf=CONFIDENCE,
    save=True,  # Save result image
    show=True  # Set to True to display (if you have display)
)

# Show results
result = results[0]
print(f"\n✅ Found {len(result.boxes)} defect(s)!\n")

for i, box in enumerate(result.boxes, 1):
    class_name = model.names[int(box.cls[0])]
    confidence = float(box.conf[0])
    print(f"{i}. {class_name}: {confidence:.1%} confident")

print(f"\n💾 Result saved to: runs/detect/predict/")
print("\nDone! ✨")

