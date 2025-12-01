#!/usr/bin/env python3
"""
Batch test script - Test multiple images at once
"""

from ultralytics import YOLO
import os
from pathlib import Path

# ============= CONFIGURATION =============
MODEL_PATH = "best.pt"
IMAGES_FOLDER = "dataset/test/images"  # Folder with images to test
CONFIDENCE = 0.5
MAX_IMAGES = 10  # Test only first N images (set to None for all)
# =========================================

def test_batch(model_path, images_folder, conf_threshold, max_images=None):
    """Test model on multiple images"""
    
    print("="*60)
    print("Batch Testing - Road Defects Detection")
    print("="*60)
    
    # Load model
    print(f"\n📦 Loading model: {model_path}")
    model = YOLO(model_path)
    print(f"✅ Model loaded!")
    
    # Get image files
    if os.path.isdir(images_folder):
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(Path(images_folder).glob(ext))
        
        if max_images:
            image_files = image_files[:max_images]
    else:
        print(f"❌ Folder not found: {images_folder}")
        return
    
    if not image_files:
        print(f"❌ No images found in {images_folder}")
        return
    
    print(f"\n🔍 Testing {len(image_files)} images...")
    print(f"   Confidence threshold: {conf_threshold}")
    print()
    
    # Run batch prediction
    results = model.predict(
        source=images_folder,
        conf=conf_threshold,
        save=True,
        stream=True,  # Process one by one
        verbose=False
    )
    
    # Collect statistics
    total_detections = 0
    images_with_detects = 0
    detection_counts = {name: 0 for name in model.names.values()}
    
    print("Results:")
    print("-" * 60)
    
    for idx, result in enumerate(results, 1):
        image_name = Path(result.path).name
        num_detections = len(result.boxes)
        
        if num_detections > 0:
            images_with_detects += 1
            total_detections += num_detections
            
            # Count by class
            for box in result.boxes:
                class_name = model.names[int(box.cls[0])]
                detection_counts[class_name] += 1
            
            print(f"{idx:3d}. {image_name:40s} → {num_detections} defect(s)")
        else:
            print(f"{idx:3d}. {image_name:40s} → No defects")
    
    # Summary
    print("="*60)
    print("Summary:")
    print("="*60)
    print(f"Total images tested:     {len(image_files)}")
    print(f"Images with defects:     {images_with_detects}")
    print(f"Images without defects:  {len(image_files) - images_with_detects}")
    print(f"Total defects found:     {total_detections}")
    print()
    print("Detections by class:")
    for class_name, count in detection_counts.items():
        if count > 0:
            print(f"  - {class_name:25s}: {count}")
    
    print("="*60)
    print(f"💾 Results saved to: runs/detect/predict/")
    print("="*60)


if __name__ == "__main__":
    test_batch(MODEL_PATH, IMAGES_FOLDER, CONFIDENCE, MAX_IMAGES)

