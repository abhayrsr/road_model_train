#!/usr/bin/env python3
"""
Test script for trained road defects detection model
Tests a single image with the trained best.pt model
"""

from ultralytics import YOLO
import sys
import os
from pathlib import Path

def test_single_image(model_path, image_path, conf_threshold=0.5):
    """
    Test the trained model on a single image
    
    Args:
        model_path: Path to best.pt model file
        image_path: Path to image to test
        conf_threshold: Confidence threshold (0-1)
    """
    print("="*60)
    print("Road Defects Detection - Single Image Test")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Error: Model not found at {model_path}")
        return
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return
    
    # Load model
    print(f"\n📦 Loading model from: {model_path}")
    model = YOLO(model_path)
    
    # Show model info
    print(f"✅ Model loaded successfully!")
    print(f"   Classes: {list(model.names.values())}")
    print(f"   Number of classes: {len(model.names)}")
    
    # Run inference
    print(f"\n🔍 Testing on image: {image_path}")
    print(f"   Confidence threshold: {conf_threshold}")
    
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        save=True,
        show_labels=True,
        show_conf=True
    )
    
    # Get results
    result = results[0]
    
    # Print detection results
    print(f"\n📊 Detection Results:")
    print("="*60)
    
    if len(result.boxes) == 0:
        print("❌ No defects detected!")
        print(f"   Try lowering confidence threshold (current: {conf_threshold})")
    else:
        print(f"✅ Found {len(result.boxes)} defect(s):")
        print()
        
        for idx, box in enumerate(result.boxes, 1):
            # Get detection info
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            coords = box.xyxy[0].tolist()
            
            # Print details
            print(f"   {idx}. {class_name.upper()}")
            print(f"      Confidence: {confidence:.2%}")
            print(f"      Location: [{coords[0]:.0f}, {coords[1]:.0f}] to [{coords[2]:.0f}, {coords[3]:.0f}]")
            print()
    
    # Show where results were saved
    save_path = Path(result.path)
    output_dir = save_path.parent
    
    print("="*60)
    print(f"💾 Results saved to: {output_dir}")
    print(f"   Image with detections: {save_path.name}")
    print("="*60)
    
    # Try to display the image (if matplotlib is available)
    try:
        import matplotlib.pyplot as plt
        import matplotlib.image as mpimg
        
        print("\n📷 Displaying result...")
        
        img = mpimg.imread(str(result.path))
        plt.figure(figsize=(12, 8))
        plt.imshow(img)
        plt.axis('off')
        plt.title(f'Detected {len(result.boxes)} defect(s)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        print("\n💡 Tip: Install matplotlib to display images:")
        print("   pip install matplotlib")
    except Exception as e:
        print(f"\n⚠️  Could not display image: {e}")
    
    return results


def main():
    """Main function with command line interface"""
    
    # Default values
    model_path = "best.pt"
    
    # Check command line arguments
    if len(sys.argv) < 2:
        print("\n" + "="*60)
        print("Usage:")
        print("="*60)
        print(f"  python {sys.argv[0]} <image_path> [confidence]")
        print()
        print("Examples:")
        print(f"  python {sys.argv[0]} road_image.jpg")
        print(f"  python {sys.argv[0]} road_image.jpg 0.3")
        print(f"  python {sys.argv[0]} dataset/test/images/China_Drone_000035.jpg")
        print()
        print("Arguments:")
        print("  image_path    : Path to image file to test")
        print("  confidence    : Confidence threshold 0-1 (default: 0.5)")
        print("="*60)
        
        # Try to find a test image
        test_images = [
            "dataset/test/images/China_Drone_000035.jpg",
            "dataset/valid/images/China_Drone_000035.jpg",
            "dataset/train/images/China_Drone_000035.jpg"
        ]
        
        for test_img in test_images:
            if os.path.exists(test_img):
                print(f"\n💡 Found test image: {test_img}")
                print(f"   Running test with this image...\n")
                image_path = test_img
                conf_threshold = 0.5
                break
        else:
            print("\n❌ No image specified and no test images found.")
            print("   Please provide an image path as argument.")
            sys.exit(1)
    else:
        image_path = sys.argv[1]
        conf_threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    
    # Run test
    test_single_image(model_path, image_path, conf_threshold)


if __name__ == "__main__":
    main()

