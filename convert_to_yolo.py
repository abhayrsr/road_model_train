#!/usr/bin/env python3
"""
Convert Supervisely JSON format to YOLO format
For road defects dataset (train and test folders)
"""

import json
import os
import shutil
from pathlib import Path
from collections import Counter

def convert_supervisely_to_yolo(train_dir, test_dir, output_dir="dataset", val_split=0.2):
    """
    Convert Supervisely format JSON annotations to YOLO format
    
    Args:
        train_dir: Path to train folder (contains ann/ and img/)
        test_dir: Path to test folder (contains ann/ and img/)
        output_dir: Output directory for YOLO dataset
        val_split: Fraction of train data to use for validation
    """
    print("="*60)
    print("Converting Supervisely JSON to YOLO Format")
    print("="*60)
    
    # Create output directories
    for split in ['train', 'valid', 'test']:
        os.makedirs(f"{output_dir}/{split}/images", exist_ok=True)
        os.makedirs(f"{output_dir}/{split}/labels", exist_ok=True)
    
    # Collect all class names
    print("\n📊 Analyzing classes...")
    all_classes = set()
    
    # Scan train annotations
    train_ann_dir = os.path.join(train_dir, 'ann')
    for json_file in os.listdir(train_ann_dir):
        if not json_file.endswith('.json'):
            continue
        with open(os.path.join(train_ann_dir, json_file), 'r') as f:
            data = json.load(f)
            for obj in data.get('objects', []):
                all_classes.add(obj['classTitle'])
    
    # Create sorted class mapping
    class_names = sorted(list(all_classes))
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    
    print(f"\nFound {len(class_names)} classes:")
    for idx, name in enumerate(class_names):
        print(f"  {idx}: {name}")
    
    # Process train split (will be split into train + valid)
    print(f"\n📁 Processing training data...")
    train_ann_files = [f for f in os.listdir(train_ann_dir) if f.endswith('.json')]
    
    # Split train into train + valid
    import random
    random.seed(42)
    random.shuffle(train_ann_files)
    
    val_count = int(len(train_ann_files) * val_split)
    valid_files = train_ann_files[:val_count]
    train_files = train_ann_files[val_count:]
    
    print(f"  Train: {len(train_files)} images")
    print(f"  Valid: {len(valid_files)} images")
    
    # Convert train split
    stats_train = process_split(
        ann_dir=train_ann_dir,
        img_dir=os.path.join(train_dir, 'img'),
        ann_files=train_files,
        output_dir=output_dir,
        split='train',
        class_to_id=class_to_id
    )
    
    # Convert valid split
    stats_valid = process_split(
        ann_dir=train_ann_dir,
        img_dir=os.path.join(train_dir, 'img'),
        ann_files=valid_files,
        output_dir=output_dir,
        split='valid',
        class_to_id=class_to_id
    )
    
    # Process test split
    print(f"\n📁 Processing test data...")
    test_ann_dir = os.path.join(test_dir, 'ann')
    test_ann_files = [f for f in os.listdir(test_ann_dir) if f.endswith('.json')]
    print(f"  Test: {len(test_ann_files)} images")
    
    stats_test = process_split(
        ann_dir=test_ann_dir,
        img_dir=os.path.join(test_dir, 'img'),
        ann_files=test_ann_files,
        output_dir=output_dir,
        split='test',
        class_to_id=class_to_id
    )
    
    # Create data.yaml
    yaml_path = create_data_yaml(output_dir, class_names)
    
    # Print summary
    print("\n" + "="*60)
    print("✅ Conversion Complete!")
    print("="*60)
    print(f"\n📊 Dataset Summary:")
    print(f"  Train:      {len(train_files)} images, {stats_train['total_objects']} objects")
    print(f"  Validation: {len(valid_files)} images, {stats_valid['total_objects']} objects")
    print(f"  Test:       {len(test_ann_files)} images, {stats_test['total_objects']} objects")
    print(f"  Total:      {len(train_files) + len(valid_files) + len(test_ann_files)} images")
    
    print(f"\n📁 Output Directory: {os.path.abspath(output_dir)}")
    print(f"📄 Config File: {yaml_path}")
    
    print(f"\n🚀 Ready to train!")
    print(f"   model = YOLO('yolo11n.pt')")
    print(f"   model.train(data='{yaml_path}', epochs=100)")
    
    return yaml_path


def process_split(ann_dir, img_dir, ann_files, output_dir, split, class_to_id):
    """Process a single split (train, valid, or test)"""
    stats = {'total_objects': 0, 'class_counts': Counter()}
    
    for json_file in ann_files:
        # Load JSON annotation
        json_path = os.path.join(ann_dir, json_file)
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Get image filename
        img_name = json_file.replace('.json', '')
        img_path = os.path.join(img_dir, img_name)
        
        # Check if image exists
        if not os.path.exists(img_path):
            print(f"⚠️  Warning: Image not found: {img_name}")
            continue
        
        # Copy image
        dst_img = f"{output_dir}/{split}/images/{img_name}"
        shutil.copy(img_path, dst_img)
        
        # Get image dimensions
        img_width = data['size']['width']
        img_height = data['size']['height']
        
        # Create YOLO label file
        txt_name = Path(img_name).stem + '.txt'
        txt_path = f"{output_dir}/{split}/labels/{txt_name}"
        
        with open(txt_path, 'w') as f:
            for obj in data.get('objects', []):
                if obj['geometryType'] != 'rectangle':
                    continue
                
                # Get class
                class_name = obj['classTitle']
                class_id = class_to_id[class_name]
                
                # Get bounding box coordinates
                # points.exterior: [[x1, y1], [x2, y2]]
                x1, y1 = obj['points']['exterior'][0]
                x2, y2 = obj['points']['exterior'][1]
                
                # Convert to YOLO format (normalized x_center, y_center, width, height)
                x_center = ((x1 + x2) / 2) / img_width
                y_center = ((y1 + y2) / 2) / img_height
                width = abs(x2 - x1) / img_width
                height = abs(y2 - y1) / img_height
                
                # Write to file
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                
                # Update stats
                stats['total_objects'] += 1
                stats['class_counts'][class_name] += 1
    
    return stats


def create_data_yaml(output_dir, class_names):
    """Create data.yaml configuration file"""
    yaml_content = f"""# Road Defects Dataset
# Auto-generated from Supervisely JSON format

# Paths
path: {os.path.abspath(output_dir)}
train: train/images
val: valid/images
test: test/images

# Classes
nc: {len(class_names)}
names: {class_names}
"""
    
    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    return yaml_path


def main():
    """Main function"""
    # Paths
    train_dir = "train"
    test_dir = "test"
    output_dir = "dataset"
    
    # Check if directories exist
    if not os.path.exists(train_dir):
        print(f"❌ Error: Train directory not found: {train_dir}")
        return
    
    if not os.path.exists(test_dir):
        print(f"❌ Error: Test directory not found: {test_dir}")
        return
    
    # Convert
    yaml_path = convert_supervisely_to_yolo(
        train_dir=train_dir,
        test_dir=test_dir,
        output_dir=output_dir,
        val_split=0.2  # Use 20% of train for validation
    )
    
    print(f"\n✨ Success! Your YOLO dataset is ready.")
    print(f"   Start training with: python main.py")


if __name__ == "__main__":
    main()

