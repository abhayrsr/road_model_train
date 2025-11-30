# Road Defects Detection Model

YOLO-based object detection model for identifying road defects including potholes, cracks, and other road surface issues.

## 📊 Dataset Summary

- **Total Images**: 994
  - Training: 644 images (1,082 objects)
  - Validation: 160 images (311 objects)
  - Testing: 190 images
  
- **Classes** (5):
  1. Alligator Crack
  2. Longitudinal Crack
  3. Other Corruption
  4. Pothole
  5. Transverse Crack

## 🗂️ Project Structure

```
road_model_train/
├── dataset/                    # YOLO format dataset (auto-generated)
│   ├── data.yaml              # Dataset configuration
│   ├── train/                 # Training set
│   │   ├── images/            # 644 images
│   │   └── labels/            # YOLO format annotations
│   ├── valid/                 # Validation set
│   │   ├── images/            # 160 images
│   │   └── labels/
│   └── test/                  # Test set
│       ├── images/            # 190 images
│       └── labels/
│
├── train/                     # Original dataset (Supervisely format)
│   ├── ann/                   # JSON annotations
│   └── img/                   # Images
│
├── test/                      # Original test dataset
│   ├── ann/
│   └── img/
│
├── main.py                    # Training script
├── convert_to_yolo.py         # JSON to YOLO converter
└── runs/                      # Training outputs and results

```

## 🚀 Quick Start

### Option 1: Train on Google Colab (Recommended - FREE GPU!)

**Why Colab?** Train in 30-60 minutes instead of 1-2 days on CPU!

**Steps:**
1. Upload `dataset` folder to Google Drive
2. Follow the guide: **[COLAB_TRAINING_GUIDE.md](COLAB_TRAINING_GUIDE.md)**
3. Or use the simple script: `colab_train.py`

**Quick Colab Setup:**
- Open [Google Colab](https://colab.research.google.com)
- Enable GPU (Runtime → Change runtime type → GPU)
- Upload `colab_train.py` and run it!

See **[COLAB_TRAINING_GUIDE.md](COLAB_TRAINING_GUIDE.md)** for complete instructions.

---

### Option 2: Train Locally on CPU

### 1. Dataset Conversion (Already Done!)

Your dataset has been converted from Supervisely JSON format to YOLO format:

```bash
python convert_to_yolo.py
```

### 2. Train the Model

```bash
# Start training (on CPU - will take 1-2 days for 100 epochs)
python main.py
```

**Training Parameters:**
- Model: YOLOv11n (nano - smallest/fastest)
- Epochs: 100
- Image Size: 640x640
- Batch Size: 16
- Device: CPU
- Augmentation: Enabled

### 3. Monitor Training

Training results are saved in `runs/detect/road_defects/`:
- `weights/best.pt` - Best model checkpoint
- `weights/last.pt` - Last epoch checkpoint
- `results.png` - Training curves
- `confusion_matrix.png` - Class confusion matrix

### 4. Use the Trained Model

```python
from ultralytics import YOLO

# Load trained model
model = YOLO('runs/detect/road_defects/weights/best.pt')

# Predict on new images
results = model.predict('path/to/image.jpg', conf=0.5)

# Predict on folder
results = model.predict('path/to/images/', save=True)
```

## 💻 Hardware Requirements

### Current Setup:
- CPU: 6 cores
- RAM: 16 GB
- No GPU

### Expected Training Time:
- ~1-2 days for 100 epochs on CPU
- ~30-60 minutes on GPU (if available)

### Speedup Options:
1. **Use Google Colab** (Free GPU):
   - Upload this project to Google Drive
   - Open Colab, mount Drive
   - Run training on free T4 GPU
   
2. **Reduce epochs** for testing:
   ```python
   model.train(data="dataset/data.yaml", epochs=20)  # Quick test
   ```

3. **Use smaller batch size** if running out of RAM:
   ```python
   model.train(data="dataset/data.yaml", batch=8)
   ```

## 📈 Expected Performance

With 994 images and proper training:
- **mAP@50**: ~75-85%
- **Good for**: Prototype, demo, pilot deployment
- **Production quality**: May need 1500-2000 images

## 🔄 Improving the Model

### 1. Add More Data
- Collect more images of under-performing classes
- Focus on edge cases where model fails

### 2. Longer Training
```python
model.train(data="dataset/data.yaml", epochs=200)
```

### 3. Larger Model
```python
model = YOLO("yolo11s.pt")  # Small (more accurate, slower)
# or
model = YOLO("yolo11m.pt")  # Medium (even more accurate)
```

### 4. Data Augmentation
Already enabled, but you can customize in `data.yaml`:
```yaml
# Add to data.yaml
augment: true
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 15
translate: 0.1
scale: 0.5
```

## 🎯 Next Steps

1. ✅ Dataset converted to YOLO format
2. ✅ Training script ready
3. ⏳ Train model (start with: `python main.py`)
4. 📊 Evaluate results
5. 🔄 Iterate and improve

## 🐛 Troubleshooting

### Out of Memory Error
Reduce batch size:
```python
model.train(data="dataset/data.yaml", batch=8)  # or even batch=4
```

### Training Too Slow
- Use Google Colab for GPU training
- Reduce epochs for testing: `epochs=20`
- Use smaller model: `yolo11n.pt` (already using)

### Poor Accuracy
- Train longer (more epochs)
- Add more diverse training data
- Check class balance
- Review annotation quality

## 📚 Resources

- **Ultralytics Docs**: https://docs.ultralytics.com
- **YOLO Training Tips**: https://docs.ultralytics.com/modes/train/
- **Model Export**: https://docs.ultralytics.com/modes/export/

## 📝 Notes

- This dataset contains road images from China (drone footage)
- Test set has 0 annotations - you may want to annotate them or use them for real-world testing
- Model trained on CPU - for production, consider GPU inference for real-time detection
- Company data security: Original dataset is in local folders, not uploaded to cloud

## 🤝 Contributing

To improve the dataset:
1. Collect more images
2. Use LabelImg to annotate: `pip install labelImg && labelImg`
3. Re-run conversion script
4. Re-train model

---

**Status**: ✅ Ready to train!
**Last Updated**: Nov 30, 2025

