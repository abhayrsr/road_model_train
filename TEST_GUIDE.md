# 🧪 Testing Your Trained Model

You've successfully trained your model! Now let's test it.

---

## 📁 Test Scripts

| Script | Purpose | Best For |
|--------|---------|----------|
| `quick_test.py` | Simple single image test | Quick checks |
| `test_model.py` | Detailed single image test | Debugging |
| `test_batch.py` | Test multiple images | Evaluation |

---

## 🚀 Quick Start

### Test a Single Image (Easiest)

```bash
python quick_test.py
```

**Edit the file to change:**
- `IMAGE_PATH` - which image to test
- `CONFIDENCE` - detection threshold (0.5 = 50%)

---

## 📋 Detailed Testing

### 1. Test with Full Details

```bash
# Test a specific image
python test_model.py road_image.jpg

# Test with lower confidence (more detections)
python test_model.py road_image.jpg 0.3

# Test an image from test set
python test_model.py dataset/test/images/China_Drone_000035.jpg
```

**Output includes:**
- ✅ Number of defects found
- ✅ Type of each defect
- ✅ Confidence scores
- ✅ Bounding box locations
- ✅ Saved result image

---

### 2. Batch Test (Multiple Images)

```bash
python test_batch.py
```

**Tests all images in `dataset/test/images/` folder**

**Edit the file to customize:**
```python
IMAGES_FOLDER = "dataset/test/images"  # Change folder
CONFIDENCE = 0.5                        # Adjust threshold
MAX_IMAGES = 10                         # Limit number (or None for all)
```

**Output includes:**
- ✅ Results for each image
- ✅ Statistics by defect type
- ✅ Summary of detections

---

## 🎯 Confidence Threshold Guide

The confidence threshold determines how certain the model must be:

| Threshold | Effect | Use When |
|-----------|--------|----------|
| **0.3** | More detections, less certain | Finding all possible defects |
| **0.5** | Balanced (recommended) | General use |
| **0.7** | Fewer detections, more certain | High precision needed |

---

## 📊 Understanding Results

### Example Output:

```
✅ Found 3 defect(s)!

1. pothole: 87% confident
2. longitudinal crack: 76% confident
3. alligator crack: 65% confident
```

**What it means:**
- Model detected 3 road defects
- Most confident about the pothole (87%)
- Least confident about alligator crack (65%)

---

## 💾 Where Results Are Saved

All test results are automatically saved to:

```
runs/detect/predict/
├── image1.jpg      # Result with bounding boxes
├── image2.jpg
└── ...
```

Each run creates a new numbered folder: `predict/`, `predict2/`, `predict3/`, etc.

---

## 🔍 Testing Different Image Types

### Test Your Own Images

```bash
# Local image
python test_model.py /path/to/your/road_photo.jpg

# Downloaded image
python test_model.py ~/Downloads/road_damage.jpg
```

### Test From Dataset

```bash
# Test set images
python test_model.py dataset/test/images/China_Drone_000035.jpg

# Validation set images
python test_model.py dataset/valid/images/India_006569.jpg

# Training set images (should perform well!)
python test_model.py dataset/train/images/China_Drone_000041.jpg
```

---

## 🐛 Troubleshooting

### No Detections Found

**Try lowering confidence:**
```bash
python test_model.py road_image.jpg 0.3
```

**Or check if image has defects:**
- Model trained on drone footage of roads
- Works best on similar images
- May not detect on very different image types

---

### "Model not found" Error

**Make sure `best.pt` is in the same folder:**
```bash
ls best.pt  # Should show the file
```

**Or specify full path in scripts:**
```python
MODEL_PATH = "/home/user/dev/road_model_train/best.pt"
```

---

### Too Many False Positives

**Increase confidence threshold:**
```bash
python test_model.py road_image.jpg 0.7
```

---

## 📸 Example Commands

```bash
# Quick test with default image
python quick_test.py

# Test specific image with details
python test_model.py dataset/test/images/China_Drone_000035.jpg

# Test with lower threshold
python test_model.py my_road.jpg 0.3

# Test first 10 images in test set
python test_batch.py

# Test all validation images (edit test_batch.py first)
# Change IMAGES_FOLDER = "dataset/valid/images"
python test_batch.py
```

---

## 🎨 Viewing Results

### Method 1: Check saved images
```bash
# Open results folder
xdg-open runs/detect/predict/

# Or list results
ls -lh runs/detect/predict/
```

### Method 2: Use matplotlib (in script)
```python
from ultralytics import YOLO
from PIL import Image

model = YOLO('best.pt')
results = model('road.jpg')
results[0].show()  # Opens image viewer
```

### Method 3: Image viewer
```bash
# View result with default image viewer
eog runs/detect/predict/road.jpg
# or
feh runs/detect/predict/road.jpg
```

---

## 🚀 Next Steps

1. ✅ Test on images from test set
2. ✅ Try your own road images
3. ✅ Adjust confidence threshold
4. ✅ Check model performance
5. ✅ Deploy if results are good!

---

## 💡 Tips

- **Start with test set images** - see how model performs on held-out data
- **Try different confidence levels** - find the sweet spot for your use case
- **Test diverse images** - different roads, weather, angles
- **Check false positives** - are detections accurate?
- **Check false negatives** - are defects being missed?

---

**Happy Testing! 🎉**

Your model is trained and ready to detect road defects!

