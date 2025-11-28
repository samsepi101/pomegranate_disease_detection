
# Pomegranate Disease Detection

This repository contains a **YOLOv11 classification project** for detecting pomegranate fruit diseases and a **Flutter app** to run the model on-device using TFLite.

> **Note:** Build artifacts, dataset folders, and old weights have been removed from this repository to reduce size. Flutter will regenerate the necessary build folders when you run the app.

---

## Project Structure

### yolov11-project
Contains the training scripts and YOLOv11 model weights:

- `train_model.ipynb` - Notebook for training the model
- `split_balance.py` - Script for dataset split and balancing
- `verify_augmentation.py` - Script to verify augmentations
- `yolo11n-cls.pt`, `yolo11n.pt`, `yolo11s-cls.pt` - Pretrained YOLOv11 weights
- Sample images for each class (healthy and diseased)

### pomograde_app
Flutter app to run the TFLite model:

- `assets/model.tflite` - Exported YOLOv11 TFLite model
- `lib/` - Flutter application source code
- Platform folders (`android/`, `ios/`, `windows/`, `web/`, `linux/`, `macos/`)  
- `pubspec.yaml` - Flutter dependencies

> **Note:** Build folders (`build/`, `.android/`, `.ios/`) have been removed. Running `flutter pub get` and `flutter run` will regenerate them automatically.

---

## Dataset

The datasets are **not included** due to size restrictions. Obtain them from Kaggle:

[Pomegranate Fruit Diseases Dataset](https://www.kaggle.com/datasets/sujaykapadnis/pomegranate-fruit-diseases-dataset)

**Suggested Augmentation:**

- Horizontal and vertical flips  
- Random rotation (±15°)  
- Brightness/contrast adjustments  
- Color jitter, cropping, blur, Gaussian noise  

Place your dataset inside:

```
yolov11-project/datasets/
```

---

## YOLOv11 Training Instructions

```python
from ultralytics import YOLO

model = YOLO("yolo11s-cls.pt")
model.train(
    data="yolov11-project/datasets",
    epochs=120,
    imgsz=320,
    augment=True
)
```

- `epochs` can be increased for better accuracy  
- `augment=True` applies standard data augmentation  

---

## Flutter App Usage

1. Make sure `assets/model.tflite` is present in the Flutter project.  
2. Run the app:

```bash
cd pomograde_app
flutter pub get
flutter run
```

- The app runs fully **on-device**, enabling offline usage.  
- You can select images and get disease classification results instantly.  
- Build folders will be automatically generated when you run the app.

---

## Notes

- This repository **does not include datasets** or large training outputs.  
- Flutter build artifacts have been removed to reduce repo size.  
- Flutter SDK must be installed to run the app.
