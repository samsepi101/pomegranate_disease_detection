import os
import shutil
import random
import uuid
from glob import glob
import cv2
import albumentations as A

# ---------------- CONFIG ----------------
ROOT = "pomegranate_dataset"   # your original dataset
OUT = "final_dataset"          # output folder
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
SEED = 42
IMG_EXTS = (".jpg", ".jpeg", ".png")

# ---- SAFE AUGMENTATIONS (all versions supported) ----
augment = A.Compose([
    A.Affine(
        rotate=(-18, 18),
        scale=(0.9, 1.1),
        shear=(-8, 8),
        p=0.7
    ),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.GaussNoise(p=0.15),
])

random.seed(SEED)

def is_image(p):
    return p.lower().endswith(IMG_EXTS)

def mkdir(p):
    os.makedirs(p, exist_ok=True)

def list_imgs(folder):
    return [x for x in glob(os.path.join(folder, "*")) if is_image(x)]

# make splits
for s in ("train", "val", "test"):
    mkdir(os.path.join(OUT, s))

classes = [d for d in sorted(os.listdir(ROOT)) if os.path.isdir(os.path.join(ROOT, d))]
print("Classes:", classes)

class_files = {cls: list_imgs(os.path.join(ROOT, cls)) for cls in classes}

# ---------- SPLIT ----------
train_files = {}
val_files = {}
test_files = {}

for cls, imgs in class_files.items():
    random.shuffle(imgs)
    n = len(imgs)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    n_test = n - n_train - n_val

    train_files[cls] = imgs[:n_train]
    val_files[cls] = imgs[n_train:n_train+n_val]
    test_files[cls] = imgs[n_train+n_val:]

    print(f"{cls}: train={len(train_files[cls])}  val={len(val_files[cls])}  test={len(test_files[cls])}")

# ---------- COPY ----------
for cls in classes:
    for split, files in zip(["train", "val", "test"], [train_files[cls], val_files[cls], test_files[cls]]):
        out_dir = os.path.join(OUT, split, cls)
        mkdir(out_dir)
        for f in files:
            shutil.copy(f, os.path.join(out_dir, os.path.basename(f)))

# ---------- BALANCE TRAIN ----------
train_counts = {cls: len(list_imgs(os.path.join(OUT, "train", cls))) for cls in classes}
max_count = max(train_counts.values())
print("\nBalancing to:", max_count)

for cls in classes:
    cls_folder = os.path.join(OUT, "train", cls)
    curr_list = train_files[cls]
    curr_count = train_counts[cls]
    needed = max_count - curr_count

    if needed <= 0:
        continue

    print(f"Augmenting {cls}: need {needed}")

    for i in range(needed):
        src = random.choice(curr_list)
        img = cv2.imread(src)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        aug_img = augment(image=img)["image"]
        aug_img = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)

        out_path = os.path.join(cls_folder, f"aug_{uuid.uuid4().hex[:6]}_{i}.jpg")
        cv2.imwrite(out_path, aug_img)

# ---------- WRITE YAML ----------
yaml_path = os.path.join(OUT, "dataset.yaml")
with open(yaml_path, "w") as f:
    f.write(f"path: {OUT}\n")
    f.write("train: train\nval: val\ntest: test\n\nnames:\n")
    for i, cls in enumerate(classes):
        f.write(f"  {i}: {cls}\n")

print("\n✅ DONE! final_dataset/ created with balance + split")
