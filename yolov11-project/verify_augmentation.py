# verify_augmentation.py
import os
from glob import glob
from PIL import Image

OUT = "final_dataset"   # change if your split used a different name
REPORT = "verify_report.txt"
IMG_EXTS = (".jpg", ".jpeg", ".png")

def is_image_file(p):
    return p.lower().endswith(IMG_EXTS)

def list_classes(folder):
    return sorted([d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))])

def list_images(folder):
    return [p for p in glob(os.path.join(folder, "*")) if is_image_file(p)]

lines = []
ok = True

# check folders exist
for split in ("train", "val", "test"):
    path = os.path.join(OUT, split)
    if not os.path.exists(path):
        lines.append(f"ERROR: missing {path}")
        ok = False
    else:
        classes = list_classes(path)
        lines.append(f"{split} classes ({len(classes)}): {classes}")

# if train exists, compute counts and verify augmentation parity
train_path = os.path.join(OUT, "train")
if os.path.exists(train_path):
    classes = list_classes(train_path)
    counts = {}
    unreadable = []
    aug_present = {}
    for cls in classes:
        cls_folder = os.path.join(train_path, cls)
        imgs = list_images(cls_folder)
        counts[cls] = len(imgs)
        aug_present[cls] = any(os.path.basename(p).startswith("aug_") for p in imgs)
        # try opening a few images to ensure they are valid
        sample = imgs[:5]
        for im in sample:
            try:
                Image.open(im).verify()
            except Exception as e:
                unreadable.append((im, str(e)))
    max_count = max(counts.values()) if counts else 0
    lines.append("\nTrain counts per class:")
    for cls, c in counts.items():
        lines.append(f"  {cls}: {c} (has_aug={aug_present[cls]})")
    lines.append(f"Target (max) = {max_count}")

    # check parity
    parity_ok = all(c == max_count for c in counts.values())
    if parity_ok:
        lines.append("PASS: All train classes balanced to max_count.")
    else:
        lines.append("FAIL: Train classes NOT balanced. Differences:")
        for cls, c in counts.items():
            lines.append(f"  {cls}: {c} (diff {max_count-c})")
        ok = False

    if unreadable:
        lines.append("\nWARNING: Some images could not be opened (first 5 shown):")
        for im, err in unreadable[:5]:
            lines.append(f"  {im}: {err}")
        ok = False
else:
    lines.append(f"ERROR: {train_path} not found.")
    ok = False

# check dataset.yaml
yaml_path = os.path.join(OUT, "dataset.yaml")
if os.path.exists(yaml_path):
    lines.append(f"\ndataset.yaml found: {yaml_path}")
else:
    lines.append("\nWARNING: dataset.yaml not found under final_dataset/ — training scripts may need it.")
    ok = False

# write report
with open(REPORT, "w") as f:
    f.write("\n".join(lines))

status = "OK" if ok else "PROBLEMS"
print("Verification status:", status)
print("\n".join(lines))
print(f"\nReport written to {REPORT}")
