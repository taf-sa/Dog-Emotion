import os
from PIL import Image

root_dir = "dataset"
valid_exts = [".jpg", ".jpeg", ".png", ".bmp"]
converted = 0
deleted = 0

for split in ["train", "val", "test"]:
    for label in os.listdir(os.path.join(root_dir, split)):
        folder = os.path.join(root_dir, split, label)
        if not os.path.isdir(folder):
            continue

        for fname in os.listdir(folder):
            path = os.path.join(folder, fname)
            ext = os.path.splitext(fname)[-1].lower()

            if ext not in valid_exts:
                print(f"🗑️ Supprimé (mauvaise extension) : {path}")
                os.remove(path)
                deleted += 1
                continue

            try:
                with Image.open(path) as img:
                    rgb_img = img.convert("RGB")
                    new_path = os.path.splitext(path)[0] + ".jpg"
                    rgb_img.save(new_path, format="JPEG")
                    if path != new_path:
                        os.remove(path)
                        converted += 1
            except Exception as e:
                print(f" Supprimé (corrompu) : {path}")
                os.remove(path)
                deleted += 1

print(f"\n Nettoyage terminé : {converted} images converties, {deleted} supprimées.")
