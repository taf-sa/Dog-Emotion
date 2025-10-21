import os
import shutil
import random

input_dir = "data"         
output_dir = "dataset"
splits = ['train', 'val', 'test']
ratios = [0.7, 0.2, 0.1]

# Création des dossiers
for split in splits:
    for label in os.listdir(input_dir):
        os.makedirs(os.path.join(output_dir, split, label), exist_ok=True)

# Répartition des images
for label in os.listdir(input_dir):
    label_dir = os.path.join(input_dir, label)
    images = [f for f in os.listdir(label_dir) if os.path.isfile(os.path.join(label_dir, f))]
    random.shuffle(images)

    total = len(images)
    n_train = int(ratios[0] * total)
    n_val = int(ratios[1] * total)

    for i, img_name in enumerate(images):
        src = os.path.join(label_dir, img_name)
        if i < n_train:
            dst = os.path.join(output_dir, 'train', label, img_name)
        elif i < n_train + n_val:
            dst = os.path.join(output_dir, 'val', label, img_name)
        else:
            dst = os.path.join(output_dir, 'test', label, img_name)

        shutil.copy2(src, dst)
