import os
import cv2
import numpy as np
from PIL import Image
dataset_dir = "dataset_clean/train"
threshold_edges = 100


def is_cartoon_like(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return True

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        if edge_density < 0.01: 

        return False
    except Exception as e:
        print(f"Erreur avec {image_path} : {e}")
        return True

def remove_cartoons():
    total_removed = 0
    for emotion in os.listdir(dataset_dir):
        class_dir = os.path.join(dataset_dir, emotion)
        if not os.path.isdir(class_dir):
            continue

        for file in os.listdir(class_dir):
            path = os.path.join(class_dir, file)
            if not file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue

            if is_cartoon_like(path):
                os.remove(path)
                print(f"🗑️ Supprimé (cartoon détecté) : {path}")
                total_removed += 1

    print(f" Nettoyage terminé. {total_removed} images supprimées.")

if __name__ == "__main__":
    remove_cartoons()