import os
import re


data_root = "dataset_clean/train"
valid_exts = [".jpg", ".jpeg", ".png", ".bmp"]

def clean_and_rename_all():
    for emotion in os.listdir(data_root):
        class_dir = os.path.join(data_root, emotion)
        if not os.path.isdir(class_dir):
            continue

        print(f" Traitement : {emotion}")
        files = [f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))]

        for f in files:
            ext = os.path.splitext(f)[-1].lower()
            if ext not in valid_exts:
                os.remove(os.path.join(class_dir, f))
                print(f" Supprimé : {f}")

     
        files = sorted([f for f in os.listdir(class_dir) if os.path.splitext(f)[-1].lower() in valid_exts])


        for idx, f in enumerate(files):
            ext = os.path.splitext(f)[-1].lower()
            new_name = f"{emotion}_{idx+1:03d}{ext}"
            src = os.path.join(class_dir, f)
            dst = os.path.join(class_dir, new_name)
            os.rename(src, dst)
            print(f" {f} → {new_name}")

    print("Renommage propre et nettoyage terminés !")
if __name__ == "__main__":
    clean_and_rename_all()
