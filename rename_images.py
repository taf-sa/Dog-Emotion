import os
from PIL import Image
import uuid

base_path = "data"

for label in os.listdir(base_path):
    label_path = os.path.join(base_path, label)
    if not os.path.isdir(label_path):
        continue

    print(f"🔁 Étape 1 : noms temporaires dans {label}/")

    temp_names = []
    for filename in os.listdir(label_path):
        file_path = os.path.join(label_path, filename)
        if not os.path.isfile(file_path):
            continue

      
        try:
            with Image.open(file_path) as img:
                img.verify()
        except Exception:
            print(f"Image ignorée (non valide) : {filename}")
            continue

       
        ext = os.path.splitext(filename)[-1].lower()
        temp_name = f"temp_{uuid.uuid4().hex}{ext}"
        temp_path = os.path.join(label_path, temp_name)
        os.rename(file_path, temp_path)
        temp_names.append(temp_name)

    print(f" Étape 2 : renommage final dans {label}/")

    temp_names.sort()
    for idx, temp_name in enumerate(temp_names, start=1):
        ext = os.path.splitext(temp_name)[-1].lower()
        new_name = f"{label}_{idx}{ext}"
        os.rename(
            os.path.join(label_path, temp_name),
            os.path.join(label_path, new_name)
        )
