from bing_image_downloader import downloader
import os
import shutil

labels_queries = {
    "happy": ["happy dog", "smiling dog", "chien heureux", "perro feliz"],
    "sad": ["sad dog", "crying dog", "chien triste", "perro triste"],
    "angry": ["angry dog", "aggressive dog", "chien en colère", "perro enojado"],
    "scared": ["scared dog", "fearful dog", "chien effrayé", "perro asustado"]
}

output_dir = "data"

for label, queries in labels_queries.items():
    label_folder = os.path.join(output_dir, label)
    os.makedirs(label_folder, exist_ok=True)
    img_count = len(os.listdir(label_folder))

    for query in queries:
        print(f"Scraping: {query}")
        downloader.download(query, limit=20, output_dir='temp_data',
                            adult_filter_off=True, force_replace=True, timeout=60)

        query_folder = os.path.join("temp_data", query)
        if not os.path.exists(query_folder):
            continue

        for fname in os.listdir(query_folder):
            ext = os.path.splitext(fname)[-1]
            new_name = f"{label}_{img_count + 1}{ext}"
            src = os.path.join(query_folder, fname)
            dst = os.path.join(label_folder, new_name)
            shutil.move(src, dst)
            img_count += 1

        shutil.rmtree(query_folder, ignore_errors=True)


shutil.rmtree("temp_data", ignore_errors=True)
