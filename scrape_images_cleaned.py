import os
from icrawler.builtin import BingImageCrawler
from PIL import Image, UnidentifiedImageError

keywords_per_class = {
    "angry": ["angry dog face", "dog angry expression"],
    "happy": ["happy dog face", "dog smiling"],
    "sad": ["sad dog face", "dog crying"],
    "scared": ["scared dog face", "dog fear expression"]
}

output_dir = "dataset_raw"
images_per_keyword = 50

def scrape_images():
    for emotion, keywords in keywords_per_class.items():
        emotion_dir = os.path.join(output_dir, emotion)
        os.makedirs(emotion_dir, exist_ok=True)
        print(f" Téléchargement pour : {emotion}")

        crawler = BingImageCrawler(storage={"root_dir": emotion_dir})

        for keyword in keywords:
            crawler.crawl(keyword=keyword, max_num=images_per_keyword)


def clean_images():
    print(" Nettoyage des images...")
    valid_exts = [".jpg", ".jpeg", ".png", ".bmp"]

    for root, _, files in os.walk(output_dir):
        for file in files:
            path = os.path.join(root, file)
            ext = os.path.splitext(file)[-1].lower()

            if ext not in valid_exts:
                os.remove(path)
                print(f" Format non supporté supprimé : {path}")
                continue

            try:
                img = Image.open(path)
                img.load()
                img.close()
            except (UnidentifiedImageError, OSError, SyntaxError):
                os.remove(path)
                print(f" Image corrompue supprimée : {path}")


if __name__ == "__main__":
    scrape_images()
    clean_images()
    print(" Téléchargement et nettoyage terminés !")
