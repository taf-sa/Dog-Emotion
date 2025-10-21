import os
import numpy as np
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

IMG_SIZE = (224, 224)
class_names = ['angry', 'happy', 'sad', 'scared']


app = Flask(__name__)

model_base = load_model("best_model_efficientnet.h5")
model_finetuned = load_model("efficientnet_finetuned.keras")

def predict_emotion(img_path, model):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = preprocess_input(x)
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)
    class_index = np.argmax(preds[0])
    confidence = float(preds[0][class_index])
    return class_names[class_index], confidence

@app.route("/", methods=["GET", "POST"])
def index():
    result_base = None
    result_fine = None

    if request.method == "POST":
        file = request.files['image']
        if file:
            path = os.path.join("static", file.filename)
            file.save(path)

            emotion_base, conf_base = predict_emotion(path, model_base)
            emotion_fine, conf_fine = predict_emotion(path, model_finetuned)

            result_base = f" {emotion_base} ({conf_base*100:.1f}%)"
            result_fine = f" {emotion_fine} ({conf_fine*100:.1f}%)"

            return render_template("index.html", image_path=path, result_base=result_base, result_fine=result_fine)
    return render_template("index.html")
if __name__ == "__main__":
    app.run(debug=True)
