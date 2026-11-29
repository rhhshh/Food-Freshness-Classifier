from pathlib import Path
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model

HERE = Path(__file__).parent
WEIGHTS = HERE / "classifier_lr0.001.npz"   # <- your best run (highest val accuracy)
TEST_DIR = HERE / "Test"
SAMPLE = TEST_DIR / "01.jpg"
EXTS = {".jpg", ".jpeg", ".png"}

# Folder-name typos -> ground_truth.csv names (capsicum merged into bell pepper, as in the test set)
NAME_FIXES = {"bittergroud": "bittergourd", "capciscum": "bellpepper", "capsicum": "bellpepper"}


def load_model():
    """Rebuild MobileNetV2 with ImageNet weights from Keras, then load our trained classifier layer."""
    saved = np.load(WEIGHTS, allow_pickle=False)
    class_names = [str(c) for c in saved["class_names"]]   # same order the model was trained with

    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    inputs = Input(shape=(224, 224, 3))
    x = preprocess_input(inputs)
    x = base(x, training=False)
    x = GlobalAveragePooling2D()(x)
    out = Dense(len(class_names), activation="softmax", name="classifier")(x)
    model = Model(inputs, out)
    model.get_layer("classifier").set_weights([saved["W"], saved["b"]])
    return model, class_names


def to_labels(class_name):
    """'fruit_apple_RottenApple' -> ('fruit', 'apple', 'not fresh'); 'bread_FreshBread' -> ('bread', 'bread', 'fresh')."""
    parts = class_name.split("_")
    group = parts[0]
    food = parts[1] if len(parts) == 3 else parts[0]
    food = NAME_FIXES.get(food, food)
    freshness = "fresh" if parts[-1].lower().startswith("fresh") else "not fresh"
    return group, food, freshness


def predict(model, class_names, image_path):
    img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
    arr = tf.keras.utils.img_to_array(img)[None, ...]   # (1, 224, 224, 3), raw 0-255; model rescales
    probs = model.predict(arr, verbose=0)[0]
    i = int(np.argmax(probs))
    group, food, freshness = to_labels(class_names[i])
    return group, food, freshness, float(probs[i])


def make_eval_csv(model, class_names, folder=TEST_DIR, out="ml_eval.csv"):
    rows = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in EXTS:
            group, food, freshness, _ = predict(model, class_names, p)
            rows.append({"filename": p.name, "predicted_group": group,
                         "predicted_food": food, "predicted_freshness": freshness})
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out, "with", len(rows), "rows")


if __name__ == "__main__":
    model, class_names = load_model()
    if "--eval" in sys.argv:
        make_eval_csv(model, class_names)
    else:
        group, food, freshness, conf = predict(model, class_names, SAMPLE)
        print(f"{SAMPLE.name}: {group}, {food}, {freshness} (confidence {conf:.2f})")
