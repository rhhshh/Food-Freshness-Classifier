from collections import Counter
from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model, Sequential

# Hyperparameters
LEARNING_RATES = [1e-2, 1e-3, 1e-4]   # tuned hyperparameter
EPOCHS = 10
BATCH_SIZE = 32
SEED = 42

DATA = Path.home() / "Desktop" / "train"
FEATURE_CACHE = Path("mobilenet_features.npz")

tf.keras.utils.set_random_seed(SEED)
#load images
def load(split):
    return tf.keras.utils.image_dataset_from_directory(
        DATA / split, image_size=(224, 224), batch_size=BATCH_SIZE,
        label_mode="categorical", shuffle=False)


train_images = load("train_split")
val_images = load("val")
class_names = train_images.class_names
NUM_CLASSES = len(class_names)
print(NUM_CLASSES, class_names)


# Frozen MobileNetV2 feature extractor (ImageNet weights, not trained)
def build_feature_extractor():
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    inputs = Input(shape=(224, 224, 3))
    x = preprocess_input(inputs)              # scale pixels to [-1, 1]
    x = base(x, training=False)               # 7x7x1280 feature map
    x = GlobalAveragePooling2D()(x)           # 1280 features per image
    return Model(inputs, x)


def extract(extractor, dataset, name):
    feats, labels = [], []
    for i, (x, y) in enumerate(dataset):
        feats.append(extractor(x, training=False).numpy())
        labels.append(y.numpy())
        if i % 50 == 0:
            print(f"  {name}: batch {i}")
    return np.concatenate(feats), np.concatenate(labels)


if FEATURE_CACHE.exists():
    print("Loading cached features from", FEATURE_CACHE)
    cache = np.load(FEATURE_CACHE)
    X_train, y_train, X_val, y_val = cache["X_train"], cache["y_train"], cache["X_val"], cache["y_val"]
else:
    print("Extracting MobileNetV2 features (one pass over all images)...")
    extractor = build_feature_extractor()
    X_train, y_train = extract(extractor, train_images, "train")
    X_val, y_val = extract(extractor, val_images, "val")
    np.savez(FEATURE_CACHE, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
print("Features:", X_train.shape, X_val.shape)

# Class weights
counts = Counter(np.argmax(y_train, axis=1))
total = sum(counts.values())
class_weight = {i: total / (NUM_CLASSES * counts[i]) for i in range(NUM_CLASSES)}


#Train the Dense softmax layer for each learning rate
def train(lr):
    tf.keras.utils.set_random_seed(SEED)
    head = Sequential([Input(shape=(X_train.shape[1],)),
                       Dense(NUM_CLASSES, activation="softmax", name="classifier")])
    head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                 loss="categorical_crossentropy", metrics=["accuracy"])
    ckpt_path = f"checkpoint_lr{lr}.weights.h5"
    ckpt = tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_accuracy",
                                              save_best_only=True, save_weights_only=True)
    history = head.fit(X_train, y_train, validation_data=(X_val, y_val),
                       epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
                       class_weight=class_weight, callbacks=[ckpt], verbose=2)

    head.load_weights(ckpt_path)                          # keep the best epoch
    W, b = head.get_layer("classifier").get_weights()
    np.savez(f"classifier_lr{lr}.npz", W=W, b=b, class_names=np.array(class_names))
    return history.history


def plot_curve(h, lr):
    epochs = range(1, len(h["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in [(axes[0], "loss", "Cross-entropy loss"),
                              (axes[1], "accuracy", "Accuracy (36 classes)")]:
        ax.plot(epochs, h[metric], marker="o", label="Training")
        ax.plot(epochs, h["val_" + metric], marker="s", linestyle="--", label="Validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel(label); ax.legend()
    fig.suptitle(f"MobileNetV2 (frozen) + softmax layer, learning rate = {lr}")
    fig.tight_layout()
    fig.savefig(f"training_curve_lr{lr}.png", dpi=150)
    plt.close(fig)


results, histories = [], {}
for lr in LEARNING_RATES:
    print(f"\n=== learning rate {lr} ===")
    h = train(lr)
    histories[lr] = h
    plot_curve(h, lr)
    best = int(np.argmax(h["val_accuracy"]))
    results.append({"learning_rate": lr, "best_epoch": best + 1,
                    "train_acc": round(h["accuracy"][best], 4), "val_acc": round(h["val_accuracy"][best], 4),
                    "train_loss": round(h["loss"][best], 4), "val_loss": round(h["val_loss"][best], 4)})

# Hyperparameter comparison
with open("hyperparameter_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=results[0].keys())
    w.writeheader(); w.writerows(results)

markers = ["o", "s", "^", "D"]
plt.figure(figsize=(6, 4))
for (lr, h), m in zip(histories.items(), markers):
    plt.plot(range(1, EPOCHS + 1), h["val_accuracy"], marker=m, label=f"lr = {lr}")
plt.xlabel("Epoch"); plt.ylabel("Validation accuracy (36 classes)")
plt.title("Validation accuracy by learning rate"); plt.legend(); plt.tight_layout()
plt.savefig("val_accuracy_by_lr.png", dpi=150)

print("\nHyperparameter results (best epoch per learning rate):")
for r in results:
    print(r)
best = max(results, key=lambda r: r["val_acc"])
print(f"\nBest learning rate: {best['learning_rate']} -> use classifier_lr{best['learning_rate']}.npz in ml_inference.py")
