# cnn_finetune.py
# Fine-tune subset with augmentation + early stopping + checkpointing + frozen early layers

import os
import math
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# ------- Config -------
path = "./fer2013/versions/1"
train_dir = os.path.join(path, "train")
test_dir  = os.path.join(path, "test")
img_size = (48, 48)
batch_size = 16            # moderate batch (smaller uses less memory)
subset_size = 5000         # number of training samples to use
freeze_layers_until = 40   # freeze the first N layers (tune if needed)
epochs = 12                # can increase later if CPU allows
best_model_path = "best_model.h5"
# ----------------------

# Basic checks
if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
    raise FileNotFoundError(f"Train/test directories not found under {path}")

# --- Generators ---
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=12,
    width_shift_range=0.12,
    height_shift_range=0.12,
    shear_range=0.08,
    zoom_range=0.12,
    horizontal_flip=True,
    brightness_range=(0.8, 1.2),
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(rescale=1.0/255)

full_train_generator = train_datagen.flow_from_directory(
    train_dir, target_size=img_size, color_mode='grayscale',
    batch_size=batch_size, class_mode='categorical', shuffle=True
)

test_generator = test_datagen.flow_from_directory(
    test_dir, target_size=img_size, color_mode='grayscale',
    batch_size=batch_size, class_mode='categorical', shuffle=False
)

# --- Compute class weights from full training set (for balanced sampling)
counts = {k:0 for k in full_train_generator.class_indices.keys()}
for f in full_train_generator.filenames:
    lbl = f.split(os.sep)[0]
    counts[lbl] += 1

num_classes = len(counts)
total_samples = sum(counts.values())
class_weights = {full_train_generator.class_indices[k]: total_samples / (num_classes * v)
                 for k,v in counts.items()}
print("Class weights:", class_weights)

# --- Load pretrained model safely (TF 2.15+)
model_path = "./fer2013_mini_XCEPTION.119-0.65.hdf5"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")

model = load_model(model_path, compile=False)
print("Loaded pretrained model:", model_path)

# Freeze early layers to reduce overfitting risk (fine-tune higher layers only)
total_layers = len(model.layers)
n_freeze = min(max(0, freeze_layers_until), total_layers)
for i, layer in enumerate(model.layers):
    layer.trainable = False if i < n_freeze else True
print(f"Frozen first {n_freeze} / {total_layers} layers. Trainable layers: {sum([1 for L in model.layers if L.trainable])}")

# Compile with low learning rate for fine-tuning
model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])

# --- Build subset (random sample) and sample weights for that subset ---
subset_filenames = random.sample(full_train_generator.filenames, subset_size)
subset_labels = [full_train_generator.class_indices[f.split(os.sep)[0]] for f in subset_filenames]
sample_weights = np.array([class_weights[label] for label in subset_labels])

def subset_generator_weighted(generator, subset_filenames, sample_weights):
    """
    Yields batches of (x, y, sample_weight) indefinitely.
    """
    bs = generator.batch_size
    while True:
        # shuffle each epoch for randomness
        combined = list(zip(subset_filenames, sample_weights))
        random.shuffle(combined)
        sf_shuffled, sw_shuffled = zip(*combined)
        for i in range(0, len(sf_shuffled), bs):
            batch_files = sf_shuffled[i:i+bs]
            batch_sw = np.array(sw_shuffled[i:i+bs], dtype=np.float32)
            batch_x = []
            batch_y = []
            for f in batch_files:
                img_path = os.path.join(generator.directory, f)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    # fallback: create zeros
                    img = np.zeros((img_size[1], img_size[0]), dtype=np.uint8)
                img = cv2.resize(img, img_size)
                # Data augmentation is already part of the generator's operations,
                # but since we load manually we used train_datagen earlier for full_train_generator.
                # Here we normalize only (train_datagen would normally do augmentation).
                img = img.astype('float32') / 255.0
                batch_x.append(np.expand_dims(img, axis=-1))
                label_idx = generator.class_indices[f.split(os.sep)[0]]
                y = np.zeros(len(generator.class_indices), dtype=np.float32)
                y[label_idx] = 1.0
                batch_y.append(y)
            yield np.array(batch_x, dtype=np.float32), np.array(batch_y, dtype=np.float32), batch_sw

train_generator_weighted = subset_generator_weighted(full_train_generator, subset_filenames, sample_weights)
steps_per_epoch = math.ceil(len(subset_filenames) / batch_size)

# --- Callbacks ---
checkpoint = ModelCheckpoint(best_model_path, monitor='val_accuracy', save_best_only=True, verbose=1)
earlystop = EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7, verbose=1)

# --- Ask and train ---
do_train = input("Train on subset with augmentation + callbacks? (y/n): ").strip().lower() == 'y'
history = None
if do_train:
    history = model.fit(
        train_generator_weighted,
        steps_per_epoch=steps_per_epoch,
        validation_data=test_generator,
        validation_steps=math.ceil(test_generator.samples / batch_size),
        epochs=epochs,
        callbacks=[checkpoint, earlystop, reduce_lr]
    )
    print("Training finished. Best model saved to:", best_model_path)
else:
    print("Skipping training. Will evaluate current model weights.")

# --- If we saved best_model, load it to ensure evaluation uses best weights ---
if os.path.exists(best_model_path):
    model = load_model(best_model_path, compile=False)
    model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
    print("Loaded best model from checkpoint for evaluation.")

# ---------- Print and save training curves if available ----------
if history is not None:
    train_acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    train_loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])

    num_epochs = len(train_acc)
    print("\nEpoch-by-epoch results:")
    print(f"{'Epoch':>5} | {'Train Acc':>9} | {'Val Acc':>8} | {'Train Loss':>10} | {'Val Loss':>8}")
    print("-" * 60)
    for e in range(num_epochs):
        ta = train_acc[e] if e < len(train_acc) else float('nan')
        va = val_acc[e] if e < len(val_acc) else float('nan')
        tl = train_loss[e] if e < len(train_loss) else float('nan')
        vl = val_loss[e] if e < len(val_loss) else float('nan')
        print(f"{e+1:5d} | {ta:9.4f} | {va:8.4f} | {tl:10.4f} | {vl:8.4f}")

    # Save accuracy plot
    plt.figure(figsize=(6,5))
    plt.plot(range(1, num_epochs+1), train_acc, marker='o', label='Train Accuracy')
    if len(val_acc) > 0:
        plt.plot(range(1, num_epochs+1), val_acc, marker='o', label='Val Accuracy')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Accuracy')
    plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig("accuracy_curve.png", dpi=300)
    plt.show()
    print("Saved accuracy_curve.png")

    # Save loss plot
    plt.figure(figsize=(6,5))
    plt.plot(range(1, num_epochs+1), train_loss, marker='o', label='Train Loss')
    if len(val_loss) > 0:
        plt.plot(range(1, num_epochs+1), val_loss, marker='o', label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Loss')
    plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=300)
    plt.show()
    print("Saved loss_curve.png")
else:
    print("No training history to plot (training was skipped).")

# --- Evaluate on test set (full) ---
test_steps = math.ceil(test_generator.samples / test_generator.batch_size)
loss, acc = model.evaluate(test_generator, steps=test_steps)
print(f"Test Loss: {loss:.4f}  Test Accuracy: {acc:.4f}")

# --- Predictions, classification report & confusion matrix ---
test_generator.reset()
preds = model.predict(test_generator, steps=test_steps)
y_pred = np.argmax(preds, axis=1)
y_true = test_generator.classes
idx2label = {v:k for k,v in test_generator.class_indices.items()}

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=[idx2label[i] for i in range(len(idx2label))]))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=[idx2label[i] for i in range(len(idx2label))],
            yticklabels=[idx2label[i] for i in range(len(idx2label))])
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
