import os
import matplotlib.pyplot as plt
import tensorflow as tf

# pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Dense,
    Dropout,
    Flatten
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ============================================================
# DATASET PATHS
# ============================================================

train_dir = r"D:\machine learning\split_dataset\train"
validation_dir = r"D:\machine learning\split_dataset\validation"
test_dir = r"D:\machine learning\split_dataset\test"


# ============================================================
# SETTINGS
# ============================================================

IMG_SIZE = (256, 256)
BATCH_SIZE = 32
EPOCHS = 40


# ============================================================
# CHECK GPU
# ============================================================
'''
print("TensorFlow Version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU detected:")
    for gpu in gpus:
        print(gpu)
else:
    print("WARNING: No GPU detected. Training will use CPU.")
    '''


# ============================================================
# CHECK DATASET PATHS
# ============================================================

print("\nChecking dataset paths...")

print("Train exists:", os.path.exists(train_dir))
print("Validation exists:", os.path.exists(validation_dir))
print("Test exists:", os.path.exists(test_dir))


if not os.path.exists(train_dir):
    raise FileNotFoundError(
        f"Training folder not found: {train_dir}"
    )

if not os.path.exists(validation_dir):
    raise FileNotFoundError(
        f"Validation folder not found: {validation_dir}"
    )

if not os.path.exists(test_dir):
    raise FileNotFoundError(
        f"Test folder not found: {test_dir}"
    )


# ============================================================
# DATA GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)


# ============================================================
# TRAIN GENERATOR
# ============================================================

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)


# ============================================================
# VALIDATION GENERATOR
# ============================================================

validation_generator = test_datagen.flow_from_directory(
    validation_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


# ============================================================
# TEST GENERATOR
# ============================================================

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)


# ============================================================
# NUMBER OF CLASSES
# ============================================================

NUM_CLASSES = len(train_generator.class_indices)

print("\nClass Indices:")
print(train_generator.class_indices)

print("\nNumber of classes:", NUM_CLASSES)


# ============================================================
# CHECK VALIDATION AND TEST CLASSES
# ============================================================

if len(validation_generator.class_indices) != NUM_CLASSES:
    raise ValueError(
        "Number of validation classes does not match training classes."
    )

if len(test_generator.class_indices) != NUM_CLASSES:
    raise ValueError(
        "Number of test classes does not match training classes."
    )


# ============================================================
# CNN MODEL
# ============================================================

model = Sequential([

    Input(shape=(256, 256, 3)),

    # --------------------------------
    # Block 1
    # --------------------------------

    Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(
        pool_size=(2, 2)
    ),


    # --------------------------------
    # Block 2
    # --------------------------------

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(
        pool_size=(2, 2)
    ),


    # --------------------------------
    # Block 3
    # --------------------------------

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(
        pool_size=(2, 2)
    ),


    # --------------------------------
    # Block 4
    # --------------------------------

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(
        pool_size=(2, 2)
    ),


    # --------------------------------
    # Fully Connected Layers
    # --------------------------------

    Flatten(),

    Dense(
        512,
        activation="relu"
    ),

    Dropout(0.5),

    # Automatically uses number of classes
    Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# ============================================================
# MODEL SUMMARY
# ============================================================

model.summary()


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# CALLBACKS
# ============================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)


checkpoint = ModelCheckpoint(
    "plant_disease_detector.keras",
    monitor="val_accuracy",
    save_best_only=True
)


# ============================================================
# TRAINING
# ============================================================

print("\n========================================")
print("STARTING TRAINING")
print("========================================")

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    callbacks=[
        early_stop,
        checkpoint
    ]
)


# ============================================================
# TEST EVALUATION
# ============================================================

print("\n========================================")
print("TESTING MODEL")
print("========================================")

loss, accuracy = model.evaluate(
    test_generator
)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    "plant_disease_detector.keras"
)

print("\nModel Saved Successfully!")


# ============================================================
# ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()

plt.savefig(
    "accuracy.png"
)

plt.show()


# ============================================================
# LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()

plt.savefig(
    "loss.png"
)

plt.show()


# ============================================================
# FINAL INFORMATION
# ============================================================

print("\n========================================")
print("TRAINING COMPLETED")
print("========================================")

print("Number of classes:", NUM_CLASSES)
print("Test Accuracy:", accuracy)

print("\nModel:")
print("plant_disease_detector.keras")

print("\nGraphs:")
print("accuracy.png")
print("loss.png")
