import os
import matplotlib.pyplot as plt
import tensorflow as tf
# pylint: disable=import-error
ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# 1. Correct Dataset Paths
BASE_DIR = "split_dataset"
train_dir = os.path.join(BASE_DIR, "train")
validation_dir = os.path.join(BASE_DIR, "validate")
test_dir = os.path.join(BASE_DIR, "test")

# Automatically detect number of classes
class_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
NUM_CLASSES = len(class_names)
print(f"Detected {NUM_CLASSES} classes: {class_names}\n")

# Determine classification mode (binary if 2 classes, categorical if >2)
IS_BINARY = (NUM_CLASSES == 2)
CLASS_MODE = 'binary' if IS_BINARY else 'categorical'
LOSS_FUNCTION = 'binary_crossentropy' if IS_BINARY else 'categorical_crossentropy'
LAST_ACTIVATION = 'sigmoid' if IS_BINARY else 'softmax'
OUTPUT_UNITS = 1 if IS_BINARY else NUM_CLASSES

IMG_SIZE = (256,256)
BATCH_SIZE = 32
EPOCHS = 40

# 2. Data Generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE
)

validation_generator = test_datagen.flow_from_directory(
    validation_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE,
    shuffle=False
)

print("\nClass Indices Mapping:", train_generator.class_indices)

# 3. CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(256, 256, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),

    Dense(512, activation='relu'),
    Dropout(0.5),

    Dense(OUTPUT_UNITS, activation=LAST_ACTIVATION)
])

model.summary()

# 4. Compile Model
model.compile(
    optimizer='adam',
    loss=LOSS_FUNCTION,
    metrics=['accuracy']
)

# 5. Callbacks
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "plant_classifier.keras",
    monitor="val_accuracy",
    save_best_only=True
)

# 6. Model Training
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)

# 7. Model Evaluation
loss, acc = model.evaluate(test_generator)
print("\nTest Accuracy:", acc)

# Save Final Model
model.save("plant_classifier.keras")
print("Model Saved Successfully as 'plant_classifier.keras'")

# 8. Plot Accuracy & Loss Graphs
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
plt.legend()
plt.title("Model Accuracy")
plt.savefig("accuracy.png")
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label="Train Loss")
plt.plot(history.history['val_loss'], label="Validation Loss")
plt.legend()
plt.title("Model Loss")
plt.savefig("loss.png")
plt.show()