import tensorflow as tf
from tensorflow.keras import layers, Model
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model

from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras import backend as K
 
def plot_history_grid(history, save_path="enhancement_training_history.png"):
    # Metrics to display (mapping internal keys to display names)
    metrics = [ 
        ('mae', 'MAE'),
        ('accuracy', 'Accuracy')
    ]
    
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    epochs = range(1, len(history.history['loss']) + 1)

    for i, (key, name) in enumerate(metrics):
        if key in history.history:
            # Training curve
            axes[i].plot(epochs, history.history[key], color='goldenrod', label=f'Training {name}')
            # Validation curve
            val_key = f'val_{key}'
            if val_key in history.history:
                axes[i].plot(epochs, history.history[val_key], color='crimson', label=f'Validation {name}')
            
            axes[i].set_title(f'Training and validation: {name}')
            axes[i].set_xlabel('Epochs')
            axes[i].set_ylabel(name)
            axes[i].legend(loc='lower right')
            axes[i].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Diagram saved to: {save_path}")
    
def unet_model(input_shape=(256, 256, 1)):
    inputs = layers.Input(shape=input_shape)
    
    # Encoder
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    
    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    
    c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    
    c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)
    
    # Bottleneck
    c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(p4)
    c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(c5)
    
    # Decoder
    u6 = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c6)
    
    u7 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c7)
    
    u8 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u8)
    c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c8)
    
    u9 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u9)
    c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c9)
    
    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(c9)  # Grayscale output
    
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse', metrics=['mae', 'accuracy'])
    return model

def load_images(image_dir, label_dir, img_size=(256, 256)):
    images, labels = [], []
    for filename in os.listdir(image_dir):
        img_path = os.path.join(image_dir, filename)
        label_path = os.path.join(label_dir, filename)
        
        img = load_img(img_path, color_mode='grayscale', target_size=img_size)
        label = load_img(label_path, color_mode='grayscale', target_size=img_size)
        
        img = img_to_array(img) / 255.0
        label = img_to_array(label) / 255.0
        
        images.append(img)
        labels.append(label)
    
    return np.array(images), np.array(labels)

# Load dataset

#dataset_path = "data/116"
dataset_path = "data/tufts"

image_dir = os.path.join(dataset_path, "original_images") 
label_dir = os.path.join(dataset_path, "enhancement_masks")  
 
X_train, Y_train = load_images(image_dir, label_dir)

# Train model
model = unet_model()

#modelName  = "enhancement01022026.h5";
modelName  = "enhancement14042026_tufts.h5";

checkpoint = ModelCheckpoint(
    modelName,
    monitor='val_mae',
    verbose=1,
    save_best_only=True,
    mode='min'
)

 Train model
history = model.fit(
    X_train, Y_train,
    epochs=500,
    batch_size=2,
    validation_split=0.2,
    callbacks=[checkpoint]
)

plot_history_grid(history, save_path=f"enhancement_history_grid_tufts{modelName.replace('.h5', '.png')}")
  
#model = load_model(modelName)

# Plot accuracy
# plt.plot(history.history['accuracy'], label='Train Accuracy')
# plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
# plt.xlabel('Epochs')
# plt.ylabel('Accuracy')
# plt.legend()
# plt.title('Model Accuracy')
# plt.show()

# Test and save predictions
test_dir = os.path.join(dataset_path, "test")  
output_dir = os.path.join(dataset_path, "images")  

os.makedirs(output_dir, exist_ok=True)

test_images = [f for f in os.listdir(test_dir) if f.endswith(".png") or f.endswith(".jpg")]
for img_name in test_images:
    test_img_path = os.path.join(test_dir, img_name)
    test_img = load_img(test_img_path, color_mode='grayscale', target_size=(256, 256))
    test_img_array = img_to_array(test_img) / 255.0
    test_img_array = np.expand_dims(test_img_array, axis=0)
    
    pred = model.predict(test_img_array)[0]
    output_path = os.path.join(output_dir,  img_name)
    cv2.imwrite(output_path, (pred[:, :, 0] * 255).astype(np.uint8))
