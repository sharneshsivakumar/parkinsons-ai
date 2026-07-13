"""
Brain Scan CNN Model for Parkinson's Disease Detection
Analyzes MRI/CT/PET brain scans for neurological markers
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
import numpy as np

def create_brain_model(input_shape=(224, 224, 3), num_classes=4):
    """
    Creates a CNN model for brain scan analysis
    
    Args:
        input_shape: Input image dimensions (height, width, channels)
        num_classes: Number of output classes (4: Healthy, Early, Moderate, Advanced)
    
    Returns:
        Compiled Keras model
    """
    
    # Use ResNet50 for medical imaging (proven architecture)
    base_model = ResNet50(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Build the model
    model = models.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # Data augmentation (minimal for medical images)
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        
        # Preprocessing
        layers.Rescaling(1./255),
        
        # Base model
        base_model,
        
        # Custom classification head
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    return model


def create_simple_brain_model(input_shape=(224, 224, 3), num_classes=4):
    """
    Creates a simpler CNN model from scratch (faster training for demo)
    """
    
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Preprocessing
        layers.Rescaling(1./255),
        
        # Convolutional blocks with batch normalization
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # Dense layers
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    # Test model creation
    print("Creating Brain Scan Analysis Model...")
    model = create_simple_brain_model()
    model.summary()
    
    # Save model architecture
    model.save('models/brain_model_untrained.h5')
    print("\nModel architecture saved to models/brain_model_untrained.h5")
