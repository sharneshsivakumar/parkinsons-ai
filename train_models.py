"""
Training script for Parkinson's Disease Detection Models
Trains both spiral and brain scan analysis models
"""

import os
import sys
import tensorflow as tf
from tensorflow import keras
import numpy as np
from datetime import datetime

# Import model architectures
sys.path.append(os.path.dirname(__file__))
from models.spiral_model import create_simple_spiral_model
from models.brain_model import create_simple_brain_model


def train_spiral_model(data_dir='training_data/spirals', epochs=20, batch_size=16):
    """
    Train the spiral drawing analysis model
    """
    print("\n" + "="*60)
    print("TRAINING SPIRAL DRAWING MODEL")
    print("="*60)
    
    # Load data
    train_ds = keras.preprocessing.image_dataset_from_directory(
        os.path.join(data_dir, 'train'),
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode='int'
    )
    
    val_ds = keras.preprocessing.image_dataset_from_directory(
        os.path.join(data_dir, 'val'),
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode='int'
    )
    
    # Optimize performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    # Create model
    print("\nCreating model architecture...")
    model = create_simple_spiral_model(num_classes=2)
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7
        ),
        keras.callbacks.ModelCheckpoint(
            'models/spiral_model_best.h5',
            monitor='val_accuracy',
            save_best_only=True
        )
    ]
    
    # Train model
    print(f"\nTraining for {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save('models/spiral_model.h5')
    print("\n✓ Model saved to models/spiral_model.h5")
    
    # Print results
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"\nFinal Training Accuracy: {final_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")
    
    return model, history


def train_brain_model(data_dir='training_data/brain_scans', epochs=20, batch_size=16):
    """
    Train the brain scan analysis model
    """
    print("\n" + "="*60)
    print("TRAINING BRAIN SCAN MODEL")
    print("="*60)
    
    # Load data
    train_ds = keras.preprocessing.image_dataset_from_directory(
        os.path.join(data_dir, 'train'),
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode='int'
    )
    
    val_ds = keras.preprocessing.image_dataset_from_directory(
        os.path.join(data_dir, 'val'),
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode='int'
    )
    
    # Optimize performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    # Create model
    print("\nCreating model architecture...")
    model = create_simple_brain_model(num_classes=4)
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7
        ),
        keras.callbacks.ModelCheckpoint(
            'models/brain_model_best.h5',
            monitor='val_accuracy',
            save_best_only=True
        )
    ]
    
    # Train model
    print(f"\nTraining for {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save('models/brain_model.h5')
    print("\n✓ Model saved to models/brain_model.h5")
    
    # Print results
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"\nFinal Training Accuracy: {final_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")
    
    return model, history


def main():
    """
    Main training pipeline
    """
    print("\n" + "="*60)
    print("PARKINSON'S AI - MODEL TRAINING")
    print("="*60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check if training data exists
    if not os.path.exists('training_data'):
        print("\n❌ Training data not found!")
        print("Please run: python generate_training_data.py")
        return
    
    # Train both models
    try:
        # Train spiral model
        spiral_model, spiral_history = train_spiral_model(epochs=15)
        
        print("\n" + "-"*60 + "\n")
        
        # Train brain model
        brain_model, brain_history = train_brain_model(epochs=15)
        
        # Summary
        print("\n" + "="*60)
        print("TRAINING COMPLETE!")
        print("="*60)
        print("\nModels saved:")
        print("  ✓ models/spiral_model.h5")
        print("  ✓ models/brain_model.h5")
        print("\nYou can now use these models in your Flask app!")
        print("Update routes/tool.py to load and use the trained models.")
        
    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
