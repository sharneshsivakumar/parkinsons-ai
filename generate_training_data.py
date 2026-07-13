"""
Generate synthetic training data for Parkinson's detection models
Creates spiral drawings and brain scan-like images for demonstration
"""

import numpy as np
import cv2
from PIL import Image, ImageDraw
import os
import random

def generate_spiral_image(is_parkinsons=False, size=(224, 224)):
    """
    Generate a synthetic spiral drawing
    
    Args:
        is_parkinsons: If True, adds tremor effects
        size: Output image size
    
    Returns:
        PIL Image object
    """
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)
    
    center_x, center_y = size[0] // 2, size[1] // 2
    num_turns = 5
    points_per_turn = 50
    
    points = []
    for i in range(num_turns * points_per_turn):
        angle = (i / points_per_turn) * 2 * np.pi
        radius = (i / points_per_turn) * 20
        
        x = center_x + radius * np.cos(angle)
        y = center_y + radius * np.sin(angle)
        
        # Add tremor for Parkinson's samples
        if is_parkinsons:
            tremor_x = random.uniform(-3, 3) * (1 + i/100)
            tremor_y = random.uniform(-3, 3) * (1 + i/100)
            x += tremor_x
            y += tremor_y
        else:
            # Small natural variation for healthy samples
            x += random.uniform(-0.5, 0.5)
            y += random.uniform(-0.5, 0.5)
        
        points.append((x, y))
    
    # Draw the spiral
    line_width = 3 if not is_parkinsons else random.randint(2, 5)
    draw.line(points, fill='black', width=line_width)
    
    return img


def generate_brain_scan(severity=0, size=(224, 224)):
    """
    Generate a synthetic brain scan-like image
    
    Args:
        severity: 0=Healthy, 1=Early, 2=Moderate, 3=Advanced
        size: Output image size
    
    Returns:
        PIL Image object (grayscale brain scan simulation)
    """
    # Create base brain shape
    img = np.zeros(size, dtype=np.uint8)
    
    # Draw brain outline (ellipse)
    center = (size[0] // 2, size[1] // 2)
    axes = (size[0] // 3, size[1] // 2 - 20)
    cv2.ellipse(img, center, axes, 0, 0, 360, 180, -1)
    
    # Add brain structures
    # Substantia nigra regions (affected in Parkinson's)
    left_sn = (center[0] - 30, center[1] + 20)
    right_sn = (center[0] + 30, center[1] + 20)
    
    # Intensity based on severity (darker = more degeneration)
    sn_intensity = max(50, 200 - severity * 40)
    
    cv2.circle(img, left_sn, 15, sn_intensity, -1)
    cv2.circle(img, right_sn, 15, sn_intensity, -1)
    
    # Add ventricles (enlarged in advanced stages)
    ventricle_size = 10 + severity * 3
    cv2.ellipse(img, center, (ventricle_size, ventricle_size * 2), 0, 0, 360, 80, -1)
    
    # Add cortical patterns
    for _ in range(20):
        x = random.randint(center[0] - axes[0], center[0] + axes[0])
        y = random.randint(center[1] - axes[1], center[1] + axes[1])
        intensity = random.randint(100, 220)
        cv2.circle(img, (x, y), random.randint(3, 8), intensity, -1)
    
    # Add noise
    noise = np.random.normal(0, 10, size)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Apply Gaussian blur for realistic medical imaging look
    img = cv2.GaussianBlur(img, (5, 5), 0)
    
    # Convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    return Image.fromarray(img_rgb)


def create_training_dataset(output_dir='training_data', samples_per_class=50):
    """
    Create a synthetic training dataset
    
    Args:
        output_dir: Directory to save images
        samples_per_class: Number of samples to generate per class
    """
    
    # Create directories
    spiral_dir = os.path.join(output_dir, 'spirals')
    brain_dir = os.path.join(output_dir, 'brain_scans')
    
    for dir_path in [spiral_dir, brain_dir]:
        os.makedirs(dir_path, exist_ok=True)
        os.makedirs(os.path.join(dir_path, 'train'), exist_ok=True)
        os.makedirs(os.path.join(dir_path, 'val'), exist_ok=True)
    
    print("Generating synthetic training data...")
    
    # Generate spiral drawings
    print(f"\nGenerating {samples_per_class * 2} spiral drawings...")
    for split in ['train', 'val']:
        split_samples = samples_per_class if split == 'train' else samples_per_class // 4
        
        # Healthy spirals (class 0)
        healthy_dir = os.path.join(spiral_dir, split, 'healthy')
        os.makedirs(healthy_dir, exist_ok=True)
        for i in range(split_samples):
            img = generate_spiral_image(is_parkinsons=False)
            img.save(os.path.join(healthy_dir, f'healthy_{i}.png'))
        
        # Parkinson's spirals (class 1)
        parkinsons_dir = os.path.join(spiral_dir, split, 'parkinsons')
        os.makedirs(parkinsons_dir, exist_ok=True)
        for i in range(split_samples):
            img = generate_spiral_image(is_parkinsons=True)
            img.save(os.path.join(parkinsons_dir, f'parkinsons_{i}.png'))
    
    print(f"✓ Spiral drawings saved to {spiral_dir}")
    
    # Generate brain scans
    print(f"\nGenerating {samples_per_class * 4} brain scans...")
    severity_labels = ['healthy', 'early', 'moderate', 'advanced']
    
    for split in ['train', 'val']:
        split_samples = samples_per_class if split == 'train' else samples_per_class // 4
        
        for severity, label in enumerate(severity_labels):
            class_dir = os.path.join(brain_dir, split, label)
            os.makedirs(class_dir, exist_ok=True)
            for i in range(split_samples):
                img = generate_brain_scan(severity=severity)
                img.save(os.path.join(class_dir, f'{label}_{i}.png'))
    
    print(f"✓ Brain scans saved to {brain_dir}")
    print(f"\n✅ Dataset generation complete!")
    print(f"\nDataset structure:")
    print(f"  {spiral_dir}/train/  - Training spirals")
    print(f"  {spiral_dir}/val/    - Validation spirals")
    print(f"  {brain_dir}/train/   - Training brain scans")
    print(f"  {brain_dir}/val/     - Validation brain scans")


if __name__ == "__main__":
    create_training_dataset(samples_per_class=100)
