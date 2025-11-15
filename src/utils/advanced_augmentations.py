import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import numpy as np
import random
from PIL import Image
import cv2

class MixUp:
    """
    MixUp augmentation for medical images.
    
    Args:
        alpha: Beta distribution parameter (default: 0.2)
        prob: Probability of applying mixup (default: 0.5)
    """
    def __init__(self, alpha=0.2, prob=0.5):
        self.alpha = alpha
        self.prob = prob
        
    def __call__(self, images, labels):
        if random.random() > self.prob:
            return images, labels
            
        batch_size = images.size(0)
        indices = torch.randperm(batch_size)
        
        # Sample lambda from Beta distribution
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Mix images
        mixed_images = lam * images + (1 - lam) * images[indices]
        
        # Mix labels
        mixed_labels = lam * labels + (1 - lam) * labels[indices]
        
        return mixed_images, mixed_labels

class CutMix:
    """
    CutMix augmentation for medical images.
    
    Args:
        alpha: Beta distribution parameter (default: 1.0)
        prob: Probability of applying cutmix (default: 0.5)
    """
    def __init__(self, alpha=1.0, prob=0.5):
        self.alpha = alpha
        self.prob = prob
        
    def __call__(self, images, labels):
        if random.random() > self.prob:
            return images, labels
            
        batch_size, channels, height, width = images.size()
        indices = torch.randperm(batch_size)
        
        # Sample lambda from Beta distribution
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Calculate cut region
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(width * cut_rat)
        cut_h = int(height * cut_rat)
        
        # Random center
        cx = np.random.randint(width)
        cy = np.random.randint(height)
        
        # Calculate bounding box
        bbx1 = np.clip(cx - cut_w // 2, 0, width)
        bby1 = np.clip(cy - cut_h // 2, 0, height)
        bbx2 = np.clip(cx + cut_w // 2, 0, width)
        bby2 = np.clip(cy + cut_h // 2, 0, height)
        
        # Apply cutmix
        images[:, :, bby1:bby2, bbx1:bbx2] = images[indices, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda to exactly match pixel ratio
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (width * height))
        
        # Mix labels
        mixed_labels = lam * labels + (1 - lam) * labels[indices]
        
        return images, mixed_labels

class RandomErasing:
    """
    Random Erasing augmentation.
    
    Args:
        prob: Probability of applying random erasing (default: 0.5)
        scale: Range of proportion of erased area (default: (0.02, 0.33))
        ratio: Range of aspect ratio of erased area (default: (0.3, 3.3))
        value: Erasing value (default: 0)
    """
    def __init__(self, prob=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0):
        self.prob = prob
        self.scale = scale
        self.ratio = ratio
        self.value = value
        
    def __call__(self, img):
        if random.random() > self.prob:
            return img
            
        # Expects img to be a 3D tensor: (C, H, W)
        channels, height, width = img.size()
        
        # Calculate area and aspect ratio
        area = height * width
        target_area = random.uniform(*self.scale) * area
        aspect_ratio = random.uniform(*self.ratio)
        
        h = int(round(np.sqrt(target_area * aspect_ratio)))
        w = int(round(np.sqrt(target_area / aspect_ratio)))
        
        if h < height and w < width:
            y1 = random.randint(0, height - h)
            x1 = random.randint(0, width - w)
            img[:, y1:y1 + h, x1:x1 + w] = self.value
                
        return img

class MedicalImageAugmentation:
    """
    Advanced augmentation pipeline specifically designed for medical images.
    """
    def __init__(self, image_size=224, mean=0.5, std=0.5):
        self.image_size = image_size
        self.mean = mean
        self.std = std
        
    def get_training_transforms(self):
        """Get training transforms with advanced augmentations."""
        return T.Compose([
            T.Resize((self.image_size, self.image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=10),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            ElasticTransform(alpha=500, sigma=15, prob=0.2), # Reduced intensity and probability
            T.ToTensor(),
            T.Normalize(mean=[self.mean], std=[self.std]),
            RandomErasing(prob=0.1, scale=(0.02, 0.2), ratio=(0.3, 3.3)) # Reduced probability
        ])
    
    def get_validation_transforms(self):
        """Get validation transforms (no augmentation)."""
        return T.Compose([
            T.Resize((self.image_size, self.image_size)),
            T.ToTensor(),
            T.Normalize(mean=[self.mean], std=[self.std])
        ])

    def get_tta_validation_transforms(self):
        """Get validation transforms with light random augmentations for TTA."""
        return T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=5),
        ])

class ElasticTransform:
    """
    Elastic deformation augmentation for medical images.
    """
    def __init__(self, alpha=1000, sigma=30, prob=0.5):
        self.alpha = alpha
        self.sigma = sigma
        self.prob = prob
        
    def __call__(self, image):
        if random.random() > self.prob:
            return image
            
        # Expects image to be a PIL Image or a PyTorch Tensor (C, H, W)
        # Convert to numpy for cv2, handling different input types
        if isinstance(image, Image.Image):
            image_np = np.array(image.convert('L')) / 255.0 # Convert to grayscale and normalize to [0,1]
        elif isinstance(image, torch.Tensor):
            # Assuming (C, H, W) -> take first channel if multi-channel, then convert to H, W
            image_np = image.squeeze(0).cpu().numpy() # Remove channel dim if 1, convert to numpy
        else:
            raise TypeError(f"Unsupported image type for ElasticTransform: {type(image)}")

        # Ensure image_np is 2D for cv2.remap (H, W)
        if image_np.ndim == 3 and image_np.shape[0] == 1: # (1, H, W)
            image_np = image_np.squeeze(0)
        elif image_np.ndim != 2:
            raise ValueError(f"ElasticTransform expects 2D or 1-channel 3D image, got {image_np.shape}")

        # Generate random displacement fields
        shape = image_np.shape
        dx = cv2.GaussianBlur((np.random.rand(*shape) * 2 - 1), (0, 0), self.sigma) * self.alpha
        dy = cv2.GaussianBlur((np.random.rand(*shape) * 2 - 1), (0, 0), self.sigma) * self.alpha
        
        # Create coordinate grids
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0])) # x is cols, y is rows
        
        # Apply displacement fields to coordinates
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)

        # Apply elastic transformation
        transformed_np = cv2.remap(image_np, map_x, map_y, cv2.INTER_LINEAR)
        
        # Convert back to original input type (PIL or Tensor)
        if isinstance(image, Image.Image):
            # Scale back to 0-255 and convert to uint8 for PIL
            transformed_pil = Image.fromarray((transformed_np * 255).astype(np.uint8))
            return transformed_pil
        elif isinstance(image, torch.Tensor):
            # Add channel dimension back if it was 1, then convert to tensor
            transformed_tensor = torch.from_numpy(transformed_np).float().unsqueeze(0)
            return transformed_tensor
        
        return transformed_np # Should not reach here if input types are handled

class TestTimeAugmentation:
    """
    Test Time Augmentation for inference.
    """
    def __init__(self, image_size=224, mean=0.5, std=0.5):
        self.image_size = image_size
        self.mean = mean
        self.std = std
        
    def get_tta_transforms(self):
        """Get multiple augmented versions of the same image."""
        base_transform = T.Compose([
            T.Resize((self.image_size, self.image_size)),
            T.ToTensor(),
            T.Normalize(mean=[self.mean], std=[self.std])
        ])
        
        # Original
        transforms = [base_transform]
        
        # Horizontal flip
        transforms.append(T.Compose([
            T.Resize((self.image_size, self.image_size)),
            T.RandomHorizontalFlip(p=1.0),
            T.ToTensor(),
            T.Normalize(mean=[self.mean], std=[self.std])
        ]))
        
        # Small rotation
        transforms.append(T.Compose([
            T.Resize((self.image_size, self.image_size)),
            T.RandomRotation(degrees=5),
            T.ToTensor(),
            T.Normalize(mean=[self.mean], std=[self.std])
        ]))
        
        # Small scale
        transforms.append(T.Compose([
            T.Resize((self.image_size, self.image_size)),
            T.RandomAffine(degrees=0, scale=(0.95, 1.05)),
            T.ToTensor(),
            T.Normalize(mean=[self.mean], std=[self.std])
        ]))
        
        return transforms
    
    def predict_with_tta(self, model, image, device):
        """Make predictions with test time augmentation."""
        transforms = self.get_tta_transforms()
        predictions = []
        
        with torch.no_grad():
            for transform in transforms:
                # Apply transform
                if isinstance(image, np.ndarray):
                    image_pil = Image.fromarray(image)
                else:
                    image_pil = image
                    
                transformed = transform(image_pil).unsqueeze(0).to(device)
                
                # Get prediction
                output = model(transformed)
                pred = torch.sigmoid(output)
                predictions.append(pred.cpu())
        
        # Average predictions
        avg_pred = torch.stack(predictions).mean(dim=0)
        return avg_pred
