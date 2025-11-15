import torch
from torch.utils.data import Dataset
import numpy as np
import os
from src.utils.augmentation import SimSiamTransform
from torchvision import transforms as T
import pandas as pd
from src.utils.transforms import get_normalize_transform # NEW: Import get_normalize_transform

class MedicalDataset(Dataset):
    def __init__(self, data_dir, image_size=224, mean=(0.5,), std=(0.5,)):
        self.data_dir = data_dir
        self.image_paths = [os.path.join(data_dir, fname) for fname in os.listdir(data_dir) if fname.endswith('.npy')]
        self.transform = SimSiamTransform(image_size=image_size, mean=mean, std=std)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = np.load(img_path) # Load as NumPy array
        
        # Ensure image is 2D and convert to PIL Image for torchvision transforms
        # If image is 3D (e.g., from a stack of slices), you might need to select a slice
        if image.ndim == 3: # If it's a 3D volume, take a central slice for 2D processing
            image = image[image.shape[0] // 2] # Or randomly select a slice
            
        if image.ndim == 2:
            image = np.expand_dims(image, axis=0) # Add channel dimension (C, H, W)
        
        # Convert to PIL Image for torchvision transforms. Ensure it's in a format PIL can handle.
        # If your numpy array is float [0,1], PIL will treat it as such. If it's int, it will expect 0-255.
        # SimSiamTransform expects a PIL Image, so we convert from numpy to PIL
        image = T.ToPILImage()(torch.from_numpy(image).float())

        img1, img2 = self.transform(image)
        return img1, img2

# New LabeledMedicalDataset class
class LabeledMedicalDataset(Dataset):
    def __init__(self, data_dir, labels_csv_path, image_size=224, mean=(0.5,), std=(0.5,), transform=None, is_train=True):
        self.data_dir = data_dir
        self.image_size = image_size
        self.mean = mean
        self.std = std
        self.is_train = is_train

        self.df = pd.read_csv(labels_csv_path)

        # Optimization: Get all existing NPY files once and put them in a set for fast lookup
        existing_npy_files = {f for f in os.listdir(data_dir) if f.endswith('.npy')}
        self.df = self.df[self.df['Image Index'].apply(
            lambda x: x.replace('.png', '.npy') in existing_npy_files
        )]

        # Define all possible labels (14 diseases + 'No Finding')
        self.all_labels = [
            'No Finding', 'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 
            'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 
            'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia'
        ]
        # Create a mapping from label name to index
        self.label_to_idx = {label: i for i, label in enumerate(self.all_labels)}

        # Process labels into multi-hot vectors
        self.labels = []
        self.image_filenames = []
        for index, row in self.df.iterrows():
            finding_labels = row['Finding Labels'].split('|')
            label_vector = np.zeros(len(self.all_labels), dtype=np.float32)
            for label in finding_labels:
                if label in self.label_to_idx:
                    label_vector[self.label_to_idx[label]] = 1.0
            self.labels.append(label_vector)
            self.image_filenames.append(row['Image Index'].replace('.png', '.npy'))
        
        self.labels = np.array(self.labels)
        
        # Transforms are now handled by the main training script based on TTA flag
        self.transform = transform # Keep for potential simple usage if needed, but not used by TTA

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_filename = self.image_filenames[idx]
        img_path = os.path.join(self.data_dir, img_filename)
        image = np.load(img_path) # Load as NumPy array

        if image.ndim == 3: 
            image = image[image.shape[0] // 2]
        if image.ndim == 2:
            image = np.expand_dims(image, axis=0)
        
        image = T.ToPILImage()(torch.from_numpy(image).float())

        # Return raw PIL image, transformations will be applied in the main script
        label = torch.from_numpy(self.labels[idx])
        return image, label
