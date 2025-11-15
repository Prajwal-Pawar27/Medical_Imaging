import torch
from torch.utils.data._utils.collate import default_collate

class CustomCollate:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, batch):
        # batch is a list of (image, label) tuples, where image is PIL Image
        # and label is a numpy array
        
        # Separate images and labels
        images = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        
        # Apply transform to each image
        transformed_images = [self.transform(img) for img in images]
        
        # Use default_collate to stack transformed images and labels
        # Labels are already torch.from_numpy, so default_collate handles them fine
        return default_collate(list(zip(transformed_images, labels)))
