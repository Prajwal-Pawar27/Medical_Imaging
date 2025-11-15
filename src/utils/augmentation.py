import torchvision.transforms as T
from src.utils.transforms import get_normalize_transform
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from PIL import Image
import random

def elastic_transform(image, alpha, sigma, random_state=None):
    """
    Elastic deformation of images as described in [Simard2003].
    [Simard2003] P. Simard, B. Steinkraus, and L. Bottou. "Best Practices for
    Convolutional Neural Networks applied to Visual Document Analysis."
    in Proc. of the International Conference on Document Analysis and
    Recognition, 2003.

    Args:
        image (numpy.ndarray): The input image (H, W).
        alpha (float): Scaling factor for the deformation field. Typical values: 1000-3000
        sigma (float): Standard deviation of the Gaussian filter. Typical values: 30-70
        random_state (np.random.RandomState, optional): Random state for reproducibility.
    Returns:
        numpy.ndarray: The elastically deformed image.
    """
    if random_state is None:
        random_state = np.random.RandomState(None)

    shape = image.shape
    dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
    dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha

    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

    # Ensure image is float before map_coordinates
    deformed_image = map_coordinates(image, indices, order=1, mode='reflect').reshape(shape)
    return deformed_image

class ElasticTransform(object):
    """
    Apply elastic deformation to an image.
    """
    def __init__(self, alpha, sigma, p=0.5):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            # Convert PIL Image to numpy array
            img_np = np.array(img)
            # Apply elastic transform
            img_deformed_np = elastic_transform(img_np, self.alpha, self.sigma)
            # Convert back to PIL Image, scaling to 0-255 before casting to uint8
            img_deformed_np_scaled = (img_deformed_np * 255).astype(np.uint8)
            return Image.fromarray(img_deformed_np_scaled)
        return img

class SimSiamTransform:
    def __init__(self, image_size=224, mean=(0.5,), std=(0.5,), alpha=2000, sigma=50, elastic_p=0.5):
        self.transform = T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(), # Added for medical images
            T.RandomRotation(degrees=15), # Gentle rotation
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1), # Conservative color jitter
            T.RandomGrayscale(p=0.2),
            ElasticTransform(alpha=alpha, sigma=sigma, p=elastic_p), # Add elastic transform
            T.ToTensor(),
            get_normalize_transform(mean, std)
        ])

    def __call__(self, x):
        # Returns two augmented views of the same image
        return self.transform(x), self.transform(x)
