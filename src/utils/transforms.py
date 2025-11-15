import torchvision.transforms as T

def get_normalize_transform(mean, std):
    return T.Normalize(mean=mean, std=std)

def get_base_transform(image_size):
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        # Normalization will be applied later, potentially specific to dataset
    ])
