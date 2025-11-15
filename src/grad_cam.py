import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import argparse
import os

from src.models.backbone import ResNetBackbone
from src.models.model import FineTuneModel # Import FineTuneModel from advanced_fine_tune.py
from src.utils.advanced_augmentations import MedicalImageAugmentation
from src.datasets.medical_dataset import LabeledMedicalDataset # To get label names

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.model.eval()
        self._register_hooks()

    def _register_hooks(self):
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        def forward_hook(module, input, output):
            self.activations = output

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def forward(self, input_image, target_category=None):
        self.model.zero_grad()
        
        # Forward pass to get activations and output
        output = self.model(input_image)
        
        # If target_category is not specified, take the category with the highest score
        if target_category is None:
            target_category = torch.argmax(output, dim=1).item()

        # Backward pass from the target category
        one_hot = torch.zeros_like(output, dtype=torch.float32)
        one_hot[0][target_category] = 1.0 # Assuming batch size of 1 for Grad-CAM
        output.backward(gradient=one_hot, retain_graph=True)

        # Get gradients and activations
        gradients = self.gradients.cpu().data.numpy()[0] # (C, H, W)
        activations = self.activations.cpu().data.numpy()[0] # (C, H_out, W_out)

        # Pool the gradients across the channels to get the neuron importance weights
        weights = np.mean(gradients, axis=(1, 2)) # (C,)

        # Weighted combination of activations
        cam = np.zeros(activations.shape[1:], dtype=np.float32) # (H_out, W_out)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # Apply ReLU to the CAM
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_image.shape[3], input_image.shape[2])) # Resize to input image size
        cam = cam - np.min(cam) # Normalize to 0-1
        if np.max(cam) > 0: # Avoid division by zero
            cam = cam / np.max(cam)
        else:
            cam = np.zeros_like(cam) # If all zeros, keep it all zeros

        return cam, target_category, output.cpu().detach().numpy()

def show_cam_on_image(image_for_overlay, cam, output_path):
    """ Overlays the Grad-CAM heatmap on the original image and saves it.
    Args:
        image_for_overlay (PIL.Image or np.ndarray): The original image (PIL Image or NumPy array) to overlay the CAM on.
        cam (np.ndarray): The normalized Grad-CAM heatmap (0-1).
        output_path (str): Path to save the output image.
    """
    # Convert image_for_overlay to NumPy array if it's a PIL Image
    if isinstance(image_for_overlay, Image.Image):
        img = np.array(image_for_overlay.convert('RGB')) # Ensure 3 channels for overlay
    elif isinstance(image_for_overlay, np.ndarray):
        img = image_for_overlay
        if img.ndim == 2: # Convert grayscale to 3 channels
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.ndim == 3 and img.shape[0] == 1: # (1,H,W) to (H,W,3)
            img = cv2.cvtColor(img.squeeze(0), cv2.COLOR_GRAY2RGB)
        elif img.ndim == 3 and img.shape[2] == 1: # (H,W,1) to (H,W,3)
            img = cv2.cvtColor(img.squeeze(2), cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError("image_for_overlay must be a PIL Image or NumPy array")

    img = np.float32(img) / 255

    # Resize CAM to match image dimensions if needed
    if cam.shape[0] != img.shape[0] or cam.shape[1] != img.shape[1]:
        cam = cv2.resize(cam, (img.shape[1], img.shape[0]))

    # Convert CAM to heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255

    # Overlay heatmap on image
    cam_on_image = heatmap + img
    cam_on_image = cam_on_image / np.max(cam_on_image)

    cv2.imwrite(output_path, np.uint8(255 * cam_on_image))

def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for a medical image.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained fine-tuned model checkpoint.")
    parser.add_argument("--image_path", type=str, required=True, help="Path to the input medical image (.npy or .png).")
    parser.add_argument("--output_dir", type=str, default="grad_cam_outputs", help="Directory to save Grad-CAM visualizations.")
    parser.add_argument("--target_category", type=int, default=None, help="Target class index for Grad-CAM (default: highest predicted class).")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the directory containing processed .npy images (used for dataset init to get label names).")
    parser.add_argument("--labels_csv_path", type=str, required=True, help="Path to the CSV file containing image labels (used for dataset init to get label names).")
    parser.add_argument("--image_size", type=int, default=224, help="Input image size (e.g., 224 for 224x224).")
    parser.add_argument("--num_channels", type=int, default=1, help="Number of input image channels (e.g., 1 for grayscale).")
    parser.add_argument("--backbone", type=str, default="resnet18", help="Backbone model to use (e.g., resnet18, resnet34).")
    parser.add_argument("--mean", type=float, default=0.5, help="Mean for image normalization.")
    parser.add_argument("--std", type=float, default=0.5, help="Standard deviation for image normalization.")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model (FineTuneModel)
    simsiam_backbone = ResNetBackbone(name=args.backbone, num_channels=args.num_channels)
    
    # To get num_output_classes, we need to initialize a dummy LabeledMedicalDataset
    dummy_dataset = LabeledMedicalDataset(
        data_dir=args.data_dir,
        labels_csv_path=args.labels_csv_path,
        image_size=args.image_size,
        mean=(args.mean,),
        std=(args.std,)
    )
    num_output_classes = len(dummy_dataset.all_labels)
    all_label_names = dummy_dataset.all_labels
    del dummy_dataset # Clean up dummy dataset

    model = FineTuneModel(simsiam_backbone, num_output_classes).to(device)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # Get target layer for Grad-CAM (e.g., the last convolutional layer of the backbone)
    # For ResNet18/34, this is typically layer4[1].conv2 or similar. Let's pick layer4.
    # We need to be careful here, as the exact layer might depend on the ResNet version.
    # For simplicity, let's target model.backbone.resnet.layer4[-1] as the last conv block.
    target_layer = model.backbone.resnet.layer4[-1]

    # Prepare image
    if args.image_path.endswith('.npy'):
        image_np = np.load(args.image_path)
        if image_np.ndim == 3 and image_np.shape[0] == 1: # (1, H, W) to (H, W)
            image_np = image_np.squeeze(0)
        elif image_np.ndim == 3: # (H, W, C) to (H, W) if it's a color image that needs grayscale
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        image_pil = Image.fromarray(image_np)
    elif args.image_path.endswith('.png'):
        image_pil = Image.open(args.image_path).convert('L') # Convert to grayscale
    else:
        raise ValueError("Unsupported image format. Please provide .npy or .png files.")

    # Apply validation transforms to the input image for the model
    aug_pipeline = MedicalImageAugmentation(image_size=args.image_size, mean=args.mean, std=args.std)
    val_transform = aug_pipeline.get_validation_transforms()
    input_tensor = val_transform(image_pil).unsqueeze(0).to(device) # Add batch dimension

    # Initialize Grad-CAM
    grad_cam = GradCAM(model, target_layer)

    # Generate CAM
    cam, predicted_category, predictions = grad_cam.forward(input_tensor, args.target_category)

    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)

    # Save visualization
    base_name = os.path.basename(args.image_path).split('.')[0]
    output_filename = f"{base_name}_grad_cam_{all_label_names[predicted_category].replace(' ', '_')}.jpg"
    output_path = os.path.join(args.output_dir, output_filename)
    
    show_cam_on_image(image_pil, cam, output_path)
    print(f"Grad-CAM visualization saved to: {output_path}")
    print(f"Predicted class: {all_label_names[predicted_category]} (Score: {torch.sigmoid(torch.tensor(predictions[0, predicted_category])).item():.4f})")
    if args.target_category is not None:
        print(f"Target class for CAM: {all_label_names[args.target_category]}")

if __name__ == "__main__":
    main()
