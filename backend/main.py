from fastapi import FastAPI
from contextlib import asynccontextmanager
import torch
import numpy as np
import pandas as pd
import os
from starlette.middleware.cors import CORSMiddleware # Import CORSMiddleware

from src.models.backbone import ResNetBackbone
from src.models.model import FineTuneModel
from src.datasets.medical_dataset import LabeledMedicalDataset
from src.utils.advanced_augmentations import MedicalImageAugmentation
from fastapi import UploadFile, File # Import UploadFile and File
from io import BytesIO
from PIL import Image
from src.grad_cam import GradCAM # Import GradCAM and show_cam_on_image
from src.grad_cam import show_cam_on_image
import base64

# --- Configuration Parameters (Match your training args) ---
# These should ideally be loaded from a config file or passed as environment variables
IMAGE_SIZE = 224
NUM_CHANNELS = 1
BACKBONE_NAME = "resnet18"
MODEL_PATH = "best_advanced_fine_tuned_model.pth"

# Dynamically construct absolute paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
LABELS_CSV_PATH = os.path.join(BASE_DIR, "..", "data", "Data_Entry_2017_v2020.csv")
DATA_DIR = os.path.join(BASE_DIR, "..", "data", "processed") + os.sep # Ensure trailing slash
MODEL_PATH = os.path.join(BASE_DIR, "..", "best_advanced_fine_tuned_model.pth") # Construct absolute path

MEAN = 0.5
STD = 0.5

# Global variables to store model, device, label info, and transforms
# These will be initialized once at startup
ml_models = {}

# --- Image Preprocessing Helper for FastAPI ---
def preprocess_image(image_file_content: bytes, transform):
    # Determine image type and open with PIL
    try:
        # Attempt to open as a PIL Image first (handles PNG, JPG, JPEG)
        image_pil = Image.open(BytesIO(image_file_content)).convert('L') # Convert to grayscale
    except Exception:
        # If not a standard image format, try to load as NPY
        try:
            image_np = np.load(BytesIO(image_file_content))
            if image_np.ndim == 3 and image_np.shape[0] == 1: # (1, H, W) to (H, W)
                image_np = image_np.squeeze(0)
            elif image_np.ndim == 3 and image_np.shape[-1] == 3: # If RGB, convert to grayscale
                image_np = np.array(Image.fromarray(image_np).convert('L'))
            
            if image_np.ndim == 2:
                image_pil = Image.fromarray(image_np.astype(np.uint8))
            else: # Handle cases like (H,W,C) where C is 1 but might be misinterpreted.
                image_pil = Image.fromarray(image_np.squeeze().astype(np.uint8))
                
        except Exception as e:
            raise ValueError(f"Unsupported image format or corrupt file: {e}")

    # Apply the validation transforms
    input_tensor = transform(image_pil).unsqueeze(0) # Add batch dimension
    return image_pil, input_tensor

# --- Grad-CAM Helper Function for FastAPI ---
async def generate_grad_cam_image(model, device, transform, image_content: bytes, all_label_names, target_disease: str = None):
    # Determine image type and open with PIL
    original_pil_image, input_tensor = preprocess_image(image_content, transform)

    # Move input_tensor to the correct device (GPU)
    input_tensor = input_tensor.to(device)
    
    # Get target layer for Grad-CAM (e.g., the last convolutional layer of the backbone)
    # For ResNet18/34, this is typically model.backbone.resnet.layer4[-1]
    target_layer = model.backbone.resnet.layer4[-1] # Assuming ResNet backbone

    # Initialize Grad-CAM
    grad_cam_instance = GradCAM(model, target_layer)

    target_category = None
    if target_disease:
        try:
            target_category = all_label_names.index(target_disease)
        except ValueError:
            raise ValueError(f"Target disease '{target_disease}' not found in model labels.")

    # Generate CAM
    cam, predicted_category, predictions = grad_cam_instance.forward(input_tensor, target_category)

    # Convert the original PIL image to the correct mode (e.g., RGB) for overlay if it's grayscale
    image_for_overlay_pil = original_pil_image.convert('RGB')

    # Create a buffer to save the image to
    buffered = BytesIO()
    
    # Temporarily save the image to a buffer, then read it back for base64 encoding
    # show_cam_on_image expects an output_path, so we'll modify it to write to BytesIO
    # For now, let's adapt the show_cam_on_image to return an image in memory or save to BytesIO
    
    # A temporary file path is still needed for show_cam_on_image due to its current implementation.
    # We will save to a temporary location and then read it.
    temp_cam_output_path = "temp_grad_cam_output.jpg"
    show_cam_on_image(image_for_overlay_pil, cam, temp_cam_output_path)
    
    with open(temp_cam_output_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
    
    # Clean up the temporary file
    os.remove(temp_cam_output_path)

    predicted_label = all_label_names[predicted_category]

    return encoded_image, predicted_label

def load_ml_resources():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load label info
    dummy_dataset = LabeledMedicalDataset(
        data_dir=DATA_DIR,
        labels_csv_path=LABELS_CSV_PATH,
        image_size=IMAGE_SIZE,
        mean=(MEAN,),
        std=(STD,),
        transform=None,
        is_train=False
    )
    all_label_names = dummy_dataset.all_labels
    num_output_classes = len(all_label_names)
    del dummy_dataset # Clean up dummy dataset

    # Load model
    simsiam_backbone = ResNetBackbone(name=BACKBONE_NAME, num_channels=NUM_CHANNELS)
    model = FineTuneModel(simsiam_backbone, num_output_classes).to(device)
    
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval() # Set model to evaluation mode

    # Get transforms for inference
    aug_pipeline = MedicalImageAugmentation(image_size=IMAGE_SIZE, mean=MEAN, std=STD)
    transform = aug_pipeline.get_validation_transforms()

    ml_models["model"] = model
    ml_models["device"] = device
    ml_models["all_label_names"] = all_label_names
    ml_models["num_output_classes"] = num_output_classes
    ml_models["transform"] = transform

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model and other resources at startup
    load_ml_resources()
    print("ML models loaded and ready!")
    yield
    # Clean up resources (optional, as processes might be terminated)
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8081", "http://localhost:8083", "http://localhost:8082"],  # Allows requests from your React frontend
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

@app.get("/status")
def get_status():
    return {"status": "Backend is running!"}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    # Read image file content
    image_content = await file.read()

    model = ml_models["model"]
    device = ml_models["device"]
    transform = ml_models["transform"]
    all_label_names = ml_models["all_label_names"]

    try:
        original_pil_image, input_tensor = preprocess_image(image_content, transform)
    except ValueError as e:
        return {"error": str(e)}

    # Perform Inference
    with torch.no_grad():
        input_tensor = input_tensor.to(device)
        outputs = model(input_tensor) # Logits
        probabilities = torch.sigmoid(outputs).cpu().numpy().flatten()
      
    # NEW LOGIC FOR HERNIA-SPECIFIC PREDICTION
    hernia_prediction_index = -1
    other_max_confidence = 0.0
    hernia_label = "Hernia" # Ensure this matches the label in Data_Entry_2017_v2020.csv

    for i, label in enumerate(all_label_names):
        if label == hernia_label:
            hernia_prediction_index = i
        else:
            if probabilities[i] > other_max_confidence:
                other_max_confidence = probabilities[i]
    
    response_message = ""
    if hernia_prediction_index != -1 and probabilities[hernia_prediction_index] > other_max_confidence:
        response_message = f"The X-ray is of {hernia_label} with a confidence of {probabilities[hernia_prediction_index]*100:.2f}%."
    elif hernia_prediction_index != -1 and probabilities[hernia_prediction_index] > 0.5: # Optional: if Hernia confidence is high but not highest
        response_message = f"The X-ray shows indications of {hernia_label} (confidence: {probabilities[hernia_prediction_index]*100:.2f}%)."
    else:
        response_message = "The X-ray is not Hernia."
    
    return {"filename": file.filename, "result": response_message}

@app.post("/gradcam")
async def get_grad_cam(
    file: UploadFile = File(...),
    target_disease: str = None # Optional target disease for Grad-CAM
):
    image_content = await file.read()

    model = ml_models["model"]
    device = ml_models["device"]
    transform = ml_models["transform"]
    all_label_names = ml_models["all_label_names"]

    try:
        encoded_cam_image, predicted_label = await generate_grad_cam_image(
            model, device, transform, image_content, all_label_names, target_disease
        )
    except ValueError as e:
        return {"error": str(e)}

    return {
        "filename": file.filename,
        "predicted_class": predicted_label,
        "grad_cam_image": encoded_cam_image
    }
