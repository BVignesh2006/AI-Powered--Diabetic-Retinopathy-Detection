import os
import torch
import cv2
import numpy as np
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image

# This finds the exact folder where THIS file (ml_engine.py) is saved
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Note: dr_model_winning.pth is in the parent Workspace directory 'New folder'
MODEL_PATH = os.path.join(os.path.dirname(BASE_DIR), 'dr_model_winning.pth')

def get_model():
    model = models.efficientnet_b3(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(num_ftrs, 2)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
        print(f"✅ Success: Loaded {MODEL_PATH}")
    else:
        print(f"❌ ERROR: Model not found at {MODEL_PATH}")
        # List files in directory to help you debug during the demo
        print(f"Files in this folder: {os.listdir(BASE_DIR)}")
        
    model.eval()
    return model

def apply_ben_graham_filter(image_path):
    """
    Applies-Ben-Graham Gaussian Blur subtraction for high contrast vessel imaging structures.
    """
    img = cv2.imread(image_path)
    # Convert BGR to RGB formatting as expected by app pipelines
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    a = cv2.GaussianBlur(img, (0, 0), sigmaX=30)
    img = cv2.addWeighted(img, 4, a, -4, 128)
    
    return img

def predict_dr(processed_img_np):
    """
    Passes preprocessed matrix image buffer into EfficientNet parameters config triggers.
    """
    model = get_model()
    
    transform = transforms.Compose([
        transforms.Resize((300, 300)), # EfficientNet-B3 standard parameters
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_pil = Image.fromarray(processed_img_np.astype('uint8'))
    tensor = transform(img_pil).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, preds = torch.max(probs, 1)
        
    # Map index Alphabetically: [D]iabetic Retinopathy vs [H]ealthy
    labels = ['Diabetic Retinopathy', 'Healthy']
    
    return labels[preds.item()], confidence.item() * 100

def generate_heatmap(unique_filename, processed_img_np, upload_folder):
    """
    Attaches Grad CAM gradients to feature bottlenecks matrices triggers updates setup setups.
    """
    model = get_model()
    target_layers = [model.features[-1]] # Ultimate features layer
    
    cam = GradCAM(model=model, target_layers=target_layers)
    
    transform = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_pil = Image.fromarray(processed_img_np.astype('uint8'))
    tensor = transform(img_pil).unsqueeze(0)
    
    grayscale_cam = cam(input_tensor=tensor)
    grayscale_cam = grayscale_cam[0, :] # Batch item 1
    
    img_resized = img_pil.resize((300, 300))
    img_np_float = np.array(img_resized) / 255.0
    
    visualization = show_cam_on_image(img_np_float, grayscale_cam, use_rgb=True)
    
    heatmap_filename = f"heatmap_{unique_filename}"
    heatmap_path = os.path.join(upload_folder, heatmap_filename)
    
    # Direct save as BGR formatting frames dashboards accurately
    cv2.imwrite(heatmap_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
    
    return heatmap_filename