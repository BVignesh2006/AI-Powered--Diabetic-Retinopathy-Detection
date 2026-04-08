import torch
from torchvision import models
import os

def generate_dummy_model():
    """
    Generates a dummy EfficientNet-B3 architecture saved weight bundle (.pth) 
    so the Flask app can execute diagnostics out of the box with randomized weights, 
    preventing runtime weights mismatches if user hasn't dropped trained state frames set yet.
    """
    print("Initializing architecture model layers config...")
    model = models.efficientnet_b3(weights=None)
    
    # Matching classifier head sizing matrix config to app stream setup
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(num_ftrs, 2)
    
    output_path = 'dr_model.pth'
    torch.save(model.state_dict(), output_path)
    print(f"Success! Model file created at absolute path: {os.path.abspath(output_path)}")

if __name__ == '__main__':
    generate_dummy_model()
