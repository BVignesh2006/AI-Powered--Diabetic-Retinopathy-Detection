import torch
import torch.nn as nn
from torchvision import models
from pytorch_grad_cam import GradCAM

model = models.efficientnet_b3(weights=None)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, 2)

target_layers = [model.features[-1]]
cam = GradCAM(model=model, target_layers=target_layers)
print("GradCAM loaded successfully")
