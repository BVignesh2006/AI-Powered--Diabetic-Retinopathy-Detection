import torch
from torchvision import models
import torch.nn as nn

model = models.efficientnet_b3(weights=None)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, 2)

print("EfficientNet-B3 Architecture Sample:")
print(model.features[-1]) # Last feature layer structure
