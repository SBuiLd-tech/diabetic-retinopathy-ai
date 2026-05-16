
# Diabetic Retinopathy AI — ResNet18 + Grad-CAM
# Author: SBuiLd-tech
# Built with PyTorch, torchvision, grad-cam

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import numpy as np
import os

# ── Config ──────────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001
NUM_CLASSES = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CATEGORIES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]

# ── Dataset ─────────────────────────────────────────
class DRDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = Image.open(self.df["image_path"].iloc[idx]).convert("RGB")
        label = self.df["severity"].iloc[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

# ── Transforms ──────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

# ── Model ────────────────────────────────────────────
def build_model():
    model = models.resnet18(weights="IMAGENET1K_V1")
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)

print("DR AI pipeline loaded ✅")
