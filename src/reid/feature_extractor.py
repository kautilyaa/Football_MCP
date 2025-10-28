# src/reid/feature_extractor.py
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import numpy as np

class PlayerReIDModel(nn.Module):
    def __init__(self, feature_dim=512):
        super().__init__()
        # Use ResNet50 as backbone
        resnet = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(2048, feature_dim)
        self.bn = nn.BatchNorm1d(feature_dim)
        
    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.bn(x)
        x = nn.functional.normalize(x, p=2, dim=1)
        return x

class FeatureExtractor:
    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PlayerReIDModel().to(self.device)
        
        if model_path:
            self.model.load_state_dict(torch.load(model_path))
        
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def extract(self, image_crop):
        """Extract features from player crop"""
        with torch.no_grad():
            img_tensor = self.transform(image_crop).unsqueeze(0).to(self.device)
            features = self.model(img_tensor)
            return features.cpu().numpy().squeeze()
    
    def compute_similarity(self, feat1, feat2):
        """Cosine similarity between features"""
        return np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2))