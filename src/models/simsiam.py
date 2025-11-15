import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.backbone import ResNetBackbone

class ProjectionMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(ProjectionMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(out_dim, affine=False) # No affine in BN for output
        )

    def forward(self, x):
        return self.net(x)

class PredictionMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(PredictionMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim) # Output layer has no BN
        )

    def forward(self, x):
        return self.net(x)

class SimSiam(nn.Module):
    def __init__(self, backbone_name='resnet18', proj_hidden_dim=2048, proj_out_dim=2048, pred_hidden_dim=512, num_channels=1):
        super(SimSiam, self).__init__()

        self.backbone = ResNetBackbone(name=backbone_name, num_channels=num_channels)
        
        # Get the output dimension of the backbone
        # A common way to get this is to pass a dummy tensor
        # For ResNet18/34, it's 512 for the last layer before FC
        if backbone_name == 'resnet18' or backbone_name == 'resnet34':
            feature_dim = 512
        else:
            raise ValueError(f"Feature dimension not defined for backbone: {backbone_name}")

        self.projector = ProjectionMLP(feature_dim, proj_hidden_dim, proj_out_dim)
        self.predictor = PredictionMLP(proj_out_dim, pred_hidden_dim, proj_out_dim)

    def forward(self, x1, x2):
        # Get features from backbone
        f1 = self.backbone(x1)
        f2 = self.backbone(x2)

        # Project features
        z1 = self.projector(f1)
        z2 = self.projector(f2)

        # Predict from one, compare to the other (stop-gradient)
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)

        # Calculate loss: negative cosine similarity
        loss = -(F.cosine_similarity(p1, z2.detach(), dim=-1).mean() + \
                 F.cosine_similarity(p2, z1.detach(), dim=-1).mean()) / 2
        return loss
