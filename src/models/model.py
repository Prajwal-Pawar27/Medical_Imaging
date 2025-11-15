import torch
import torch.nn as nn

class FineTuneModel(nn.Module):
    def __init__(self, backbone, num_output_classes):
        super().__init__()
        self.backbone = backbone
        # Remove the projection head if it exists from SimSiam's backbone
        if hasattr(self.backbone, 'projector'):
            del self.backbone.projector

        # Ensure the backbone's classification head is removed
        if hasattr(self.backbone.resnet, 'fc'):
            self.backbone.resnet.fc = nn.Identity()
        if hasattr(self.backbone.resnet, 'head'):
            self.backbone.resnet.head = nn.Identity()

        # Reliably get output features size from backbone using a dummy forward pass
        dummy_input = torch.randn(1, self.backbone.num_channels, 224, 224) # Assuming 224x224 input
        with torch.no_grad():
            dummy_output = self.backbone(dummy_input)
        feature_dim = dummy_output.shape[1] if len(dummy_output.shape) == 2 else dummy_output.flatten(1).shape[1]

        self.classifier = nn.Linear(feature_dim, num_output_classes)

    def forward(self, x):
        features = self.backbone(x)
        # Ensure features are flattened before passing to the classifier
        if features.ndim > 2:
            features = torch.flatten(features, 1) # Flatten starting from dimension 1
        output = self.classifier(features)
        return output
