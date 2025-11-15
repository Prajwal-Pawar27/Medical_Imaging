import torch.nn as nn
import torchvision.models as models

class ResNetBackbone(nn.Module):
    def __init__(self, name='resnet18', pretrained=False, num_channels=1):
        super(ResNetBackbone, self).__init__()
        self.num_channels = num_channels # Store num_channels
        if name == 'resnet18':
            self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        elif name == 'resnet34':
            self.resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        else:
            raise ValueError(f"Unsupported ResNet backbone: {name}")

        # Modify the first convolution layer for single-channel medical images
        if num_channels != 3:
            self.resnet.conv1 = nn.Conv2d(
                num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        # Remove the fully connected layer (classification head)
        self.resnet.fc = nn.Identity()

    def forward(self, x):
        return self.resnet(x)
