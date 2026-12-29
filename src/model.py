import torch.nn as nn
from torchvision.models import resnet18

def get_model(num_classes=10):
    model = resnet18(num_classes=num_classes)
    model.conv1 =  nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=1, bias=False)
    model.maxpool = nn.Identity()
    # TODO: model.conv1 = a new Conv2d layer: 3 in-channels, 64 out-channels,
    #       kernel_size=3, stride=1, padding=1, bias=False
    # TODO: model.maxpool = nn.Identity()
    return model

if __name__ == "__main__":
    import torch
    model = get_model()
    x = torch.randn(8, 3, 32, 32)   # fake batch of 8 images
    print(model(x).shape)