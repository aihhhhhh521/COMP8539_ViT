import torch
from vit_pytorch import ViT

img = torch.randn(1, 3, 224, 224)

v = ViT(
    image_size=224,
    patch_size=16,
    dim=128,
    num_classes=1000,
    depth=12,
    heads=8,
    mlp_dim=2048,
    dropout=0.1,
)

predict = v(img)

print(predict.argmax())