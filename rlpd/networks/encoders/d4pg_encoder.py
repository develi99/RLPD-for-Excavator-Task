from typing import Sequence

import flax.linen as nn
import jax.numpy as jnp

from rlpd.networks import default_init


class D4PGEncoder(nn.Module):
    features: Sequence[int] = (32, 32, 32, 32)
    filters: Sequence[int] = (2, 1, 1, 1)
    strides: Sequence[int] = (2, 1, 1, 1)
    padding: str = "VALID"

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        assert len(self.features) == len(self.strides)

        for features, filter_, stride in zip(self.features, self.filters, self.strides):
            x = nn.Conv(
                features,
                kernel_size=(filter_, filter_),
                strides=(stride, stride),
                kernel_init=default_init(),
                padding=self.padding,
            )(x)
            x = nn.relu(x)

        return x.reshape((*x.shape[:-3], -1))








# import jax
# from flaxmodels.resnet import ResNet18

# class ResNet18Encoder(nn.Module):
#     layer: str = "block3_1"
#     train: bool = False

#     def setup(self):
#         self.model = ResNet18(output="activations", pretrained="imagenet")
        

#     def __call__(self, x, train: bool = False):

#         feats = self.model(x, train=train)  # jetzt train kommt von Argument
#         x = feats[self.layer]
#         x = x.reshape((x.shape[0], -1))  # Flatten
        
#         # remove batch dim if B=1 (PixelMultiplexer init case)
#         if x.shape[0] == 1:
#             x = x[0]

#         return x

# class ResNet18Encoder(nn.Module):
#     layer: str = "block3_1"
#     train: bool = False

#     def setup(self):
#         self.model = ResNet18(output="activations", pretrained="imagenet")

#     def __call__(self, x, train: bool = False):
#         feats = self.model(x, train=train)
#         x = feats[self.layer]
#         x = x.reshape((x.shape[0], -1))  # Flatten

#         # remove batch dim if B=1 (PixelMultiplexer init case)
#         if x.shape[0] == 1:
#             x = x[0]

#         return x

#     def make_forward(self, variables):
#         self.forward = jax.jit(lambda x: self.apply(variables, x, train=False))







import torch
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights
import numpy as np

class ResNet18Encoder:
    def __init__(self, layer_name="layer3", pretrained=True, device=None, image_size=224):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer_name = layer_name
        self.image_size = image_size

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = resnet18(weights=weights)
        self.model.eval().to(self.device)

        # Dynamisches Preprocessing
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize(self.image_size),   # optional
            T.CenterCrop(self.image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

        self.features = None

        def _hook_fn(module, input, output):
            self.features = output
        self._hook_fn = _hook_fn

        layer = dict([*self.model.named_modules()])[layer_name]
        layer.register_forward_hook(self._hook_fn)

    def forward(self, x_np):
        # Normierung, falls uint8
        if x_np.dtype == np.uint8:
            x_np = x_np.astype(np.float32) / 255.0

        # Reset features vor jedem Forward-Pass
        self.features = None

        # Input-Dimension prüfen
        # Einzelbild: (H,W) oder (H,W,C)
        # Batch: (B,H,W,C)
        if x_np.ndim == 2:  # H x W → expand channel
            x_np = np.expand_dims(x_np, axis=-1)  # H x W x 1
        if x_np.ndim == 4:  # B x H x W x C → einzelne Bilder transformieren
            imgs = [self.transform(img) for img in x_np]
            x_t = torch.stack(imgs, dim=0).to(self.device)
        else:  # H x W x C oder H x W x 1
            x_t = self.transform(x_np).unsqueeze(0).to(self.device)  # Batch dim hinzufügen

        # Sicherstellen, dass Channels vorne sind (C x H x W)
        if x_t.shape[1] not in [1, 3]:
            x_t = x_t.permute(0, 3, 1, 2)  # B x H x W x C → B x C x H x W

        with torch.no_grad():
            _ = self.model(x_t)

        # Hook prüfen
        if self.features is None:
            raise RuntimeError("Hook didn't capture features. Layer name correct?")

        feat = self.features
        if feat.ndim == 4:  # (B,C,H,W)
            feat = torch.flatten(feat, start_dim=1)
        return feat.cpu().numpy()


    def forward_batch(self, x_list):

        self.features = None

        tensors = [
            self.transform(
                img.astype(np.float32)/255.0 if img.dtype == np.uint8 else img
            )
            for img in x_list
        ]

        x_t = torch.stack(tensors, dim=0).to(self.device)

        with torch.no_grad():
            _ = self.model(x_t)

        feat = self.features

        if feat.ndim == 4:
            feat = torch.flatten(feat, start_dim=1)

        return feat.cpu().numpy()