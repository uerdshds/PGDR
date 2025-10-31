import torch
import torch.nn as nn
import torch.nn.functional as F

class LightWeightTransformer(nn.Module):
    def __init__(self, dim, heads=1, dim_head=None):
        super().__init__()
        if dim_head is None:
            dim_head = dim
        self.scale = dim_head ** -0.5
        inner_dim = heads * dim_head
        self.heads = heads
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.reshape(b, n, h, -1), qkv)
        dots = torch.einsum('bhic,bhjc->bhij', q, k) * self.scale
        attn = dots.softmax(dim=-1)
        out = torch.einsum('bhij,bhjc->bhic', attn, v)
        out = out.reshape(b, n, -1)
        return self.to_out(out)


class SpatiallyVaryingPriorExtractor(nn.Module):
    def __init__(self, input_channels=3, hidden_channels=64, output_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, output_channels, kernel_size=1), 
            nn.Sigmoid()  
        )

    def forward(self, img_tensor):

        img_tensor_permuted = img_tensor.permute(0, 3, 1, 2)  
        prior_map = self.net(img_tensor_permuted)  
        return prior_map.permute(0, 2, 3, 1) 

class SimilarityModule(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.conv = nn.Conv2d(channels * 3, channels, kernel_size=1)  # Adjusted for 3 inputs
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channels, 1)

    def forward(self, x_mean, img_tensor, transformed_img_tensor):
        # Concatenate x_mean, img_tensor and transformed_img_tensor along the channel dimension
        combined = torch.cat([x_mean, img_tensor, transformed_img_tensor], dim=-1).permute(0, 3, 1, 2)  # [b, 3*c, m, n]
        
        # Pass through convolutional layer for feature extraction
        x = self.act(self.norm(self.conv(combined)))
        
        # Apply global pooling to get a single vector per batch element
        x = self.global_pool(x)
        
        # Flatten and pass through fully connected layer to obtain cs_sim
        cs_sim = self.fc(x.view(x.size(0), -1)).unsqueeze(-1).unsqueeze(-1).expand_as(img_tensor)
        
        return cs_sim

class ScatteringLightTransformerTensor(nn.Module):
    def __init__(self, channels=3, transformer_heads=1):
        super().__init__()
        self.transformer = LightWeightTransformer(dim=channels, heads=transformer_heads)
        

        self.prior_map_extractor = SpatiallyVaryingPriorExtractor(input_channels=channels, 
                                                                  hidden_channels=64, 
                                                                  output_channels=channels)
        
        self.similarity_module = SimilarityModule(channels=channels)

    def forward(self, img_tensor):
        b, m, n, c = img_tensor.shape
        

        imgvec = img_tensor.reshape(b, -1, c)

        transformed_imgvec = self.transformer(imgvec)
        

        transformed_img_tensor = transformed_imgvec.reshape(b, m, n, c)
        

        x_mean = self.prior_map_extractor(img_tensor) 
        

        cs_sim = self.similarity_module(x_mean, img_tensor, transformed_img_tensor)

        scattering_light = cs_sim * (img_tensor.sum(dim=-1, keepdim=True) / torch.max((x_mean.sum(dim=-1, keepdim=True)), torch.tensor(0.001, device=img_tensor.device))) * x_mean
        
        return scattering_light