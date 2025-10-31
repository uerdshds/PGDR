import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.optim as optim


class AtmosphereHead(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=64):
        super(AtmosphereHead, self).__init__()
        
        self.conv_stack = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim // 2, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim // 2, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Conv2d(hidden_dim, 4, kernel_size=1) 
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        features = self.conv_stack(x)
        pooled_features = self.gap(features)
        output_map = self.fc(pooled_features)
        output_map = self.sigmoid(output_map)
        return output_map.squeeze(-1).squeeze(-1)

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

class ScatterLightUpdater(nn.Module):
    def forward(self, scatterlight, scatter_est_unsqueezed, sek_unsqueezed):
        scatterlight = scatterlight * (scatter_est_unsqueezed <= sek_unsqueezed) + \
                       (2/3 * sek_unsqueezed - scatterlight) * (scatter_est_unsqueezed > sek_unsqueezed)
        return scatterlight



class AtmosphereEstimator(nn.Module):
    def __init__(self, channels=3, transformer_heads=1, search_ratio=0.001): # 
        super().__init__()

        self.atmosphere_head = AtmosphereHead(in_channels=channels)

    def forward(self, img_tensor, scatter_est):
        b, m, n, c = img_tensor.shape

        img_for_cnn = img_tensor.permute(0, 3, 1, 2).contiguous()

        head_output = self.atmosphere_head(img_for_cnn)  #  (B, 4)
        

        atmosphere_vector = head_output[:, :3]  # (B, 3)
        sek = head_output[:, 3].unsqueeze(-1)    # (B, 1)

        atmosphere = atmosphere_vector.view(b, 1, 1, c).expand(b, m, n, c)
        sek_unsqueezed = sek.unsqueeze(-1).unsqueeze(-1).expand(b, m, n, 1)
        scatter_est_unsqueezed = scatter_est.unsqueeze(-1)
        
        return atmosphere, sek_unsqueezed, scatter_est_unsqueezed


class AtmosphereTransformerTensor(nn.Module):
    def __init__(self, channels=3, transformer_heads=1, search_ratio=0.001):
        super().__init__()
        self.scatter_light_transformer = LightWeightTransformer(dim=channels, heads=transformer_heads)
        self.atmosphere_estimator = AtmosphereEstimator(channels=channels, transformer_heads=transformer_heads)
        self.scatter_light_updater = ScatterLightUpdater()

    def forward(self, img_tensor, scatterlight):
        b, m, n, c = img_tensor.shape
        
        scatter_est = self.scatter_light_transformer(scatterlight.view(b, -1, c)).view(b, m, n, c).sum(dim=-1)
        
        atmosphere, sek_unsqueezed, scatter_est_unsqueezed = self.atmosphere_estimator(img_tensor, scatter_est)
        
        updated_scatterlight = self.scatter_light_updater(scatterlight, scatter_est_unsqueezed, sek_unsqueezed)
        
        return atmosphere, updated_scatterlight


class AtmosphereTransformer(nn.Module):
    def __init__(self, d_model=3, nhead=1, num_layers=1, dim_feedforward=64):
        super(AtmosphereTransformer, self).__init__()
        
        # Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    
    def forward(self, image, scatterlight):
        b, m, n, c = image.shape  
        scatter_est = scatterlight.sum(dim=-1)  
        n_pixels = scatter_est.numel() // b 
        n_search_pixels = int(n_pixels * 0.001)  


        image_vec = image.view(b, m * n, c) 
        scatter_est_flattened = scatter_est.view(b, -1)  


        indices = scatter_est_flattened.argsort(dim=1, descending=True)[:, :n_search_pixels]

        atmosphere = torch.stack([image_vec[i, idx].mean(dim=0) for i, idx in enumerate(indices)]) 

        atmosphere = atmosphere.view(b, 1, 1, 3).expand(b, m, n, 3)  


        sek = scatter_est_flattened.gather(1, indices[:, [-1]]) 


        sek_unsqueezed = sek.unsqueeze(-1).unsqueeze(-1)  
        sek_unsqueezed = sek_unsqueezed.expand(b, m, n, 1)  


        scatter_est_unsqueezed = scatter_est.unsqueeze(-1) 

        scatterlight = scatterlight * (scatter_est_unsqueezed <= sek_unsqueezed) + \
                    (2/3 * sek_unsqueezed - scatterlight) * (scatter_est_unsqueezed > sek_unsqueezed)

        return atmosphere, scatterlight

if __name__ == "__main__":
    model = AtmosphereTransformer().cuda()
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    img_old = torch.randn(1, 256, 256, 3, requires_grad=True).cuda()
    scatterlight_old = torch.randn(1, 256, 256, 1, requires_grad=True).cuda()
    
    pred_atm, pred_scatterlight = model(img_old, scatterlight_old)
    
    target = torch.randn_like(pred_atm).cuda()
    loss = torch.mean((pred_atm - target) ** 2)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Loss: {loss.item()}")