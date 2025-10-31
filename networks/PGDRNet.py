import torch
import torch.nn as nn
import torch.nn.functional as F

from .scatteringLightTransformer import ScatteringLightTransformerTensor
from .AtmosphereTransformer import AtmosphereTransformerTensor
from .HyDec import resblock, HyLevel

class UNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.resblock = resblock(dim=out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.resblock(x)
        x = F.relu(self.bn2(self.conv2(x)))
        return x

def scattering_mask_sample_pytorch(I):
    I_permuted = I.permute(0, 3, 1, 2)
    mSize = min(I_permuted.shape[2], I_permuted.shape[3])
    r = 0.02 if mSize < 800 else (0.01 if mSize < 1500 else 0.005)
    I0 = F.interpolate(I_permuted, scale_factor=r, mode='area')
    Fs = F.interpolate(I0, size=I_permuted.shape[-2:], mode='bicubic', align_corners=False)
    return Fs.permute(0, 2, 3, 1)

class PGDRUNet(nn.Module):
    def __init__(self, omega=0.8, d_model=512, nhead=8, use_hyper_module=True, use_rank_one_prior=True, use_physical_expert=True, num_tasks=3, embedding_dim=64,
                 gate_use_temperature: bool=False, gate_temperature: float=1.0, gate_use_prior_bias: bool=False,
                 use_evidence_shrink: bool=False):  
        super(PGDRUNet, self).__init__()
        self.omega = omega
        self.use_hyper_module = use_hyper_module
        self.use_rank_one_prior = use_rank_one_prior
        self.use_physical_expert = use_physical_expert
        self.gate_use_temperature = gate_use_temperature
        self.gate_temperature = gate_temperature
        self.gate_use_prior_bias = gate_use_prior_bias
        self.use_evidence_shrink = use_evidence_shrink
        
        if self.use_rank_one_prior:
            self.slt = ScatteringLightTransformerTensor(channels=3, transformer_heads=1)
            self.atm = AtmosphereTransformerTensor(channels=3, transformer_heads=1)
            input_channels = 9
        else:
            self.slt = None
            self.atm = None
            input_channels = 3
        
        self.transformer_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=False)
        self.transformer_encoder = nn.TransformerEncoder(self.transformer_layer, num_layers=1)
        self.encoder1 = UNetBlock(input_channels, 64)
        self.encoder2 = UNetBlock(64, 128)
        self.encoder3 = UNetBlock(128, 256)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = UNetBlock(256, 512)
        self.resnet_block = resblock(dim=512)
        
        if self.use_hyper_module:
            self.task_embedding = nn.Embedding(num_tasks, embedding_dim)
            hyper_ch_fea = 512 + embedding_dim
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder3 = HyLevel(512, 256, num_heads=4, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', num_blocks=6, num_box=7, ch_fea=hyper_ch_fea, mlp_depth=3, use_physical_expert=self.use_physical_expert,
                                 gate_use_temperature=self.gate_use_temperature, gate_temperature=self.gate_temperature, gate_use_prior_bias=self.gate_use_prior_bias) if self.use_hyper_module else UNetBlock(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder2 = HyLevel(256, 128, num_heads=2, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', num_blocks=4, num_box=5, ch_fea=hyper_ch_fea, mlp_depth=3, use_physical_expert=self.use_physical_expert,
                                 gate_use_temperature=self.gate_use_temperature, gate_temperature=self.gate_temperature, gate_use_prior_bias=self.gate_use_prior_bias) if self.use_hyper_module else UNetBlock(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder1 = HyLevel(128, 64, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', num_blocks=4, num_box=5, ch_fea=hyper_ch_fea, mlp_depth=3, use_physical_expert=self.use_physical_expert,
                                 gate_use_temperature=self.gate_use_temperature, gate_temperature=self.gate_temperature, gate_use_prior_bias=self.gate_use_prior_bias) if self.use_hyper_module else UNetBlock(128, 64)
        self.out_conv = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, img, task_id=None):
        if self.use_rank_one_prior:
            initial_img = img.clone().permute(0, 2, 3, 1).contiguous()
            scattering_light = self.slt(initial_img)
            atmosphere, scattering_light = self.atm(initial_img, scattering_light)
            T = 1 - self.omega * scattering_light
            T_ini = scattering_mask_sample_pytorch(T)
            ShowR_d = (initial_img - atmosphere) / torch.max(T_ini, torch.tensor(0.001, device=img.device)) + atmosphere
            ShowR_d_permuted = ShowR_d.permute(0, 3, 1, 2).contiguous()
            u_net_input = torch.cat((img, atmosphere.permute(0, 3, 1, 2).contiguous(), scattering_light.permute(0, 3, 1, 2).contiguous()), dim=1)
        else:
            u_net_input = img
            ShowR_d_permuted = None 

        enc1 = self.encoder1(u_net_input)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        
        bottleneck = self.bottleneck(self.pool(enc3))
        b, c_b, h, w = bottleneck.shape
        bottleneck_flatten = bottleneck.flatten(2).permute(2, 0, 1)
        bottleneck_transformed = self.transformer_encoder(bottleneck_flatten)
        bottleneck_restored = bottleneck_transformed.permute(1, 2, 0).view(b, c_b, h, w)
        features_from_img = self.resnet_block(bottleneck_restored).mean(dim=(-1, -2))

        decoder_features = features_from_img
        if self.use_hyper_module:
            if task_id is None:
                task_id = torch.zeros(b, dtype=torch.long, device=img.device)
            task_features = self.task_embedding(task_id)
            decoder_features = torch.cat([features_from_img, task_features], dim=1)

        # optional evidence shrinkage alpha (default: no-op)
        alpha = None
        if self.use_evidence_shrink and ShowR_d_permuted is not None:
            # lightweight proxy: channelwise covariance energy ratio as r, local variance as ν proxy
            with torch.no_grad():
                x_small = F.interpolate(ShowR_d_permuted, size=(h//4, w//4), mode='area')  # Bx3xhxw
                bsz = x_small.shape[0]
                xs = x_small.flatten(2)  # Bx3xN
                mu = xs.mean(dim=2, keepdim=True)
                xc = xs - mu
                cov = torch.bmm(xc, xc.transpose(1,2)) / (xc.shape[2] + 1e-6)  # Bx3x3
                eigvals = torch.linalg.eigvals(cov.to(torch.complex64)).real.clamp_min(0)
                s = eigvals.sort(dim=1, descending=True).values
                r = (s[:,0] / (s.sum(dim=1)+1e-6)).unsqueeze(1).unsqueeze(2).unsqueeze(3)  # Bx1x1x1
                # ν proxy: local variance of luminance
                lum = (0.299*x_small[:,0:1]+0.587*x_small[:,1:2]+0.114*x_small[:,2:3])
                k = torch.tensor([[1,-2,1],[ -2,4,-2],[1,-2,1]], dtype=lum.dtype, device=lum.device).view(1,1,3,3)
                nv = F.conv2d(lum, k, padding=1).abs().mean(dim=(2,3), keepdim=True)  # Bx1x1x1
                # simple affine proxy for alpha; clamp to [0,1]
                alpha = ( (r - 0.9) * 5.0 - (nv - 0.02) * 10.0 + 1.0 ).clamp(0.0,1.0)

        dec3 = self.upconv3(bottleneck_restored); dec3 = torch.cat((F.interpolate(dec3, size=enc3.shape[2:], mode='bilinear', align_corners=False), enc3), dim=1)
        dec3 = self.decoder3(dec3, decoder_features, ShowR_d=ShowR_d_permuted, alpha=alpha) if self.use_hyper_module else self.decoder3(dec3)
        dec2 = self.upconv2(dec3); dec2 = torch.cat((F.interpolate(dec2, size=enc2.shape[2:], mode='bilinear', align_corners=False), enc2), dim=1)
        dec2 = self.decoder2(dec2, decoder_features, ShowR_d=ShowR_d_permuted, alpha=alpha) if self.use_hyper_module else self.decoder2(dec2)
        dec1 = self.upconv1(dec2); dec1 = torch.cat((F.interpolate(dec1, size=enc1.shape[2:], mode='bilinear', align_corners=False), enc1), dim=1)
        dec1 = self.decoder1(dec1, decoder_features, ShowR_d=ShowR_d_permuted, alpha=alpha) if self.use_hyper_module else self.decoder1(dec1)
        
        output = torch.clamp(self.out_conv(dec1), 0, 1)
        
        if ShowR_d_permuted is None:
            ShowR_d = output.detach()
        else:
            ShowR_d = torch.clamp(ShowR_d_permuted, 0, 1)
        
        return output, ShowR_d