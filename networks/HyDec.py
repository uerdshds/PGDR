import torch
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace as stx
import numbers

from einops import rearrange
from einops.layers.torch import Rearrange
import time


class resblock(nn.Module):
    def __init__(self, dim):

        super(resblock, self).__init__()
        # self.norm = LayerNorm(dim, LayerNorm_type='BiasFree')

        self.body = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PReLU(),
                                  nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False))

    def forward(self, x):
        res = self.body((x))
        res += x
        return res
    
    
class HyFF(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__() 

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = HyConv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = HyConv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = HyConv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x, ws):
        x = self.project_in(x,ws[0])
        x1, x2 = self.dwconv(x,ws[1]).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x,ws[2])
        return x


class HyConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 padding_mode='zeros', bias=None):
        super().__init__()
        if in_channels % groups != 0:
            raise ValueError('in_channels must be divisible by groups')
        if out_channels % groups != 0:
            raise ValueError('out_channels must be divisible by groups')
        valid_padding_modes = {'zeros', 'reflect', 'replicate', 'circular'}
        if padding_mode not in valid_padding_modes:
            raise ValueError(
                f"padding_mode must be one of {valid_padding_modes}, but got padding_mode='{padding_mode}'")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x, w):
        assert x.shape[0] == w.shape[0]
        batch_size = x.shape[0]
        x = x.view(1, -1, *x.shape[2:])
        w = w.reshape(w.shape[0] * self.out_channels, self.in_channels // self.groups, self.kernel_size,self.kernel_size)
 
        x = F.conv2d(x, w, bias=None, stride=self.stride, dilation=self.dilation, padding=self.padding,
                     groups=batch_size * self.groups)
        x = x.view(batch_size, -1, *x.shape[2:])

        return x


class Hyattn(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = HyConv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = HyConv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = HyConv2d(dim, dim, kernel_size=1, bias=bias)
        


    def forward(self, x, ws):
        b,c,h,w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x,ws[0]),ws[1])
        q,k,v = qkv.chunk(3, dim=1)   
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out,ws[2])
        return out
    
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)


class Hytrans(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Hyattn(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = HyFF(dim, ffn_expansion_factor, bias)

    def forward(self, x,wei_attn,wei_ffn):
        x = x + self.attn(self.norm1(x),wei_attn)
        x = x + self.ffn(self.norm2(x),wei_ffn)

        return x

class FullyCon(nn.Module):
    def __init__(self,depth,num_box,ch_fea, use_temperature: bool=False, temperature: float=1.0, use_prior_bias: bool=False):
        super().__init__()
        
        ch=ch_fea
        self.net=nn.Sequential()
        for i in range(depth):
            self.net.append(nn.Linear(ch,ch//2))
            self.net.append(nn.GELU())
            ch=ch//2 
        
        self.net.append(nn.Linear(ch,num_box))
        # Optional Bayesian-style controls (default no-op)
        self.use_temperature = use_temperature
        self.use_prior_bias = use_prior_bias
        self.register_buffer('temperature', torch.tensor(float(temperature)))
        self.register_buffer('log_pi', torch.zeros(1, num_box))
    
    def forward(self,x):
        logits = self.net(x)
        if self.use_prior_bias and self.log_pi is not None:
            logits = logits + self.log_pi
        if self.use_temperature and self.temperature is not None:
            logits = logits / self.temperature.clamp(min=1e-6)
        return F.softmax(logits,dim=-1)

class PhysicalExpert(nn.Module):
    def __init__(self, input_channels=3, num_box=5, total_weights=0, hidden_dim=64):
        super().__init__()

        self.num_box = num_box
        self.total_weights = total_weights
        self.hidden_dim = hidden_dim

        self.modulation_strength = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

        self.physical_encoder = nn.Sequential(
            nn.Conv2d(input_channels, hidden_dim//2, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(hidden_dim//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim//2, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim*2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim*2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        self.low_rank_dim = min(64, num_box)

        self.physical_modulator = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim//2, num_box * self.low_rank_dim),
            nn.Tanh()
        )

        self.weight_projection = nn.Parameter(torch.randn(self.low_rank_dim, total_weights) * 0.01)

        self.physical_gate = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim//4),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim//4, 1),
            nn.Sigmoid()
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, ShowR_d):
        physical_features = self.physical_encoder(ShowR_d)
        low_rank_features = self.physical_modulator(physical_features)
        low_rank_features = low_rank_features.view(-1, self.num_box, self.low_rank_dim)
        physical_modulation = torch.matmul(low_rank_features, self.weight_projection)
        gate_weight = self.physical_gate(physical_features)
        return physical_modulation, gate_weight

class HyLevel(nn.Module):
    def __init__(self, dim, outDim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, num_blocks, num_box, ch_fea, mlp_depth, use_physical_expert=False,
                 gate_use_temperature: bool=False, gate_temperature: float=1.0, gate_use_prior_bias: bool=False):
        super().__init__()
        self.blocks=nn.Sequential(*[Hytrans(dim=dim, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks)])
    
        hidden=int(dim*ffn_expansion_factor)
        self.num_blocks=num_blocks
        self.use_physical_expert = use_physical_expert
        self.extracts=nn.ModuleList([FullyCon(mlp_depth,num_box,ch_fea, use_temperature=gate_use_temperature, temperature=gate_temperature, use_prior_bias=gate_use_prior_bias) for i in range(num_blocks)])
        num_weights=[3*dim*dim*1*1,3*dim*1*3*3,dim*dim*1*1,2*hidden*dim*1*1,2*hidden*1*3*3,hidden*dim*1*1]
        
        total_weights = sum(num_weights)
        self.kernel_box=torch.zeros(num_box, total_weights)
        Sum=[0]
        for i in range(6):
            Sum.append(Sum[i]+num_weights[i])
        self.sum_weights=Sum
        
        for i in range(num_box):
            params=[nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias),
                    nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias),
                    nn.Conv2d(dim, dim, kernel_size=1, bias=bias),
                    nn.Conv2d(dim, hidden*2, kernel_size=1, bias=bias),
                    nn.Conv2d(hidden*2, hidden*2, kernel_size=3, stride=1, padding=1, groups=hidden*2, bias=bias),
                    nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)]
            for j in range(len(params)):
                self.kernel_box[i,Sum[j]:Sum[j+1]]=params[j].weight.reshape(-1)
        
        self.kernel_box=nn.Parameter(self.kernel_box)

        if use_physical_expert:
            self.physical_expert = PhysicalExpert(
                input_channels=3,
                num_box=num_box,
                total_weights=total_weights,
                hidden_dim=64
            )
            print(f"✓ HyLevel (dim={dim}) 启用物理专家模块.")
        else:
            self.physical_expert = None

        self.conv = nn.Conv2d(dim, outDim, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(outDim)
        # cache last gate probabilities for logging/regularization
        self._last_gate_probs = None
        
    def forward(self, x, feature, ShowR_d=None, alpha: torch.Tensor=None):
        Sum = self.sum_weights
        
        if self.use_physical_expert and self.physical_expert is not None and ShowR_d is not None:
            physical_modulation, gate_weight = self.physical_expert(ShowR_d)
            if alpha is not None:
                # evidence-driven shrinkage of physical contribution
                gate_weight = gate_weight * alpha.clamp(0.0, 1.0)
            modulated_kernel_box = self.kernel_box.unsqueeze(0) + gate_weight.unsqueeze(-1) * physical_modulation * self.physical_expert.modulation_strength
        else:
            modulated_kernel_box = self.kernel_box.unsqueeze(0).expand(x.size(0), -1, -1)

        gate_probs = []
        for i in range(self.num_blocks):
            fea_now = self.extracts[i](feature)  # probs over kernel boxes
            gate_probs.append(fea_now)
            weights = torch.bmm(fea_now.unsqueeze(1), modulated_kernel_box).squeeze(1)
            wei_attn = [weights[:,Sum[0]:Sum[1]], weights[:,Sum[1]:Sum[2]], weights[:,Sum[2]:Sum[3]]]
            wei_ffn = [weights[:,Sum[3]:Sum[4]], weights[:,Sum[4]:Sum[5]], weights[:,Sum[5]:]]
            x = self.blocks[i](x, wei_attn, wei_ffn)

        x = F.relu(self.bn(self.conv(x)))
        # cache for external access
        if gate_probs:
            self._last_gate_probs = gate_probs
        return x