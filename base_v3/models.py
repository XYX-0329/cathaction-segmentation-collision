"""Transfer pretrained features with a binary head and a high-resolution local skip."""
import torch
from torch import nn
from torch.nn import functional as F
from segformer.network import SegFormerB0
from v2.hybrid import features, trunk

def load_mit(path):
    src = torch.load(path, weights_only=True, map_location='cpu')
    model = SegFormerB0()
    state = {}
    def fetch(name):
        return src.pop('segformer.encoder.' + name)
    for i in range(4):
        for suffix in ('.weight', '.bias'):
            for dst, orig in [('embed',f'patch_embeddings.{i}.proj'),
                              ('input_norm',f'patch_embeddings.{i}.layer_norm'),
                              ('out_norm',f'layer_norm.{i}')]:
                state[f'{i}.'+dst+suffix] = fetch(orig+suffix)
            for j in range(2):
                dst, orig = f'{i}.blocks.{j}.', f'block.{i}.{j}.'
                mapping = dict(pre='layer_norm_1', q='attention.self.query',
                               proj='attention.output.dense', norm='layer_norm_2',
                               mlp_in='mlp.dense1', mix='mlp.dwconv.dwconv', mlp_out='mlp.dense2')
                if i < 3:
                    mapping.update(reduce='attention.self.sr', srnorm='attention.self.layer_norm')
                for k,v in mapping.items():
                    state[dst+k+suffix] = fetch(orig+v+suffix)
                state[dst+'kv'+suffix] = torch.cat([fetch(orig+'attention.self.'+a+suffix)
                                                    for a in ('key','value')], dim=0)
    if any(k.startswith('segformer.encoder.') for k in src):
        raise ValueError(list(src))
    model.stages.load_state_dict(state, strict=True)
    return model

class Binary(nn.Module):
    def __init__(self, name, path):
        super().__init__()
        self.name = name
        if name == 'unet':
            self.core = trunk(3,16,1)
            return
        if name == 'segformer':
            self.core = load_mit(path)
        elif name == 'segvit':
            from segvit import SegViT
            self.core = SegViT(path)
        else:
            raise ValueError(name)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        # Reintroduce local contrast at native pixel spacing for fine instruments.
        self.detail = nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self, x):
        local = features(x)
        if self.name=='unet':
            return self.core(local)
        z = self.core((x-self.mean)/self.std)
        return z+self.detail(torch.cat([local,z],1))

def groups(net, variant):
    slow,fast=[],[]
    for name,p in net.named_parameters():
        if not p.requires_grad:
            continue
        pretrained = name.startswith('core.stages.') or (
            net.name=='segvit' and name.startswith('core.') and not name.startswith('core.binary_'))
        (slow if pretrained else fast).append(p)
    scale=1.0 if variant=='base' else .65
    enc_lr = 2e-5 if net.name=='segvit' else 6e-5
    return [dict(params=ps, lr=lr*scale, start_lr=lr*scale) for ps,lr in
            [(slow,enc_lr),(fast,.001)] if ps]

def criterion(z, y, variant):
    p=z.sigmoid()
    ce=F.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor([3.]))
    tp=(p*y).sum()
    if variant=='base':
        return .5*(ce + 1-(2*tp+1)/(p.sum()+y.sum()+1))
    # Slightly higher penalty for false positives in the second arm.
    return .4*ce+.6*(1-(tp+1)/(.55*p.sum()+.45*y.sum()+1))
