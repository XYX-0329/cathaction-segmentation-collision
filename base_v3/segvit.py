"""Binary adaptation of Zhang et al., NeurIPS 2022, SegViT (ViT-B/16 + ATM).
Checkpoint layout and attention semantics from https://github.com/zbwxp/SegVit .
No mmcv, custom CUDA kernels or external Python code needed at runtime.
"""
import torch
from torch import nn
from torch.nn import functional as F

def split_heads(x):
    return x.reshape(x.size(0),x.size(1),12,-1).transpose(1,2)

class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1=nn.LayerNorm(768,eps=1e-6)
        self.attn=nn.Module()
        self.attn.attn=nn.MultiheadAttention(768,12,batch_first=True)
        self.ln2=nn.LayerNorm(768,eps=1e-6)
        self.ffn=nn.Module()
        self.ffn.layers=nn.Sequential(nn.Sequential(nn.Linear(768,3072),nn.GELU()),
                                      nn.Linear(3072,768))
    def forward(self,x):
        att=self.attn.attn
        q,k,v=map(split_heads,F.linear(self.ln1(x),att.in_proj_weight,att.in_proj_bias).chunk(3,-1))
        z=F.scaled_dot_product_attention(q.contiguous(),k.contiguous(),v.contiguous())
        x=x+att.out_proj(z.transpose(1,2).reshape_as(x))
        return x+self.ffn.layers(self.ln2(x))

class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed=nn.Module()
        self.patch_embed.projection=nn.Conv2d(3,768,16,16)
        self.cls_token=nn.Parameter(torch.zeros(1,1,768))
        self.pos_embed=nn.Parameter(torch.zeros(1,1025,768))
        self.layers=nn.ModuleList(EncoderLayer() for _ in range(12))
    def forward(self,x):
        tokens=self.patch_embed.projection(x)
        b,c,h,w=tokens.shape
        pos=self.pos_embed[:,1:].transpose(1,2).reshape(1,c,32,32)
        if (h,w)!=(32,32):
            pos=F.interpolate(pos,size=(h,w),mode='bicubic',align_corners=False)
        z=(tokens+pos).flatten(2).transpose(1,2).contiguous()
        outputs=[]
        for i,layer in enumerate(self.layers):
            z=layer(z)
            if i in (5,7,11):
                outputs.append(z)
        return outputs,h,w

class AttentionMask(nn.Module):
    def __init__(self):
        super().__init__()
        for k in ('q','k','v','proj'):
            setattr(self,k,nn.Linear(384,384))
    def forward(self,t,m):
        q=split_heads(self.q(t))
        k,v=split_heads(self.k(m)),split_heads(self.v(m))
        logits=(q@k.transpose(-2,-1))*(32**-.5)
        values=(logits.softmax(-1)@v).transpose(1,2).reshape_as(t)
        return self.proj(values),logits.mean(1)

class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn=nn.MultiheadAttention(384,12,batch_first=True)
        self.multihead_attn=AttentionMask()
        self.linear1=nn.Linear(384,1536)
        self.linear2=nn.Linear(1536,384)
        for i in range(1,4):
            setattr(self,f'norm{i}',nn.LayerNorm(384))
    def forward(self,t,m):
        a=self.self_attn
        q,k,v=map(split_heads,F.linear(t,a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
        z=((q@k.transpose(-2,-1))*(32**-.5)).softmax(-1)@v
        t=self.norm1(t+a.out_proj(z.transpose(1,2).reshape_as(t)))
        value,mask=self.multihead_attn(t,m)
        t=self.norm2(t+value)
        t=self.norm3(t+self.linear2(F.relu(self.linear1(t))))
        return t,mask

class ATM(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Embedding(150,384)
        for i in range(1,4):
            setattr(self,f'input_proj_{i}',nn.Linear(768,384))
            setattr(self,f'proj_norm_{i}',nn.LayerNorm(384))
            decoder=nn.Module()
            decoder.layers=nn.ModuleList(DecoderLayer() for _ in range(3))
            setattr(self,f'decoder_{i}',decoder)
    def forward(self,outputs,h,w):
        query=self.q.weight.unsqueeze(0).expand(outputs[0].shape[0],-1,-1).contiguous()
        masks=[]
        for i,x in enumerate(reversed(outputs),1):
            m=getattr(self,f'proj_norm_{i}')(getattr(self,f'input_proj_{i}')(x))
            for layer in getattr(self,f'decoder_{i}').layers:
                query,mask=layer(query,m)
            masks.append(mask)
        return sum(masks).reshape(query.size(0),150,h,w)

class SegViT(nn.Module):
    def __init__(self,path):
        super().__init__()
        self.backbone=ViT()
        self.decode_head=ATM()
        pack=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        state=pack['state_dict']
        skip=('decode_head.loss_decode.','decode_head.class_embed.','decode_head.mask_embed.')
        self.load_state_dict({k:v for k,v in state.items() if not k.startswith(skip)},strict=True)
        self.backbone.requires_grad_(False)
        for layer in self.backbone.layers[-2:]:
            layer.requires_grad_(True)
        # The final layer's value branch never contributes to the output mask.
        last=self.decode_head.decoder_3.layers[-1]
        for part in (last.linear1,last.linear2,last.norm2,last.norm3,
                     last.multihead_attn.v,last.multihead_attn.proj):
            part.requires_grad_(False)
        self.binary_head=nn.Conv2d(150,1,1)
        nn.init.normal_(self.binary_head.weight,std=.005)
        nn.init.constant_(self.binary_head.bias,-2.)
    def forward(self,x):
        z=self.decode_head(*self.backbone(x))
        return F.interpolate(self.binary_head(z),x.shape[-2:],mode='bilinear',align_corners=False)
