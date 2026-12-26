"""MicroT2I-64: small pixel-space epsilon-predicting U-Net."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from spec import WIDTHS, LENGTH, VOCAB_SIZE, PAD

def time_features(t):
    freqs=torch.exp(-math.log(10000)*torch.arange(32,device=t.device,dtype=torch.float32)/32)
    phases=t.float()[:,None]*freqs[None,:]
    return torch.cat((phases.cos(),phases.sin()),dim=-1)

class ResBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.norm1=nn.GroupNorm(4,c)
        self.conv1=nn.Conv2d(c,c,3,padding=1)
        self.norm2=nn.GroupNorm(4,c)
        self.modulation=nn.Linear(128,2*c)
        self.conv2=nn.Conv2d(c,c,3,padding=1)

    def forward(self,x,t):
        h=self.conv1(F.silu(self.norm1(x)))
        scale,shift=self.modulation(t).chunk(2,dim=-1)
        h=self.norm2(h)*(1+scale[:,:,None,None])+shift[:,:,None,None]
        return x+self.conv2(F.silu(h))

class Attention(nn.Module):
    def __init__(self,c,context_width,heads=4):
        super().__init__()
        self.heads=heads
        self.norm=nn.LayerNorm(c)
        self.q=nn.Linear(c,c)
        self.k=nn.Linear(context_width,c)
        self.v=nn.Linear(context_width,c)
        self.out=nn.Linear(c,c)

    def forward(self,x,context=None,mask=None):
        b,c,h,w=x.shape
        seq=self.norm(x.flatten(2).transpose(1,2))
        source=seq if context is None else context
        def heads(v):
            return v.reshape(b,v.shape[1],self.heads,c//self.heads).transpose(1,2)
        q,k,v=heads(self.q(seq)),heads(self.k(source)),heads(self.v(source))
        logits=q@k.transpose(-1,-2)/math.sqrt(c//self.heads)
        if mask is not None:
            logits=logits.masked_fill(~mask[:,None,None,:],float("-inf"))
        out=(logits.softmax(dim=-1)@v).transpose(1,2).reshape(b,h*w,c)
        return x+self.out(out).transpose(1,2).reshape(b,c,h,w)

class MicroUNet(nn.Module):
    def __init__(self,widths=WIDTHS["narrow"]):
        super().__init__()
        self.widths=tuple(widths)
        a,b,c,d=self.widths
        self.stem=nn.Conv2d(3,a,3,padding=1)
        self.time_mlp=nn.Sequential(nn.Linear(64,128),nn.SiLU(),nn.Linear(128,128))
        self.token_embedding=nn.Embedding(VOCAB_SIZE,64,padding_idx=PAD)
        self.position_embedding=nn.Parameter(torch.zeros(LENGTH,64))
        self.encoder=nn.ModuleList(nn.ModuleList([ResBlock(w),ResBlock(w)]) for w in self.widths)
        self.down=nn.ModuleList(nn.Conv2d(i,o,3,stride=2,padding=1) for i,o in zip(self.widths,self.widths[1:]))
        self.self_attention=Attention(d,d)
        self.cross_attention=Attention(d,64)
        self.up=nn.ModuleList(nn.Conv2d(i,o,3,padding=1) for i,o in zip((d,c,b),(c,b,a)))
        self.skip_projection=nn.ModuleList(nn.Conv2d(2*w,w,1) for w in (c,b,a))
        self.decoder=nn.ModuleList(nn.ModuleList([ResBlock(w),ResBlock(w)]) for w in (c,b,a))
        self.out_norm=nn.GroupNorm(4,a)
        self.out=nn.Conv2d(a,3,3,padding=1)

    def forward(self,x,t,tokens):
        if x.ndim!=4 or x.shape[1:]!=(3,64,64):
            raise ValueError("Expected (B,3,64,64)")
        if tokens.shape!=(x.shape[0],LENGTH) or t.shape!=(x.shape[0],):
            raise ValueError("Invalid token or timestep batch shape")
        mask=tokens!=PAD
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Empty condition must use the null token, not all padding")
        context=self.token_embedding(tokens)+self.position_embedding[None,:,:]
        emb=self.time_mlp(time_features(t))
        h=self.stem(x)
        skips=[]
        for i,stage in enumerate(self.encoder):
            for block in stage:
                h=block(h,emb)
            if i<len(self.down):
                skips.append(h)
                h=self.down[i](h)
        h=self.self_attention(h)
        h=self.cross_attention(h,context,mask)
        for up,proj,stage,skip in zip(self.up,self.skip_projection,self.decoder,reversed(skips)):
            h=up(F.interpolate(h,scale_factor=2,mode="nearest"))
            h=proj(torch.cat((h,skip),dim=1))
            for block in stage:
                h=block(h,emb)
        return self.out(F.silu(self.out_norm(h)))
