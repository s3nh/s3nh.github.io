"""Cosine schedule, epsilon training, ancestral DDPM and deterministic DDIM."""
import torch
from torch import nn
from spec import cosine_schedule, ddim_grid, encode

class Diffusion(nn.Module):
    def __init__(self,timesteps=1000):
        super().__init__()
        self.timesteps=timesteps
        beta,abar=cosine_schedule(timesteps)
        posterior=[0.0]+[beta[i]*(1-abar[i-1])/(1-abar[i]) for i in range(1,timesteps+1)]
        for name,values in (("beta",beta),("abar",abar),("posterior",posterior)):
            self.register_buffer(name,torch.tensor(values,dtype=torch.float32))

    @staticmethod
    def extract(v,t,x):
        return v[t].reshape(-1,*([1]*(x.ndim-1)))

    def q_sample(self,x,t,eps):
        a=self.extract(self.abar,t,x)
        return a.sqrt()*x+(1-a).sqrt()*eps

    def predict_x0(self,x,t,eps):
        a=self.extract(self.abar,t,x)
        return (x-(1-a).sqrt()*eps)/a.sqrt()

    def loss(self,model,x,tokens,dropout=0.1,generator=None):
        t=torch.randint(1,self.timesteps+1,(x.shape[0],),device=x.device,generator=generator)
        eps=torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=generator)
        drop=torch.rand((len(x),),device=x.device,generator=generator)<dropout
        null=torch.tensor(encode(None),device=x.device,dtype=tokens.dtype)
        cond=torch.where(drop[:,None],null[None,:],tokens)
        pred=model(self.q_sample(x,t,eps),t,cond)
        return (pred-eps).square().mean()

    @staticmethod
    def guided(model,x,t,tokens,w):
        if w==1:
            return model(x,t,tokens)
        null=torch.tensor(encode(None),device=x.device,dtype=tokens.dtype).expand_as(tokens)
        uncond=model(x,t,null)
        if w==0:
            return uncond
        cond=model(x,t,tokens)
        return uncond+w*(cond-uncond)

    @torch.no_grad()
    def sample(self,model,tokens,steps=50,guidance=1.0,method="ddim",seed=42):
        device=tokens.device
        rng=torch.Generator(device=device).manual_seed(seed)
        x=torch.randn((len(tokens),3,64,64),device=device,generator=rng)
        if method=="ddim":
            grid=ddim_grid(self.timesteps,steps)
        elif method=="ddpm" and steps==self.timesteps:
            grid=list(range(self.timesteps,-1,-1))
        else:
            raise ValueError("DDPM requires T steps; DDIM accepts 1..T steps")
        for i,j in zip(grid,grid[1:]):
            t=torch.full((len(x),),i,device=device,dtype=torch.long)
            eps=self.guided(model,x,t,tokens,guidance)
            if method=="ddim":
                clean=self.predict_x0(x,t,eps)
                # Deterministic DDIM, eta=0; no intermediate clipping.
                x=self.abar[j].sqrt()*clean+(1-self.abar[j]).sqrt()*eps
            else:
                mean=(x-self.beta[i]/(1-self.abar[i]).sqrt()*eps)/(1-self.beta[i]).sqrt()
                if j:
                    z=torch.randn(x.shape,device=device,generator=rng)
                    x=mean+self.posterior[i].sqrt()*z
                else:
                    x=mean
        return x
