"""Render a caption from a locally trained checkpoint."""
import argparse
from pathlib import Path
import torch
from PIL import Image
from spec import WIDTHS,encode
from model import MicroUNet
from diffusion import Diffusion

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--caption",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=50)
    p.add_argument("--guidance",type=float,default=1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--method",choices=("ddim","ddpm"),default="ddim")
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    device=torch.device(args.device)
    checkpoint=torch.load(args.checkpoint,map_location=device,weights_only=True)
    cfg=checkpoint["config"]
    model=MicroUNet(WIDTHS[cfg["variant"]]).to(device)
    model.load_state_dict(checkpoint["model"]);model.eval()
    diffusion=Diffusion(cfg["timesteps"]).to(device)
    tokens=torch.tensor([encode(args.caption)],device=device,dtype=torch.long)
    result=diffusion.sample(model,tokens,args.steps,args.guidance,args.method,args.seed)
    pixel=((result[0].clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).cpu().numpy()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(pixel).save(args.out)
if __name__=="__main__":
    main()
