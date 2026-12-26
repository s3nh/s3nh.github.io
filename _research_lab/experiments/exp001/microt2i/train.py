"""Training entry point. A small smoke run is not a research result."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from spec import WIDTHS, parameter_breakdown
from model import MicroUNet
from diffusion import Diffusion
from data import MicroShapes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--variant",choices=WIDTHS,default="narrow")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--device",default="auto")
    p.add_argument("--timesteps",type=int,default=1000)
    args=p.parse_args()
    if args.steps<1 or args.batch_size<1:
        p.error("steps and batch size must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("output directory must be empty")
    args.out.mkdir(parents=True,exist_ok=True)
    device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    dataset=MicroShapes(args.data,"train")
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(args.seed))
    model=MicroUNet(WIDTHS[args.variant]).to(device)
    diffusion=Diffusion(args.timesteps).to(device)
    actual=sum(p.numel() for p in model.parameters() if p.requires_grad)
    expected=sum(parameter_breakdown(model.widths).values())
    if actual!=expected:
        raise RuntimeError(f"Parameter count mismatch: {actual} vs {expected}")
    config={"variant":args.variant,"seed":args.seed,"steps":args.steps,"batch_size":args.batch_size,
            "timesteps":args.timesteps,"learning_rate":2e-4,"weight_decay":0.01,
            "condition_dropout":0.1,"parameters":actual,"device":str(device),
            "torch":str(torch.__version__),"manifest_sha256":hashlib.sha256((args.data/"manifest.jsonl").read_bytes()).hexdigest()}
    (args.out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=0.01)
    step=0
    checkpoints={max(1,round(args.steps*f)) for f in (0.05,0.10,0.25,0.50,1)}
    model.train()
    with (args.out/"loss.jsonl").open("w") as log:
        while step<args.steps:
            for x,tokens in loader:
                x,tokens=x.to(device),tokens.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss=diffusion.loss(model,x,tokens)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                optimizer.step()
                step+=1
                row={"step":step,"loss":float(loss.detach())}
                print(json.dumps(row),flush=True);log.write(json.dumps(row)+"\n");log.flush()
                if step in checkpoints:
                    torch.save({"config":config,"step":step,"model":model.state_dict()},args.out/f"step-{step}.pt")
                if step>=args.steps:
                    break
if __name__=="__main__":
    main()
