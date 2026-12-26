"""Read only the requested manifest split; normalize RGB to [-1,1]."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from spec import encode

class MicroShapes(Dataset):
    def __init__(self,root,split="train"):
        self.root=Path(root)
        self.entries=[r for line in (self.root/"manifest.jsonl").read_text().splitlines()
                      if (r:=json.loads(line))["split"]==split]
        if not self.entries:
            raise ValueError(f"No {split} examples")
    def __len__(self):
        return len(self.entries)
    def __getitem__(self,i):
        r=self.entries[i]
        with Image.open(self.root/r["image"]) as im:
            if im.mode!="RGB" or im.size!=(64,64):
                raise ValueError(f"Invalid image: {r['image']}")
            x=torch.from_numpy(np.array(im,dtype=np.float32)).permute(2,0,1)/127.5-1
        return x,torch.tensor(encode(r["caption"]),dtype=torch.long)
