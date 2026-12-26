"""Runtime tests to execute in a PyTorch environment."""
import unittest
import torch
from model import MicroUNet
from diffusion import Diffusion
from spec import WIDTHS, parameter_breakdown, encode

class TorchRuntime(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
    def test_actual_parameter_counts(self):
        for widths in WIDTHS.values():
            model=MicroUNet(widths)
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),
                             sum(parameter_breakdown(widths).values()))
    def test_forward_backward(self):
        model=MicroUNet()
        x=torch.randn(1,3,64,64)
        t=torch.tensor([500])
        tokens=torch.tensor([encode("a small red square on the left")])
        out=model(x,t,tokens)
        self.assertEqual(out.shape,x.shape)
        self.assertTrue(torch.isfinite(out).all())
        loss=out.square().mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        before=model.stem.weight.detach().clone()
        torch.optim.AdamW(model.parameters(),lr=2e-4).step()
        self.assertFalse(torch.equal(before,model.stem.weight))
    def test_schedule_roundtrip(self):
        d=Diffusion()
        x=torch.randn(3,3,8,8)
        eps=torch.randn_like(x)
        t=torch.tensor([1,500,999])
        recovered=d.predict_x0(d.q_sample(x,t,eps),t,eps)
        self.assertTrue(torch.allclose(recovered,x,atol=2e-4,rtol=2e-4))
        self.assertTrue(torch.equal(d.q_sample(x,torch.zeros(3,dtype=torch.long),eps),x))
    def test_null_and_sampler(self):
        model=MicroUNet().eval()
        d=Diffusion(10)
        tokens=torch.tensor([encode(None)])
        one=d.sample(model,tokens,steps=2,seed=5)
        two=d.sample(model,tokens,steps=2,seed=5)
        self.assertEqual(one.shape,(1,3,64,64))
        self.assertTrue(torch.isfinite(one).all())
        self.assertTrue(torch.equal(one,two))
if __name__=="__main__":
    unittest.main()
