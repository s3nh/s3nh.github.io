import math
import unittest
from spec import WIDTHS, cosine_schedule, ddim_grid, encode, parameter_breakdown, LENGTH

class ReferenceMath(unittest.TestCase):
    def test_schedule(self):
        beta,abar=cosine_schedule()
        self.assertEqual(len(beta),1001)
        self.assertEqual(abar[0],1)
        self.assertTrue(all(0<b<=0.999 for b in beta[1:]))
        self.assertTrue(all(a>b>0 for a,b in zip(abar,abar[1:])))
        self.assertLess(abar[-1],1e-7)
        for i in (1,100,500,999,1000):
            self.assertAlmostEqual(abar[i],abar[i-1]*(1-beta[i]))
    def test_roundtrip(self):
        _,abar=cosine_schedule()
        for t in (0,1,100,500,1000):
            a,s=math.sqrt(abar[t]),math.sqrt(1-abar[t])
            x,eps=0.7,-0.23
            xt=a*x+s*eps
            self.assertAlmostEqual((xt-s*eps)/a,x,places=9)
    def test_grid(self):
        for steps in (1,7,50,1000):
            g=ddim_grid(1000,steps)
            self.assertEqual((len(g),g[0],g[-1]),(steps+1,1000,0))
            self.assertTrue(all(a>b for a,b in zip(g,g[1:])))
    def test_vocabulary(self):
        self.assertEqual(len(encode("a large blue triangle on the left")),LENGTH)
        self.assertEqual(encode(None)[0],1)
        self.assertEqual(sum(x!=0 for x in encode(None)),1)
        with self.assertRaises(ValueError):encode("a dog")
    def test_parameter_budget(self):
        self.assertEqual([sum(parameter_breakdown(w).values()) for w in WIDTHS.values()],
                         [704483,1038619,1438931])
if __name__=="__main__":
    unittest.main()
