"""Pure-Python reference math; independent of PyTorch."""
import math

WIDTHS = {"narrow": (16,32,48,64), "reference": (20,40,60,80), "wide": (24,48,72,96)}
VOCAB = ("<pad>", "<null>", "a", "small", "large", "red", "blue", "green", "yellow",
         "circle", "square", "triangle", "diamond", "on", "the", "left", "right", "in", "center")
PAD, NULL, LENGTH, VOCAB_SIZE = 0, 1, 12, 64

def encode(caption):
    if caption is None:
        return [NULL] + [PAD]*(LENGTH-1)
    words=caption.lower().split()
    if not words or len(words)>LENGTH or any(w not in VOCAB[2:] for w in words):
        raise ValueError(f"Unsupported caption: {caption!r}")
    return [VOCAB.index(w) for w in words] + [PAD]*(LENGTH-len(words))

def cosine_schedule(timesteps=1000, offset=0.008):
    """Returns beta and alpha-bar indexed 0..T; index 0 is the clean state."""
    if timesteps < 1:
        raise ValueError("timesteps must be positive")
    f=lambda t: math.cos((t+offset)/(1+offset)*math.pi/2)**2
    ideal=[f(i/timesteps)/f(0) for i in range(timesteps+1)]
    beta=[0.0]+[min(0.999,1-ideal[i]/ideal[i-1]) for i in range(1,timesteps+1)]
    abar=[1.0]
    for b in beta[1:]:
        abar.append(abar[-1]*(1-b))
    return beta,abar

def ddim_grid(timesteps, steps):
    if not 1<=steps<=timesteps:
        raise ValueError("steps must be in [1, timesteps]")
    return [timesteps-i*timesteps//steps for i in range(steps+1)]

def parameter_breakdown(w):
    conv=lambda i,o,k:k*k*i*o+o
    linear=lambda i,o:i*o+o
    block=lambda c:2*conv(c,c,3)+4*c+linear(128,2*c)
    attention=lambda c,d:2*c+linear(c,c)+2*linear(d,c)+linear(c,c)
    return {
        "stem":conv(3,w[0],3),
        "encoder_blocks":sum(2*block(c) for c in w),
        "downsample":sum(conv(a,b,3) for a,b in zip(w,w[1:])),
        "upsample":sum(conv(b,a,3) for a,b in zip(w,w[1:])),
        "skip_projection":sum(conv(2*c,c,1) for c in w[:-1]),
        "decoder_blocks":sum(2*block(c) for c in w[:-1]),
        "self_attention":attention(w[-1],w[-1]),
        "cross_attention":attention(w[-1],64),
        "time_mlp":linear(64,128)+linear(128,128),
        "text_embedding":VOCAB_SIZE*64+LENGTH*64,
        "output":2*w[0]+conv(w[0],3,3),
    }
