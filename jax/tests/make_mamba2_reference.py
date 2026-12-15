"""Write tests/data/mamba2_ref.npz, the reference for tests/test_mamba2.py: a small
mamba_ssm Mamba2 layer's parameters, an input, its output and the gradients of
sum(output * w). Needs a CUDA GPU with torch and mamba-ssm (tested with mamba-ssm 2.2.4).

    python tests/make_mamba2_reference.py tests/data/mamba2_ref.npz
"""
import sys

import numpy as np
import torch
from mamba_ssm.modules.mamba2 import Mamba2

torch.manual_seed(0)
m = Mamba2(64, d_state=16, headdim=16, chunk_size=64, layer_idx=0).cuda()   # d_inner 128, 8 heads
x = torch.randn(2, 300, 64, device="cuda", requires_grad=True)   # 300: not a multiple of any chunk size
w = torch.randn(2, 300, 64, device="cuda")
y = m(x)
(y * w).sum().backward()
d = {"x": x, "w": w, "y": y, "gx": x.grad}
for k, p in m.named_parameters():
    d["p." + k] = p
    d["g." + k] = p.grad
np.savez_compressed(sys.argv[1], **{k: v.detach().float().cpu().numpy() for k, v in d.items()})
