import numpy as np
import torch
from torch import nn

def dc_decomp(Wt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  Wt_pos = torch.clamp(Wt, min=0) # elementwise operation: max(x,0)+min(x,0)=x
  Wt_neg = -torch.clamp(Wt, max=0) # min function is used to avoid temporary -Wt object

  return (Wt_pos, Wt_neg)

