import numpy as np
import torch
from torch import nn

def dc_decomp(W_tens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Return (Wt_pos, Wt_neg) where both have nonnegative entries and W_tens = Wt_pos - Wt_neg"""
  Wt_pos = torch.clamp(W_tens, min=0) # elementwise operation: max(x,0)
  Wt_neg = -torch.clamp(W_tens, max=0) # elementwise operation: -min(x,0)

  return (Wt_pos, Wt_neg)

