import numpy as np
import torch
from torch import nn

def dc_decomp(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Return (Wt_pos, Wt_neg) where both have nonnegative entries and W_tens = Wt_pos - Wt_neg"""
  weights_pos = torch.clamp(weights_tens, min=0) # elementwise operation: max(x,0)
  weights_neg = -torch.clamp(weights_tens, max=0) # elementwise operation: -min(x,0)

  return (weights_pos, weights_neg)

