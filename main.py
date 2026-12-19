import numpy as np
import torch
from torch import nn
from collections.abc import Callable
import cvxpy as cp

def dc_decomp(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Return (Wt_pos, Wt_neg) where both have nonnegative entries and W_tens = Wt_pos - Wt_neg"""
  
  weights_pos = torch.clamp(weights, min=0) # elementwise operation: max(x,0)
  weights_neg = -torch.clamp(weights, max=0) # elementwise operation: -min(x,0)

  return (weights_pos, weights_neg)

def dca_algo(f_n: Callable[[torch.Tensor], torch.Tensor],
        g_n: Callable[[torch.Tensor], torch.Tensor],
        num_iter: int,
        centre: torch.Tensor,
        epsilon1: float,
        epsilon2: float,
        ord: float = float("inf")) -> torch.Tensor:
    """"""
    perturbation = torch.rand(len(centre))
    perturbation = perturbation / torch.linalg.norm(perturbation, ord=2)
    x_t = torch.tensor(centre+perturbation*(epsilon1/2), requires_grad = True)
    for i in range (num_iter):

      subgradient = 1
      #x_t = cp.Problem(cp.Maximize((f(centre)-g(x_t)-subgradient*g(x_t)*(centre-x_t)).float())).solve()
      obj_func_tens = f(centre)-g(x_t)-subgradient*g(x_t)*(centre-x_t)
      obj_func = obj_func_tens.item()
      obj_prob = cp.Problem(cp.Minimize((obj_func)))
      x_t = torch.tensor(obj_prob.value, requires_grad = True)

      output_conv = bool(torch.linalg.vector_norm(f_n(x_t) - g_n(x_t), ord=ord) <= epsilon1)
      input_conv = bool(torch.linalg.norm(x_t - centre, ord=ord) <= epsilon2)
      if output_conv or input_conv:
        break
    return x_t

