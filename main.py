import numpy as np
from torch import nn



def dc_decomp(Wt, dtype=torch.tensor):
  orig_shape = Wt.shape # save the original shape
  Wt = Wt.reshape(-1) # vectorise the tensor 
  Wt_pos = torch.zeros(len(Wt)) 
  Wt_neg = torch.zeros(len(Wt)) # make zero vectors the size of the new vector 
  for i in range(len(Wt)):
    Wt_pos[i] += max(Wt[i],0)
    Wt_neg[i] += max(-Wt[i],0) # adding the positive and negative convex function tensor. Note max(x,0)-max(-x,0)=x.

  Wt_pos = Wt_pos.reshape(orig_shape) # restoring original shape
  Wt_neg = Wt_neg.reshape(orig_shape)

  return Wt_pos, Wt_neg
