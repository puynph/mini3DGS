import torch 

# def alpha_composit(alpha, colors, bg): 
#     N, P = alpha.shape    # N: number of Gaussians, P: number of pixels HXW
#     out = torch.zeros(P, 3, dtype=alpha.dtype)
#     for p in range(P): 
#         T = 1.0
#         C = torch.zeros(3, dtype=alpha.dtype)
#         for n in range(N):
#             # Compute the contribution of the n-th Gaussian to the pixel p
#             a = alpha[n, p]
#             C = C  + T * a * colors[n]
#             T = T * (1.0 - a)
#         out[p] = C + T * bg
#     return out 

def alpha_composit(alpha, colors, bg):
    N, P = alpha.shape  
    T = torch.ones(P, dtype=alpha.dtype, device=alpha.device)
    C = torch.zeros(P, 3, dtype=alpha.dtype, device=alpha.device)
    for n in range(N):
        a = alpha[n]  
        C += T * a.unsqueeze(-1) * colors[n].unsqueeze(0)
        T *= (1.0 - a)
    out = C + T.unsqueeze(-1) * bg.unsqueeze(0)
    return out
