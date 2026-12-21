import torch 
# [N, H*W] = [N, P]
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
    alpha = alpha.clamp(max = 0.999)
    N, P = alpha.shape  
    T = torch.ones(P, dtype=alpha.dtype, device=alpha.device)
    C = torch.zeros(P, 3, dtype=alpha.dtype, device=alpha.device)
    weights = []
    for n in range(N):
        a = alpha[n]  
        w = T * a
        weights.append(w)
        C = C + w.unsqueeze(-1) * colors[n].unsqueeze(0)
        T = T * (1.0 - a)
    weights = torch.stack(weights, dim=0)
    T_final = T
    rgb = C + T_final.unsqueeze(-1) * bg.unsqueeze(0)
    return rgb, weights, T_final
