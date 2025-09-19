import torch
from utils.utils import soft_thresh
import time





def admm_2d(Yf, Q, subdictionary_length_f1, subdictionary_length_f2, rho, beta, num_iter, mode):
    """
    ADMM algorithm for solving the 2D sparse recovery problem.

    Parameters:
    - y (torch.Tensor): A tensor of shape 1 by M representing the signal received on the M-element 2D sparse array.
    - Q (torch.Tensor): If mode = 'regular' then Q = R = inv( D.conj().T* D + rho*I) else Q = W where W is the output of dictionary_mapping.
    - subdictionary_length_f1 (int): Length of the sub-dictionary D1 used for estimating the harmonics in the first dimension.
    - subdictionary_length_f2 (int): Length of the sub-dictionary D2 used for estimating the harmonics in the second dimension.
    - beta (float): Regularization hyperparameter for controlling the sparsity level in the recovered spectrum.
    - rho (float): The augmented Lagrangian hyperparameter.
    - num_iter (int): Number of iterations.
    - mode (str): The implementation used for ADMM, either 'regular' which uses regular matrix products, or 'fast' which employs 2D FFTs.
    Returns:
    - C (torch.Tensor): Solution to the 2D sparse recovery problem y_{s}=D_{s} * c + n in matrix form, where C satisfies  c = vec(C).

    """
    L1 = subdictionary_length_f1
    L2 = subdictionary_length_f2

    if mode =='fast':
        Yf = Yf.reshape(L2, L1, Yf.shape[1]).permute(2, 1, 0)

    C = torch.zeros(Yf.shape, dtype=Yf.dtype, device=Yf.device)
    Z = torch.zeros(Yf.shape, dtype=Yf.dtype, device=Yf.device)
    V = torch.zeros(Yf.shape, dtype=Yf.dtype, device=Yf.device)

    if mode == 'fast':
        W = Q
        for _ in range(num_iter):

            C = torch.fft.ifft2(W * torch.fft.fft2(rho*(Z-V) + Yf, dim = (1,2)), dim = (1,2))
            Z = soft_thresh(C + V, beta)
            V = V + C - Z

    elif mode == 'regular':
        R = Q
        for _ in range(num_iter):
        
            C = torch.matmul(R, rho*(Z-V) + Yf) 
            Z = soft_thresh(C + V, beta)
            V = V + C - Z

        C = C.reshape(L2, L1, Yf.shape[1]).permute(2, 1, 0)

    return C






def ista_2d(Yf, Q, subdictionary_length_f1, subdictionary_length_f2, beta=0.1, step_size=1e-3, num_iter=100, mode='regular'):
    """
    ISTA algorithm for solving the 2D sparse recovery problem.

    Parameters:
    - y (torch.Tensor): A tensor of shape 1 by M representing the signal received on the M-element 2D sparse array.
    - subdictionary_length_f1 (int): Length of the subdictionary D1 used for estimating the set of harmonics in the first dimension.
    - subdictionary_length_f2 (int): Length of the subdictionary D2 used for estimating the set of harmonics in the second dimension.
    - beta (float): Regularization hyperparameter for controlling the sparsity level in the recovered spectrum.
    - step_size (float): Step size for the gradient descent update.
    - num_iter (int): Number of iterations.
    - mode (str): The implementation used for ISTA, either 'regular' which uses regular matrix products, or 'fast' which employs 2D FFTs.
    Returns:
    - C (torch.Tensor): Solution to the 2D sparse recovery problem y_{s}=D_{s} * c + n in matrix form, where C satisfies  c = vec(C).
    """

    L1 = subdictionary_length_f1
    L2 = subdictionary_length_f2


    if mode =='fast':
        Yf = Yf.reshape(L2, L1, Yf.shape[1]).permute(2, 1, 0)

    C = torch.zeros(Yf.shape, dtype=Yf.dtype)

    if mode =='fast':
        W = Q
        for _ in range(num_iter):

            C = torch.fft.ifft2(W * torch.fft.fft2(C, dim = (1,2)), dim = (1,2)) + step_size*Yf
            C = soft_thresh(C, beta)

    elif mode == 'regular':
        R = Q
        for _ in range(num_iter):

            C = torch.matmul(R, C) + step_size * Yf
            C = soft_thresh(C, beta)

        C = C.reshape(L2, L1, Yf.shape[1]).permute(2, 1, 0)

    return C




def fista_2d(Yf, Q, subdictionary_length_f1, subdictionary_length_f2, beta=0.1, step_size=1e-3, num_iter=100, mode='regular'):
    """
    FISTA algorithm for solving the 2D sparse recovery problem.

    Parameters:
    - y (torch.Tensor): A tensor of shape 1 by M representing the signal received on the M-element 2D sparse array.
    - subdictionary_length_f1 (int): Length of the subdictionary D1 used for estimating the set of harmonics in the first dimension.
    - subdictionary_length_f2 (int): Length of the subdictionary D2 used for estimating the set of harmonics in the second dimension.
    - beta (float): Regularization hyperparameter for controlling the sparsity level in the recovered spectrum.
    - step_size (float): Step size for the gradient descent update.
    - num_iter (int): Number of iterations.
    - mode (str): The implementation used for FISTA, either 'regular' which uses regular matrix products, or 'fast' which employs 2D FFTs.
    Returns:
    - C (torch.Tensor): Solution to the 2D sparse recovery problem y_{s}=D_{s} * c + n in matrix form, where C satisfies  c = vec(C).
    """

    L1 = subdictionary_length_f1
    L2 = subdictionary_length_f2

    if mode =='fast':
        Yf = Yf.reshape(L2, L1, Yf.shape[1]).permute(2, 1, 0)

    C = torch.zeros(Yf.shape, dtype=Yf.dtype, device=Yf.device)
    Z = C.clone()

    t = torch.tensor([1.0], dtype=Yf.dtype, device=Yf.device)

    
    if mode =='fast':
        W = Q     
        for _ in range(num_iter):

            C_new = torch.fft.ifft2(W*torch.fft.fft2(Z, dim = (1,2)), dim = (1,2)) + step_size*Yf
            C_new = soft_thresh(C_new, beta)

            t = (1 + torch.sqrt(1 + 4 * t ** 2)) / 2

            Z = C_new + ((t - 1) / t) * (C_new - C)
            C = C_new

    elif mode == 'regular':
        R = Q
        for _ in range(num_iter):

            C_new = torch.matmul(R, Z) + step_size * Yf
            C_new = soft_thresh(C_new, beta)

            t = (1 + torch.sqrt(1 + 4 * t ** 2)) / 2

            Z = C_new + ((t - 1) / t) * (C_new - C)
            C = C_new

        C = C.reshape(L2, L1, Yf.shape[1]).permute(2, 1, 0)

    return C






def iterative(method, mode, y, D, Q, dictionary_length_f1, dictionary_length_f2, num_iter):

    """
    Wrapper function to call the appropriate iterative algorithm (ISTA, FISTA, or ADMM)
    for solving the 2D sparse recovery problem.
    Parameters:
    - method (str): The iterative method to use, either 'ISTA', 'FISTA', or 'ADMM'.
    - mode (str): The implementation used for the chosen method, either 'regular' which uses regular matrix products, or 'fast' which employs 2D FFTs.
    - y (torch.Tensor): A tensor of shape 1 by M representing the signal received on the M-element 2D sparse array.
    - D (torch.Tensor): The dictionary of shape M by (L1*L2), where L1 and L2 are the lengths of the sub-dictionaries D1 and D2 used for estimating the harmonics in the first and second dimensions, respectively.
    - Q (torch.Tensor): If mode = 'regular' then Q = R = inv( D.conj().T* D + rho*I) else Q = W where W is the output of dictionary_mapping.
    - dictionary_length_f1 (int): Length of the subdictionary D1 used for estimating the set of harmonics in the first dimension.
    - dictionary_length_f2 (int): Length of the subdictionary D2 used for estimating the set of harmonics in the second dimension.
    - num_iter (int): Number of iterations.
    Returns:
    - C (torch.Tensor): Solution to the 2D sparse recovery problem y_{s}=D_{s} * c + n in matrix form, where C satisfies  c = vec(C).
    - time_elapsed (float): Time taken to run the chosen iterative method in milliseconds.
    """

    Yf = D.conj().T @ y.T
    beta = 1e-3
    
    start = time.perf_counter()
    if method =='FISTA':
            mu = Q['metadata']['mu']
            C = ista_2d(Yf, Q['matrix'][mode], dictionary_length_f1, dictionary_length_f2, beta, mu, num_iter, mode)
    elif method == 'ISTA':
            mu = Q['metadata']['mu']
            C = fista_2d(Yf, Q['matrix'][mode], dictionary_length_f1, dictionary_length_f2, beta, mu, num_iter, mode)
    elif method == 'ADMM':
            rho = Q['metadata']['rho']
            C = admm_2d(Yf, Q['matrix'][mode], dictionary_length_f1, dictionary_length_f2, rho, beta, num_iter, mode)
    else:
        raise ValueError("Unknown model type, please choose from ['ISTA','FISTA','ADMM'].")
    
    end = time.perf_counter()
    time_elapsed = (end - start)*10**3

    return C, time_elapsed