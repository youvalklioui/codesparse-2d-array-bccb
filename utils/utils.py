import random
from datetime import datetime

import torch


def db(x: torch.Tensor):
    """Converts a squared magnitude value to decibels."""
    return 10 * torch.log10(torch.abs(x))


def soft_thresh(x, beta: float):
    """Applies soft thresholding to the input tensor.
    Parameters:
        x (torch.Tensor): Input tensor.
        beta (float): Threshold value.
    """
    return torch.exp(1j * x.angle()) * torch.maximum(
        torch.abs(x) - beta,
        torch.tensor([0.0], dtype=torch.abs(x).dtype)
    )


def set_random_seeds(seed: int):
    """Sets the random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)



def randu(shape, a, b, dtype=torch.float64):
    """Generates a tensor of dimensions `shape` with samples from a uniform distribution over [a, b].
    Parameters:
        shape (tuple): Desired shape of the output tensor.
        a (float): Lower bound of the uniform distribution.
        b (float): Upper bound of the uniform distribution.
        dtype: Data type of the output tensor.

    Returns:
        torch.Tensor: Tensor of shape `shape` with samples from U(a, b).
    """
    random_tensor = a + (b - a) * torch.rand(shape, dtype=dtype)

    return random_tensor


def randn(shape, mean, std_dev, dtype=torch.float64):
    """
    Generates a tensor of dimensions `shape` with samples from a Normal distribution N(mean, std_dev).
    Parameters:
        shape (tuple): Desired shape of the output tensor.
        mean (float): Mean of the normal distribution.
        std_dev (float): Standard deviation of the normal distribution.
        dtype: Data type of the output tensor.
    Returns:
        torch.Tensor: Tensor of shape `shape` with samples from N(mean, std_dev).
    """
    random_tensor = mean + std_dev * torch.randn(shape, dtype=dtype)

    return random_tensor


def randi(low, high, k):
    """
    Returns a tensor of k integers drawn without replacement from the interval [low, high] (inclusive).

    Parameters:
        low (int): Lower bound of the interval.
        high (int): Upper bound of the interval.
        k (int): Number of integers to draw.

    Returns:
        torch.Tensor: Tensor of shape (k,) containing the drawn integers.
    """
    # Ensure the size is not larger than the number of possible values
    assert k <= (high - low + 1), "k cannot be larger than the number of available integers."

    all_integers = torch.arange(low, high + 1)
    random_selection = all_integers[torch.randperm(all_integers.size(0))][:k]

    return random_selection


def weights_bccb(R, L1, L2):
    """
    Given a block circulant with circulant blocks matrix (BCCB) R, this function computes the weight matrix Ω used in the fast implementation of ISTA, FISTA, 
    and ADMM for the 2D sparse recovery problem. Checkout the paper for more details on the definition of Ω and its role in the fast implementations.

    Parameters:
    -R (torch.Tensor):  A BCCB matrix of shape (L1*L2) by (L1*L2) with L2 circulant blocks each of size L1 by L1.
    -L2 (int): The number of circulant blocks in R.
    -L1 (int): The size of a circulant block in R.

    Returns:
    -W (torch.Tensor): The weight matrix Ω of shape (L1, L2) used in the fast implementation of ISTA, FISTA, and ADMM.
    """

    pi_double = torch.tensor(torch.pi, dtype=torch.float64)

    r = R[:, 0]  # Extract the first column of R, which provides a full characterization of R.

    Q = r.reshape(L2, L1).T  # Reshape the vector r into a matrix Q of shape (L1, L2) using major-column order.

    W = torch.zeros((L1, L2), dtype=R.dtype)  # Initialize the weight matrix W with zeros

    l2 = torch.arange(L2).unsqueeze(0).to(R.dtype)
    l1 = torch.arange(L1).unsqueeze(-1).to(R.dtype)

    F1 = torch.exp(-1j * 2 * pi_double * l1 @ l1.T / L1)

    for k2 in range(L2):
        e = torch.exp(-1j * 2 * pi_double * l2 * k2 / L2)
        W[:, k2] = torch.fft.fft(torch.sum(Q * e, axis=1), axis=0)

    return W


def angles_to_harmonics(angles):
    """
    Converts a set of tuple of angles coordinates to their corresponding set of harmonics tuples.

    Parameters:
    - angles: torch tensor of size (N, 2), each row contains a pair [phi, theta] in degrees.

    Returns:
    - harmonics: torch tensor of size (N, 2), each row contains a pair [f1, f2] of harmonics.
    """

    angles = torch.rad2deg(angles)

    f1 = 0.5 * torch.cos(angles[:, 0]) * torch.sin(angles[:, 1])
    f2 = 0.5 * torch.sin(angles[:, 0]) * torch.sin(angles[:, 1])
    harmonics = torch.stack([f1, f2], dim=1)

    return harmonics


def harmonics_to_angle(harmonics):
    """
    Converts a set of harmonics tuples to their corresponding set of angles coordinates.

    Parameters:
    - harmonics: torch tensor of size (N, 2), each row contains a pair [f1, f2] in normalized frequency units.
    Returns:
    - angles: torch tensor of size (N, 2), each row contains a pair [phi, theta] in degrees.
    """
    theta = torch.asin(2 * torch.sqrt(harmonics[:, 0] ** 2 + harmonics[:, 1] ** 2))
    phi = torch.remainder(torch.atan2(harmonics[:, 1], harmonics[:, 0]), 2 * torch.pi)
    angles = torch.rad2deg(torch.stack([phi, theta], dim=1))

    return angles


def generate_2d_harmonics(num_harmonics_tuples, min_separation):
    """
    Generates num_harmonics_tuples of harmonics tuples (f1, f2) in the range [-0.5, 0.5[ x [-0.5, 0.5[ such that the minimum separation between any
    two tuples is at least min_separation.

    Parameters:
    - num_harmonics_tuples (int): Number of harmonics tuples to generate.
    - min_separation (float): Minimum separation between any two tuples.
    """
    grid_size = 500
    mask = torch.zeros((grid_size, grid_size), dtype=torch.bool)  # False = free

    # Function to mark excluded square in the mask
    def mark_square(center):
        cf1 = int(center[0].item() * grid_size) % grid_size
        cf2 = int(center[1].item() * grid_size) % grid_size
        half_side = int((min_separation / 2) * grid_size)

        f1s = torch.arange(cf1 - half_side, cf1 + half_side + 1)
        f2s = torch.arange(cf2 - half_side, cf2 + half_side + 1)

        # Wrap indices modulo grid_size
        f1s = f1s % grid_size
        f2s = f2s % grid_size

        F1, F2 = torch.meshgrid(f1s, f2s, indexing="ij")
        mask[F1, F2] = True

    tuples = []
    for k in range(num_harmonics_tuples):
        # Find all free coordinates
        free_indices = torch.nonzero(~mask, as_tuple=False)
        if free_indices.shape[0] == 0:
            raise RuntimeError("No free space left to place new tuple.")

        # Pick random free location
        idx = torch.randint(0, free_indices.shape[0], (1,))
        chosen = free_indices[idx].flatten()

        # Convert grid index to continuous coordinate
        f1 = (chosen[0].float() + 0.5) / grid_size
        f2 = (chosen[1].float() + 0.5) / grid_size
        tuple = torch.tensor([f1, f2]) - 0.5  
        tuples.append(tuple)

        # Mark exclusion square for this tuple
        mark_square(tuple)
    harmonics = torch.stack(tuples).to(torch.float64)

    return harmonics


def harmonics_to_grid_snap(harmonics, harmonic_grid_f1, harmonic_grid_f2):
    """
    Snap each coordinate in F to the closest value in f1 and f2, and return indices of snapped coordinates. This function is useful for generating the support of the sparse representation c given the continuous-valued harmonics tuples.

    Parameters:
        harmonics  (torch.Tensor): Shape (K, 2), each row contains a tuple of continuous values of harmonics (f1c, f2c).
        harmonic_grid_f1 (torch.Tensor): Shape (N1,), uniform grid for snapping the value of the harmonics in the first dimension.
        harmonic_grid_f2 (torch.Tensor): Shape (N2,), uniform grid for snapping the value of the harmonics in the second dimension.

    Returns:
        torch.Tensor: Shape (K, 2), snapped coordinates, i.e. each (f1c,f2c) maps to (idx_f1, idx_f2) such that harmonic_grid_f1[idx_f1] is the closest value to f1c
         and harmonic_grid_f2[idx_f2] is the closest value to f2c.
    """
    # Ensure f1, f2 are 1D
    harmonic_grid_f1 = harmonic_grid_f1.flatten()
    harmonic_grid_f2 = harmonic_grid_f2.flatten()

    # For first dimension: compute |F_1 - f1|
    dist_f1 = torch.abs(harmonics[:, 0].unsqueeze(1) - harmonic_grid_f1.unsqueeze(0))
    idx_f1 = dist_f1.argmin(dim=1)

    # For second dimension: compute |F_2 - f2|
    dist_f2 = torch.abs(harmonics[:, 1].unsqueeze(1) - harmonic_grid_f2.unsqueeze(0))
    idx_f2 = dist_f2.argmin(dim=1)

    # Combine the indices along dimensions
    indices = torch.stack([idx_f1, idx_f2], dim=1)
    
    return indices


def fast_bccb_inverse(R, L1, L2):
    """
    Computes the inverse of a BCCB matrix R efficiently using FFTs. R is assumed to be of shape (L1*L2, L1*L2) with L2 circulant blocks each of size L1 by L1.

    Parameters:
        R (torch.Tensor): The input matrix of shape (L1*L2, L1*L2).
        L1 (int): The length of the first dimension of the block.
        L2 (int): The length of the second dimension of the block.

    Returns:
        torch.Tensor: The inverse of the BCCB matrix.
    """

    pi_double = torch.tensor(torch.pi, dtype=torch.float64)
    L = L1 * L2
    W = 1 / weights_bccb(R, L1, L2)
    R_inverse = torch.zeros(R.shape, dtype=R.dtype)
    k1 = torch.arange(L1, dtype=torch.float64).reshape(-1, 1) / L1
    k2 = torch.arange(L2, dtype=torch.float64).reshape(1, -1) / L2

    for l2 in range(L2):
        for l1 in range(L1):
            Z = torch.exp(-1j * 2 * pi_double * k1 * l1) @ torch.exp(
                -1j * 2 * pi_double * k2 * l2
            )
            n = l2 * L1 + l1
            R_inverse[:, n] = (torch.fft.ifft2(W * Z).T).reshape(L)

    return R_inverse


def dictionary_mapping(D, subdictionary_length_f1, subdictionary_length_f2, method):
    """
    Returns the correct matrix to be used in the iterative wrapper depending on the algorithm and implementation mode.
    Parameters:
    - D (torch.Tensor): The dictionary matrix of shape (M, L1*L2).
    - subdictionary_length_f1 (int): Length of the subdictionary used for estimating the harmonics in the first dimension (L1).
    - subdictionary_length_f2 (int): Length of the subdictionary used for estimating the harmonics in the second dimension (L2).

    Returns:
    - Q (dict): A dictionary containing the mapping matrices and metadata.
    """
    Q = {}
    Q['matrix'] = {}
    Q['metadata'] = {"subdictionary_length_f1": subdictionary_length_f1, "subdictionary_length_f2": subdictionary_length_f2}

    if method in ['ISTA', 'FISTA']:
        mu = 1 / torch.linalg.norm(D, ord=2) ** 2
        R = torch.eye(D.shape[1], dtype=D.dtype) - mu * D.conj().T @ D
        Q['matrix']['regular'] = torch.eye(D.shape[1], dtype=D.dtype) - mu * D.conj().T @ D
        Q['matrix']['fast'] = weights_bccb(R, subdictionary_length_f1, subdictionary_length_f2)
        Q['metadata']['mu'] = mu
    elif method == 'ADMM':
        rho = 1.0
        R = D.conj().T @ D + rho * torch.eye(D.shape[1], dtype=D.dtype)
        Q['matrix']['regular'] = fast_bccb_inverse(R, subdictionary_length_f1, subdictionary_length_f2)
        Q['matrix']['fast'] = 1 / weights_bccb(R, subdictionary_length_f1, subdictionary_length_f2)
        Q['metadata']['rho'] = rho

    return Q













