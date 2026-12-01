import numpy as np
from typing import Tuple
from array_utils.cpu.types import *


def soft_thresholding(array: CPUArray, threshold: float) -> CPUArray:
    """
    The Soft-Thresholding operator (also known as the "Shrinkage" operator).
    """
    return np.where(np.abs(array) <= threshold, 0, array - np.sign(array) * threshold)


def sparse_range_lasso(
    X_block: CPUArray, Z_block: CPUArray, L_block: CPUArray,
    X_block_0: CPUArray, NNT: CPUArray, C_block: CPUArray, 
    gamma: float, epsilon: float, max_iter: int, mask: BooleanCPUArray,
    optimality_tolerance: float
) -> Tuple[CPUArray, CPUArray, CPUArray]:
    """
    A trivial, ADMM based loop for implementing shrinkage. This handles
    a QP with a simple L1 norm added to it (with a coefficient `epsilon`).
    """
    for _ in range(max_iter):
        X_block = X_block_0 + NNT @ ((C_block + gamma * (Z_block - L_block)) / (1 + gamma) - X_block_0)
        Z_block = soft_thresholding(X_block + L_block, epsilon / gamma)
        Z_block = np.clip(Z_block - np.multiply(Z_block, mask), a_min=0, a_max=None)
        diff = (X_block - Z_block)
        L_block += diff
        if np.max(np.abs(diff)) / max(np.max(np.abs(Z_block)), np.max(np.abs(L_block))) < optimality_tolerance:
            break
    return X_block, Z_block, L_block
