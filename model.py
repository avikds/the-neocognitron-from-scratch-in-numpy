"""
The Neocognitron from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - plane_sums
import numpy as np

def plane_sums(u, a, stride=1):
    """Compute the weighted input received by every cell-plane.

    Each output cell uses the same spatial synaptic weights, shifted to
    its own position. Values outside the input boundaries are treated
    as zero.

    Parameters
    ----------
    u : ndarray, shape (K_prev, H, W)
        Output of the preceding layer, containing K_prev cell-planes.
    a : ndarray, shape (K, K_prev, s, s)
        Synaptic weights for the new layer, where s is an odd integer.
    stride : int, default=1
        Distance between consecutive output-cell positions.

    Returns
    -------
    ndarray, shape (K, ceil(H / stride), ceil(W / stride))
        Weighted input for each cell in the new layer.
    """
    u = np.asarray(u)
    a = np.asarray(a)

    # Validate input dimensions and kernel configuration.
    if u.ndim != 3:
        raise ValueError("u must have shape (K_prev, H, W).")

    if a.ndim != 4:
        raise ValueError("a must have shape (K, K_prev, s, s).")

    if a.shape[1] != u.shape[0]:
        raise ValueError(
            "The number of input cell-planes in a and u must match."
        )

    if (
        a.shape[2] != a.shape[3]
        or a.shape[2] == 0
        or a.shape[2] % 2 == 0
    ):
        raise ValueError("The synaptic kernel must be an odd-sized square.")

    if (
        isinstance(stride, (bool, np.bool_))
        or not isinstance(stride, (int, np.integer))
        or stride < 1
    ):
        raise ValueError("stride must be a positive integer.")

    K, K_prev, s, _ = a.shape
    _, H, W = u.shape

    # Half-width of the synaptic kernel.
    h = s // 2

    # Calculate output dimensions using ceiling division.
    out_h = (H + stride - 1) // stride
    out_w = (W + stride - 1) // stride

    # Zero-pad the input along its spatial dimensions.
    # This ensures that out-of-bounds positions contribute zero.
    padded = np.pad(
        u,
        ((0, 0), (h, h), (h, h)),
        mode="constant"
    )

    # Initialize the output array.
    out = np.zeros(
        (K, out_h, out_w),
        dtype=np.result_type(u.dtype, a.dtype)
    )

    # Accumulate weighted inputs across all kernel positions.
    for sy in range(s):
        for sx in range(s):

            # Extract the corresponding spatial positions.
            # Stride determines the spacing between output positions.
            window = padded[
                :,
                sy : sy + stride * out_h : stride,
                sx : sx + stride * out_w : stride
            ]

            # Multiply synaptic weights by input values and sum
            # across all preceding cell-planes.
            out += np.einsum(
                "kp,phw->khw",
                a[:, :, sy, sx],
                window
            )

    return out

