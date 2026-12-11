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

# Step 2 - v_cell
def v_cell(u, c):
    """Compute the RMS inhibitory response of the V-cells.

    Each V-cell combines squared inputs from all preceding cell-planes
    using the same spatial synaptic weights.

    Parameters
    ----------
    u : ndarray, shape (K_prev, H, W)
        Output of the preceding layer.
    c : ndarray, shape (s, s)
        Fixed spatial synaptic weights, where s is an odd integer.
        The same weights are applied to every input cell-plane.

    Returns
    -------
    ndarray, shape (H, W)
        Root-mean-square inhibitory response at every spatial position.
    """
    u = np.asarray(u)
    c = np.asarray(c)

    # Validate the input dimensions.
    if u.ndim != 3:
        raise ValueError("u must have shape (K_prev, H, W).")

    if c.ndim != 2:
        raise ValueError("c must be a two-dimensional spatial kernel.")

    # Broadcast the spatial weights across all input cell-planes.
    # A single output cell-plane is used for the V-cell responses.
    synapses = np.broadcast_to(
        c[None, None, :, :],
        (1, u.shape[0], c.shape[0], c.shape[1])
    )

    # Calculate the weighted sum of squared inputs.
    # plane_sums handles spatial boundaries using zero-padding.
    weighted_squares = plane_sums(
        np.square(u),
        synapses
    )

    # Take the square root to obtain the RMS response.
    return np.sqrt(weighted_squares[0])

# Step 3 - s_cells
def s_cells(u, a, b, c, r):
    """Compute the output of an S-layer.

    Each S-cell combines excitatory input with shunting inhibition
    from a V-cell. The selectivity parameter r controls the response
    to the incoming pattern.

    Parameters
    ----------
    u : ndarray, shape (K_prev, H, W)
        Output of the preceding layer.
    a : ndarray, shape (K, K_prev, s, s)
        Modifiable excitatory synaptic weights, shared across all
        cells belonging to the same S-plane.
    b : ndarray, shape (K,)
        Modifiable inhibitory synaptic weights, one per S-plane.
    c : ndarray, shape (s, s)
        Fixed spatial synaptic weights used by the V-cells.
    r : float
        Positive selectivity parameter.

    Returns
    -------
    ndarray, shape (K, H, W)
        Output responses of the S-layer.
    """
    # Validate the selectivity parameter.
    if isinstance(r, (bool, np.bool_)) or not np.isscalar(r):
        raise ValueError("r must be a positive scalar.")

    try:
        r = float(r)
    except (TypeError, ValueError):
        raise ValueError("r must be a positive scalar.")

    if not np.isfinite(r) or r <= 0:
        raise ValueError("r must be a positive finite number.")

    # Convert inputs to NumPy arrays.
    u = np.asarray(u)
    a = np.asarray(a)
    b = np.asarray(b)

    # Calculate the excitatory input for every S-cell.
    e = plane_sums(u, a)

    # Calculate the inhibitory response from the V-cells.
    v = v_cell(u, c)

    # Validate the inhibitory weights.
    if b.shape != (e.shape[0],):
        raise ValueError(
            "b must contain exactly one inhibitory weight per S-plane."
        )

    # Calculate the selectivity-dependent inhibition coefficient.
    inhibition_factor = 2.0 * r / (1.0 + r)

    # Calculate the inhibitory denominator for every S-cell.
    denominator = (
        1.0
        + inhibition_factor * b[:, None, None] * v[None, :, :]
    )

    # Calculate the normalized S-cell response.
    response = (1.0 + e) / denominator - 1.0

    # Apply the rectifier function phi(x) = max(x, 0),
    # followed by multiplication with the selectivity parameter.
    return r * np.maximum(response, 0.0)

# Step 4 - c_cells
def c_cells(u_s, d, alpha, stride=1):
    """Compute the output of a C-layer.

    Each C-plane receives input only from its corresponding S-plane.
    Spatial blurring is performed using shared fixed synaptic weights,
    followed by lateral inhibition and saturation.

    Parameters
    ----------
    u_s : ndarray, shape (K, H, W)
        Output of the preceding S-layer.
    d : ndarray, shape (s, s)
        Fixed excitatory spatial weights, where s is an odd integer.
        The same weights are used for every S-plane.
    alpha : float
        Positive saturation parameter.
    stride : int, default=1
        Distance between consecutive C-cell positions.

    Returns
    -------
    ndarray, shape (K, ceil(H / stride), ceil(W / stride))
        Saturated responses of the C-layer.
    """
    u_s = np.asarray(u_s)
    d = np.asarray(d)

    # Validate the input dimensions.
    if u_s.ndim != 3:
        raise ValueError("u_s must have shape (K, H, W).")

    if d.ndim != 2:
        raise ValueError("d must be a two-dimensional spatial kernel.")

    # Ensure that the spatial kernel is an odd-sized square.
    if (
        d.shape[0] != d.shape[1]
        or d.shape[0] == 0
        or d.shape[0] % 2 == 0
    ):
        raise ValueError("d must be an odd-sized square kernel.")

    # Validate the saturation parameter.
    if isinstance(alpha, (bool, np.bool_)) or not np.isscalar(alpha):
        raise ValueError("alpha must be a positive scalar.")

    try:
        alpha = float(alpha)
    except (TypeError, ValueError):
        raise ValueError("alpha must be a positive scalar.")

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a positive finite number.")

    # Validate the stride.
    if (
        isinstance(stride, (bool, np.bool_))
        or not isinstance(stride, (int, np.integer))
        or stride < 1
    ):
        raise ValueError("stride must be a positive integer.")

    K = u_s.shape[0]

    if K == 0:
        raise ValueError("u_s must contain at least one S-plane.")

    # Construct diagonal synaptic weights so that each C-plane
    # receives input exclusively from its corresponding S-plane.
    synapses = np.zeros(
        (K, K, d.shape[0], d.shape[1]),
        dtype=np.result_type(u_s.dtype, d.dtype)
    )

    # Apply the same spatial kernel to every corresponding plane.
    plane_indices = np.arange(K)
    synapses[plane_indices, plane_indices] = d

    # Calculate the weighted spatial sum for each C-plane.
    # plane_sums also handles zero-padding and stride.
    e = plane_sums(u_s, synapses, stride=stride)

    # Calculate the average response across all C-planes
    # at each spatial position.
    v = np.mean(e, axis=0)

    # Normalize the excitatory response using lateral inhibition.
    normalized_response = (
        (1.0 + e) / (1.0 + v[None, :, :]) - 1.0
    )

    # Apply the rectification function phi(x) = max(x, 0).
    phi = np.maximum(normalized_response, 0.0)

    # Apply the saturation function psi(x) = x / (alpha + x).
    out = phi / (alpha + phi)

    return out

# Step 5 - run_network
def run_network(x, net):
    """Present an input image to the network and run every module.

    Each module consists of an S-layer followed by a C-layer.
    The output of each C-layer becomes the input to the next module.

    Parameters
    ----------
    x : ndarray, shape (16, 16)
        Input image presented to the network.
    net : list of dict
        Network modules created by new_network(). Each module contains:
        - 'a': Excitatory S-layer synaptic weights.
        - 'b': Inhibitory S-layer synaptic weights.
        - 'c': Fixed V-cell synaptic weights.
        - 'r': S-layer selectivity parameter.
        - 'd': Fixed C-layer synaptic weights.
        - 'alpha': C-layer saturation parameter.
        - 'stride': C-layer spatial stride.

    Returns
    -------
    list of dict
        One dictionary per module containing:
        - 'input': Input received by the module.
        - 's': Output of the S-layer.
        - 'c': Output of the C-layer.
    """
    # Convert the input image into a NumPy array.
    x = np.asarray(x)

    # Validate the input image dimensions.
    if x.shape != (16, 16):
        raise ValueError("x must have shape (16, 16).")

    # Add a cell-plane dimension to the input image.
    # The initial input layer contains exactly one plane.
    current_input = x[np.newaxis, :, :]

    # Store the intermediate outputs of every network module.
    layers = []

    # Run each S-layer and C-layer module sequentially.
    for module in net:

        # Compute the S-layer output using excitatory and
        # inhibitory synaptic weights and the selectivity parameter.
        s_output = s_cells(
            current_input,
            module["a"],
            module["b"],
            module["c"],
            module["r"]
        )

        # Compute the C-layer output using spatial blurring,
        # lateral inhibition, and saturation.
        c_output = c_cells(
            s_output,
            module["d"],
            module["alpha"],
            stride=module["stride"]
        )

        # Store the input and both layer outputs for this module.
        layers.append({
            "input": current_input,
            "s": s_output,
            "c": c_output
        })

        # Feed the current C-layer output into the next module.
        current_input = c_output

    return layers

# Step 6 - column_candidates
def column_candidates(u_s, column):
    """Find the winning S-cell candidates from every S-column.

    An S-column is a local spatial neighbourhood containing cells
    from all S-planes. The cell with the largest output is selected
    as a candidate if its output is strictly positive.

    Neighbourhoods are clipped at the spatial boundaries. When
    multiple cells share the maximum output, the first cell in
    (plane, row, column) order is selected.

    Parameters
    ----------
    u_s : ndarray, shape (K, H, W)
        Output of the S-layer, containing K cell-planes.
    column : int
        Odd-sized spatial neighbourhood over which competition
        takes place.

    Returns
    -------
    list of tuple
        Sorted list of distinct winning cell coordinates,
        represented as (k, i, j) Python integer tuples.
    """
    u_s = np.asarray(u_s)

    # Validate the S-layer output.
    if u_s.ndim != 3:
        raise ValueError("u_s must have shape (K, H, W).")

    # Validate the neighbourhood size.
    if (
        isinstance(column, (bool, np.bool_))
        or not isinstance(column, (int, np.integer))
        or column < 1
        or column % 2 == 0
    ):
        raise ValueError("column must be a positive odd integer.")

    K, H, W = u_s.shape

    if K == 0:
        raise ValueError("u_s must contain at least one S-plane.")

    # Half-width of the S-column neighbourhood.
    h = column // 2

    # Store distinct winning S-cell coordinates.
    candidates = set()

    # Examine an S-column centred at every spatial position.
    for i in range(H):
        for j in range(W):

            # Clip the neighbourhood to the spatial boundaries.
            i_start = max(0, i - h)
            i_end = min(H, i + h + 1)

            j_start = max(0, j - h)
            j_end = min(W, j + h + 1)

            # Extract the local block across all S-planes.
            block = u_s[
                :,
                i_start:i_end,
                j_start:j_end
            ]

            # Find the maximum-output cell.
            # np.argmax returns the first occurrence in
            # flattened (plane, row, column) order.
            flat_index = int(np.argmax(block))

            # Recover the winning cell's local coordinates.
            k, local_i, local_j = np.unravel_index(
                flat_index,
                block.shape
            )

            # Obtain the winning output value.
            max_output = block[k, local_i, local_j]

            # Keep only candidates with strictly positive output.
            if max_output > 0:
                # Convert local coordinates into absolute
                # coordinates within the original S-layer.
                candidate = (
                    int(k),
                    int(i_start + local_i),
                    int(j_start + local_j)
                )

                # A cell may win multiple overlapping columns.
                # A set ensures that each candidate is stored once.
                candidates.add(candidate)

    # Return distinct candidates in sorted order.
    return sorted(candidates)

# Step 7 - representatives
def representatives(u_s, column):
    """Select at most one representative S-cell from each S-plane.

    First, identify candidate cells using column_candidates().
    Then, select the candidate with the largest output in each plane.

    If multiple candidates within a plane have the same maximum
    output, the first candidate in sorted order is selected.

    Parameters
    ----------
    u_s : ndarray, shape (K, H, W)
        Output of the S-layer.
    column : int
        Odd-sized spatial neighbourhood used for S-column competition.

    Returns
    -------
    list of tuple
        One representative (k, i, j) per plane containing candidates,
        sorted by S-plane index k.
    """
    # Find all distinct winning candidates from the S-layer.
    candidates = column_candidates(u_s, column)

    # Store the best representative for each S-plane.
    best_by_plane = {}

    # Process candidates in sorted order.
    for k, i, j in candidates:

        # Get the output value of the current candidate.
        value = u_s[k, i, j]

        # Select the candidate if this plane has no representative yet
        # or if the candidate has a strictly larger output.
        #
        # Using a strict comparison (>) preserves the first candidate
        # in sorted order when multiple candidates have equal outputs.
        if k not in best_by_plane or value > best_by_plane[k][0]:
            best_by_plane[k] = (value, (k, i, j))

    # Return one representative per plane, sorted by plane index.
    return [
        best_by_plane[k][1]
        for k in sorted(best_by_plane)
    ]

# Step 8 - reinforce
def reinforce(module, u_prev, reps):
    """Reinforce the modifiable synapses of representative S-planes.

    For each representative (k, i, j), update the excitatory weights
    using the corresponding input neighbourhood and fixed V-cell
    weights. Update the inhibitory weight using the V-cell response
    at the representative's position.

    The original module weights and input array are not modified.

    Parameters
    ----------
    module : dict
        Network module containing:
        - 'a': Excitatory weights, shape (K, K_prev, s, s).
        - 'b': Inhibitory weights, shape (K,).
        - 'c': Fixed V-cell weights, shape (s, s).
        - 'q': Learning-rate parameter.
    u_prev : ndarray, shape (K_prev, H, W)
        Input received by the S-layer.
    reps : list of tuple
        Representative S-cells, specified as (k, i, j).

    Returns
    -------
    tuple of ndarray
        New excitatory and inhibitory weight arrays (a, b).
    """
    # Extract the module's synaptic weights and learning rate.
    a = np.asarray(module["a"])
    b = np.asarray(module["b"])
    c = np.asarray(module["c"])
    q = module["q"]

    u_prev = np.asarray(u_prev)

    # Validate the input dimensions.
    if u_prev.ndim != 3:
        raise ValueError("u_prev must have shape (K_prev, H, W).")

    if a.ndim != 4:
        raise ValueError("module['a'] must have four dimensions.")

    if b.ndim != 1:
        raise ValueError("module['b'] must be one-dimensional.")

    if c.ndim != 2:
        raise ValueError("module['c'] must be a two-dimensional kernel.")

    # Validate the spatial kernel.
    if (
        c.shape[0] != c.shape[1]
        or c.shape[0] == 0
        or c.shape[0] % 2 == 0
    ):
        raise ValueError("module['c'] must be an odd-sized square kernel.")

    K, K_prev, s, _ = a.shape
    _, H, W = u_prev.shape

    if a.shape != (K, K_prev, s, s):
        raise ValueError("The excitatory weights have an invalid shape.")

    if a.shape[1] != K_prev or c.shape != (s, s):
        raise ValueError("The synaptic kernel dimensions must match.")

    if b.shape != (K,):
        raise ValueError("The inhibitory weights must have shape (K,).")

    if isinstance(q, (bool, np.bool_)) or not np.isscalar(q):
        raise ValueError("q must be a finite scalar.")

    if not np.isfinite(q):
        raise ValueError("q must be a finite scalar.")

    # Create independent copies of the modifiable weights.
    # Floating-point precision is retained even if the original
    # arrays happen to contain integer values.
    dtype_a = np.result_type(a.dtype, u_prev.dtype, c.dtype, np.float64)
    dtype_b = np.result_type(b.dtype, np.float64)

    a_new = np.array(a, dtype=dtype_a, copy=True)
    b_new = np.array(b, dtype=dtype_b, copy=True)

    # Compute the V-cell response once for all representatives.
    v = v_cell(u_prev, c)

    # Half-width of the synaptic kernel.
    h = s // 2

    # Zero-pad the preceding layer so that neighbourhoods
    # extending beyond its boundaries contribute zero.
    padded = np.pad(
        u_prev,
        ((0, 0), (h, h), (h, h)),
        mode="constant"
    )

    # Reinforce only the S-planes that have representatives.
    for k, i, j in reps:

        # Validate the representative coordinates.
        if not (
            0 <= k < K
            and 0 <= i < H
            and 0 <= j < W
        ):
            raise ValueError(
                f"Invalid representative coordinates: {(k, i, j)}"
            )

        # Extract the input neighbourhood centred at (i, j).
        # Zero-padding automatically handles positions outside the plane.
        patch = padded[
            :,
            i:i + s,
            j:j + s
        ]

        # Update the excitatory synapses of the entire S-plane.
        # Every cell in this plane shares these same synaptic weights.
        a_new[k] += q * c[None, :, :] * patch

        # Update the inhibitory synaptic weight using the
        # V-cell response at the representative's position.
        b_new[k] += (q / 2.0) * v[i, j]

    # Return the updated weights without modifying the originals.
    return a_new, b_new

# Step 9 - self_organise
def self_organise(net, patterns, rounds, rng, max_shift=3):
    """Train the Neocognitron using unsupervised self-organisation.

    During each training round, patterns are presented in a random
    order and shifted to random spatial positions. The network is
    evaluated once for each presented pattern, after which every
    module independently selects representative S-cells and
    reinforces their corresponding synaptic weights.

    All modules learn from the same forward-pass results, ensuring
    that no module is affected by another module's weight updates
    during the current pattern presentation.

    Parameters
    ----------
    net : list of dict
        Network modules created by new_network().
    patterns : list of ndarray
        Unlabelled input patterns, each having shape (7, 7).
    rounds : int
        Number of training rounds. Each round presents every pattern
        exactly once.
    rng : numpy.random.Generator
        Random number generator used for pattern ordering and shifts.
    max_shift : int, default=3
        Maximum absolute spatial shift along either axis.

    Returns
    -------
    list of dict
        The trained network. The original network is modified in place.
    """
    # Repeat the unsupervised learning process for the requested rounds.
    for _ in range(rounds):

        # Randomly shuffle the order in which patterns are presented.
        pattern_order = rng.permutation(len(patterns))

        # Present every pattern exactly once during this round.
        for p in pattern_order:

            # Generate independent random vertical and horizontal shifts.
            dy, dx = rng.integers(
                -max_shift,
                max_shift + 1,
                size=2
            )

            # Place the selected pattern at its randomly shifted position.
            x = place(patterns[p], dy, dx)

            # Run the complete network once.
            # All module outputs are calculated using the current
            # network weights before any reinforcement takes place.
            layers = run_network(x, net)

            # Reinforce each module using the results of the same
            # forward pass.
            for module, layer in zip(net, layers):

                # Select at most one representative S-cell per plane.
                reps = representatives(
                    layer["s"],
                    module["column"]
                )

                # Update the excitatory and inhibitory synaptic weights.
                # Only planes with representatives are reinforced.
                module["a"], module["b"] = reinforce(
                    module,
                    layer["input"],
                    reps
                )

    # Return the trained network.
    return net

# Step 10 - recognise
def recognise(net, images):
    """Identify the most active C-cell for each input image.

    Each image is passed through the complete network. The output of
    the final C-layer is flattened, and the index of its most active
    C-cell is returned.

    If every C-cell in the final layer is silent (output equals zero),
    the prediction for that image is -1.

    Parameters
    ----------
    net : list of dict
        Trained Neocognitron network.
    images : list or ndarray
        Collection of input images, each having shape (16, 16).
        A single (16, 16) image is also accepted.

    Returns
    -------
    ndarray, dtype=int
        One integer prediction per image. Each prediction is the
        index of the most active final C-cell, or -1 if the
        final layer is completely silent.
    """
    # Convert the input images into a NumPy array.
    images = np.asarray(images)

    # Handle an empty collection of images.
    if images.size == 0:
        return np.empty(0, dtype=int)

    # Allow a single image to be provided without a batch dimension.
    if images.ndim == 2:
        images = images[np.newaxis, :, :]

    # Validate the input image dimensions.
    if images.ndim != 3 or images.shape[1:] != (16, 16):
        raise ValueError(
            "images must contain input images of shape (16, 16)."
        )

    # Store the recognition result for each image.
    answers = []

    # Process every input image independently.
    for image in images:

        # Run the image through the complete network.
        layers = run_network(image, net)

        if not layers:
            raise ValueError("The network must contain at least one module.")

        # Retrieve the output of the final C-layer.
        last_layer = layers[-1]["c"]

        # Flatten the final layer to obtain one value per C-cell.
        responses = last_layer.ravel()

        # Return -1 if every C-cell is completely silent.
        if np.all(responses == 0):
            answers.append(-1)

        else:
            # Select the index of the most active C-cell.
            # np.argmax returns the first index in case of a tie.
            answers.append(int(np.argmax(responses)))

    # Return all predictions as a NumPy integer array.
    return np.asarray(answers, dtype=int)

# Step 11 - invariance_report
def invariance_report(net, patterns, copies):
    """Evaluate pattern recognition and position invariance.

    Each original pattern is placed at the centre of the input layer.
    Its predicted C-cell is compared with the predictions obtained
    from its shifted, distorted, or noisy copies.

    Parameters
    ----------
    net : list of dict
        Trained Neocognitron network.
    patterns : list of ndarray
        Original patterns, each having shape (7, 7).
    copies : list of lists
        copies[i] contains the (16, 16) transformed images
        corresponding to patterns[i].

    Returns
    -------
    dict
        Dictionary containing:
        - 'cells': List of predicted final C-cell indices.
        - 'same': List of fractions of copies activating the
          corresponding original pattern's C-cell.
        - 'distinct': Boolean indicating whether all original
          patterns activate different, non-silent C-cells.
    """
    # Ensure that every original pattern has a corresponding
    # collection of transformed copies.
    if len(patterns) != len(copies):
        raise ValueError(
            "patterns and copies must contain the same number of elements."
        )

    # Recognise each original pattern after placing it
    # at the centre of the 16 x 16 input layer.
    centred_images = [
        place(p) for p in patterns
    ]

    # Obtain the winning final C-cell for each original pattern.
    cells = [
        int(answer)
        for answer in recognise(net, centred_images)
    ]

    # Calculate the fraction of transformed copies that activate
    # the same C-cell as their corresponding original pattern.
    same = []

    for cell, pattern_copies in zip(cells, copies):

        # A silent original pattern has no recognised C-cell.
        if cell == -1 or len(pattern_copies) == 0:
            same.append(0.0)
            continue

        # Recognise all shifted, distorted, or noisy copies.
        copy_answers = recognise(net, pattern_copies)

        # Calculate the fraction of copies that activate
        # the same C-cell as the original pattern.
        fraction = np.mean(copy_answers == cell)

        same.append(float(fraction))

    # Check that no original pattern is silent and that
    # every original pattern activates a different C-cell.
    distinct = bool(
        all(cell != -1 for cell in cells)
        and len(set(cells)) == len(cells)
    )

    # Return the recognition and invariance results.
    return {
        "cells": cells,
        "same": same,
        "distinct": distinct
    }

