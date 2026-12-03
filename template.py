'''
This file is a representation of some of the AI generated templates I used to create my own specific functions.
'''

import timeit
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import correlate


def vectorized_window_mse():
    # 1. Define your reference signal and the shorter pattern to match
    reference = np.array([10, 12, 15, 20, 22, 18, 14, 11])
    pattern = np.array([15, 20, 22])

    # 2. Create sliding windows of the same length as the pattern
    # Shape becomes (num_windows, window_size) -> (6, 3)
    windows = sliding_window_view(reference, window_shape=len(pattern))

    # 3. Sum (or take the mean) along the window axis (axis=-1)
    ssd = np.sum((windows - pattern) ** 2, axis=-1)  # Sum of Squared Differences
    mse = np.mean((windows - pattern) ** 2, axis=-1) # Mean Squared Error

    # 4. Find the starting index of the best match (lowest difference)
    best_index = np.argmin(ssd)

    print("SSD at each position:", ssd)
    # Output: [ 89  38   0  50 113  89]
    print("Best match starts at index:", best_index)
    # Output: 2


def expanded_mse_correlation():
    ref = np.array([1, 2, 3, 4], dtype=np.float64)
    exp = np.array([2, 3], dtype=np.float64)

    # Precompute once per reference signal
    prefix = np.concatenate(([0], np.cumsum(ref ** 2)))

    # Get experimental signal length
    m = len(exp)

    # Part 1: Sum of squared reference values per window
    ref_squared = prefix[m:] - prefix[:-m]

    # Part 2: Sum of squared experimental values
    exp_squared = np.sum(exp ** 2)

    # Part 3: Sum of paired multiplications per window
    cross = correlate(ref, exp, mode="valid", method="fft")

    # Combine all three parts to calculate MSE
    mse = (ref_squared + exp_squared - 2 * cross) / m

    # Prevent negative errors caused by floating-point rounding
    mse = np.maximum(mse, 0)

    # Find the best matching window
    best_lag = np.argmin(mse)
    best_mse = mse[best_lag]

    print(best_lag)
    print(best_mse)

def benchmark_operation():
    # Lambda passes the input into the operation being timed.
    def compute(x, y):
        return x ** y

    # Wrap the call in a zero-argument lambda
    execution_time = timeit.timeit(lambda: compute(10, 5), number=100000)
    print(f"Total time: {execution_time:.5f} seconds")


def errors_to_probabilities(weights):
    # Invert weights
    inverse_weights = [1.0 / w for w in weights]
    # Normalize to sum to 1
    total = sum(inverse_weights)
    return [iw / total for iw in inverse_weights]
