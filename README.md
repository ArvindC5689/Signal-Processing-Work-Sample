# Signal Matching and Classification

## Running the Project

The project runs as a standard Python script and is controlled through command-line arguments. Run commands from the project directory.

```bash
python3 main.py
```

When the script is run without any arguments, it evaluates every experimental signal in `Data_Sets/experimental/`. Each signal is matched against the reference signals, and the script prints the probability that it belongs to each reference.

### Command-Line Options

#### `--file`

Use `--file` to evaluate one experimental signal instead of the entire experimental folder.

```bash
python3 main.py --file Data_Sets/experimental/exp_signal0.csv
```

The script prints the minimum errors and match probabilities for the selected file. It also plots the experimental signal over each reference signal. In each plot, the experimental signal is shifted to the position where that reference produced its lowest calculated error.

#### `--type`

Use `--type` to select the method used to calculate the errors for a single-file evaluation or timer run. The default method is `correlate`.

Available methods are:

- `correlate`
- `mae_numpy`
- `mse_numpy`
- `mae_manual`
- `mse_manual`

```bash
python3 main.py --file Data_Sets/experimental/exp_signal0.csv --type mse_numpy
```

The no-argument, all-files evaluation currently uses the default correlation MSE method.

#### `--timer` and `--iterations`

Use `--timer` to benchmark the selected error-calculation method. The `--iterations` option controls how many times the method is run, with a default of `10,000` iterations.

```bash
python3 main.py --timer --type correlate --iterations 10000
```

You can combine `--file` with `--timer` to benchmark a specific experimental signal. When no file is supplied, the timer uses `Data_Sets/experimental/exp_signal0.csv`.

## Project Overview

This project matches experimental sample signals against a collection of reference signals. For each sample, the goal is to find its best alignment with every reference and then assign a probability to each possible reference match.

The project prompt suggested sliding each sample across a reference as a window to find the best match, so I used that as the starting point. At every possible position, the sample is compared with the reference window of the same length. The position with the lowest error is treated as the best alignment for that reference. The best errors across all references can then be converted into match probabilities.

## Similarity Measures Considered

I considered three approaches for measuring similarity:

- Pearson correlation
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)

### Why I Didn't Use Pearson Correlation

I decided not to use Pearson correlation for two main reasons.

First, after plotting several samples over the reference signals, the samples appeared to occupy similar value ranges to the references and did not appear to contain major outliers. Because the absolute signal values were meaningful and reasonably well behaved, measuring the distance between the values seemed more appropriate.

Second, correlation mainly measures whether two signals have the same shape. It does not fully account for their absolute vertical positions. For example, a sample could have exactly the same shape as one part of a reference but be shifted upward. Pearson correlation could still report a value of `1`, even though the sample values do not actually line up with that part of the reference. If a later section of the reference matches the sample's values more closely but has a slightly less exact shape, correlation could still prefer the vertically shifted section.

For this reason, I chose error-based distance measures instead. Both MSE and MAE penalize differences in the actual signal values as the sample moves across each reference.

## MAE vs. MSE

Mean Absolute Error is the average absolute difference between corresponding sample and reference values:

```text
MAE = mean(|reference - sample|)
```

Mean Squared Error is similar, but it squares each difference before taking the mean:

```text
MSE = mean((reference - sample)^2)
```

The main practical distinction is that MSE penalizes large errors much more heavily than MAE. From my research, including asking AI for an initial explanation and then reviewing other sources online, MSE also appeared to be the more standard choice for this type of error calculation.

Apart from how the individual errors are weighted, the MAE and MSE matching algorithms are nearly identical. I therefore implemented both and benchmarked them to see whether either approach produced a meaningful difference in performance.

## Baseline Implementations

The `manualMSEWindow` and `manualMAEWindow` functions are the brute-force baseline implementations. They directly slide the sample over every valid reference window, calculate the point-by-point error for each alignment, and return the alignment with the lowest error. These versions intentionally avoid optimization so that they provide a straightforward implementation to compare against the optimized approaches.

## Timing

I used Python's `timeit` library to benchmark the implementations. `timeit` is designed to avoid several common timing pitfalls, disables garbage collection during measurements by default, and allows the number of iterations to be specified. Running each implementation many times provides a more stable performance comparison than measuring a single execution.

The brute-force implementations produced the following results over 10,000 iterations:

| Implementation | Iterations | Total Time (seconds) |
| --- | ---: | ---: |
| Manual MSE | 10,000 | 9.74412 |
| Manual MAE | 10,000 | 8.24605 |

## Selecting the Best Window

After calculating an error value for every possible window in a reference signal, the window with the smallest error is selected as that reference's best match. The same process is then repeated for each remaining reference signal. This produces one minimum error value per reference for the sample being evaluated.

## Assigning Match Probabilities

The next step is to convert the minimum error for each reference into a set of match probabilities. After asking AI about commonly used approaches and reviewing the suggested options, I chose inverse weighting because it was the simplest and most straightforward method for this prototype.

Each error is first converted into a weight by taking its inverse:

```text
weight = 1 / (error + offset)
```

The weights are then normalized so that they add up to `1`:

```text
probability = weight / sum(all weights)
```

Inverse weighting works well here because all of the error values are non-negative, and a smaller error should produce a higher probability. However, an error of exactly zero would cause the inverse weight to become undefined. To prevent this, I add a very small offset value to each error before taking its inverse. This avoids division by zero while preserving the intended relationship between the errors and probabilities.

I also considered other options suggested by AI, including softmax. Those approaches introduced additional complexity that did not seem necessary at this stage. Since this project is a prototype, I prioritized a simple method that produces reasonable results over building a more comprehensive probability model immediately.

## Optimization with NumPy Sliding Windows

The project prompt emphasizes that:

> Execution efficiency is of keen importance to support eventual large-scale, real-time processing deployment.

The manual implementations are useful as clear baselines, but their Python loops are too slow for that eventual use case. To find a faster approach, I researched optimized libraries for sliding-window signal processing and also asked AI for suggestions. One of the recommended options was NumPy's `sliding_window_view` function from the `numpy.lib.stride_tricks` module.

`sliding_window_view` exposes all valid windows of the reference signal at once. NumPy can then compare those windows with the sample using vectorized operations implemented in optimized compiled code, avoiding the nested Python loops used by the manual implementations. This makes the calculations significantly faster.

Vectorization can require additional memory for the intermediate calculations across all windows. However, the reference signals used at this stage are relatively small, so the performance benefit seemed worth the memory tradeoff.

I implemented NumPy-optimized versions for both metrics in `numpyMAEWindow` and `numpyMSEWindow`.

### NumPy Benchmark Results

| Implementation | Iterations | Total Time (seconds) |
| --- | ---: | ---: |
| NumPy MAE | 10,000 | 0.27522 |
| NumPy MSE | 10,000 | 0.27342 |
| NumPy MAE | 100,000 | 2.76976 |
| NumPy MSE | 100,000 | 2.77053 |

Compared with the manual 10,000-iteration benchmarks, NumPy reduced the MAE runtime from `8.24605` seconds to `0.27522` seconds, a speedup of approximately **30.0x**. It reduced the MSE runtime from `9.74412` seconds to `0.27342` seconds, a speedup of approximately **35.6x**.

This was a major time savings: the NumPy implementations were approximately 30 to 36 times faster than the brute-force Python versions.

## Optimizing MSE with Cross-Correlation

The second optimization suggested by AI was a clever algebraic rearrangement of the MSE calculation. The squared difference between two values can be expanded as:

```text
(a - b)^2 = a^2 + b^2 - 2ab
```

Applied to a reference window and an experimental sample of length `m`, the MSE becomes:

```text
MSE = (sum(reference_window^2)
       + sum(sample^2)
       - 2 * sum(reference_window * sample)) / m
```

This form is useful because the three terms can be calculated more efficiently than recomputing every squared difference for every window:

- `sum(reference_window^2)` can be retrieved from precomputed prefix sums.
- `sum(sample^2)` only needs to be calculated once for the sample.
- `sum(reference_window * sample)` is a sliding dot product that can be calculated for every alignment using cross-correlation.

Because the project has a fixed set of reference signals, I precomputed the prefix sums of the squared values for each reference and stored them in `refVals.py`. The sum of the squares for any reference window can then be found by subtracting two prefix-sum values instead of summing the entire window again.

For the sliding dot products, I used the AI-suggested `scipy.signal.correlate`. SciPy supports both direct cross-correlation and FFT-based correlation. Direct calculation can work well for the current signal sizes, while FFT-based correlation may become more efficient as the signals and windows grow. The current implementation explicitly uses the `direct` method, but keeping SciPy's correlation function makes it straightforward to test `auto` or `fft` in the future.

I could also have implemented the dot products using basic NumPy operations. I kept `scipy.signal.correlate` because it provides an optimized signal-processing implementation and supports switching correlation algorithms without changing the surrounding MSE calculation.

This algebraic approach is implemented in `correlationMSEWindow`.

### Cross-Correlation Benchmark Results

| Implementation | Iterations | Total Time (seconds) |
| --- | ---: | ---: |
| Correlation MSE | 10,000 | 0.15013 |
| Correlation MSE | 100,000 | 1.48868 |

At 10,000 iterations, the cross-correlation implementation reduced the MSE runtime from the manual implementation's `9.74412` seconds to `0.15013` seconds, a speedup of approximately **64.9x**. It was also approximately **1.8x** faster than the NumPy sliding-window MSE implementation's `0.27342` seconds.

## Conclusion and Future Improvements

Of the approaches implemented in this project, the cross-correlation MSE method produced the best overall performance. It was especially interesting to see how the algebraic structure of squared error made such a dramatic optimization possible. Expanding the squared difference allowed most of the work to be precomputed or expressed as an optimized sliding dot product, reducing the runtime far beyond the original manual implementation.

With more time, I would also explore more rigorous methods for creating the match probabilities. Inverse weighting is a good starting point for the prototype, but after reviewing some of the results, I noticed that the probabilities for certain best matches were not as high as I expected. This may be because inverse weighting does not emphasize small error differences strongly enough when the best reference choices have similar scores. A more sophisticated probability method could create greater separation between those close matches and produce probabilities that better represent the confidence of the result.

Overall, this was a fun project to work on. I did rely quite a bit on AI and Google search to help me understand concepts and possible implementations, as I am not too experienced with the signal processing world, but I learned quite alot and had alot of fun playing around with researching and implementing different algorithms. It was really cool to see in real time how clever tricks can optimize runtime. The implementation is still a little rough because I had to work on it on and off, and with more time I would refine and clean up the code, like adding testing as an example.
