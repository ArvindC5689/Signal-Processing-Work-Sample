import pandas as pd
import matplotlib.pyplot as plt
from refVals import ref0, ref1, ref2, ref3



def plotCharts(
    filename,
    minIndex0,
    minIndex1,
    minIndex2,
    minIndex3,
    minErrors,
    probabilities,
):
    exp = pd.read_csv(filename)

    exp_shifted0, exp_shifted1, exp_shifted2, exp_shifted3, = [exp.copy() for _ in range(4)]
    exp_shifted0["Time"] += minIndex0
    exp_shifted1["Time"] += minIndex1
    exp_shifted2["Time"] += minIndex2
    exp_shifted3["Time"] += minIndex3


    fig, ((ax0, ax1), (ax2, ax3)) = plt.subplots(nrows=2, ncols=2, figsize=(15, 8))
    exp_shifted0.plot(ax=ax0, x='Time', y='Intensity', label='Experimental')
    ref0.plot(ax=ax0, x='Time', y='Intensity', label='Reference')
    exp_shifted1.plot(ax=ax1, x='Time', y='Intensity', label='Experimental')
    ref1.plot(ax=ax1, x='Time', y='Intensity', label='Reference')
    exp_shifted2.plot(ax=ax2, x='Time', y='Intensity', label='Experimental')
    ref2.plot(ax=ax2, x='Time', y='Intensity', label='Reference')
    exp_shifted3.plot(ax=ax3, x='Time', y='Intensity', label='Experimental')
    ref3.plot(ax=ax3, x='Time', y='Intensity', label='Reference')

    axes = (ax0, ax1, ax2, ax3)
    for index, axis in enumerate(axes):
        axis.set_title(
            f"Reference Signal {index}\n"
            f"Error: {minErrors[index]:.6g} | "
            f"Probability: {probabilities[index]:.2%}"
        )

    fig.tight_layout(h_pad=3.0)

    plt.show()

    return
