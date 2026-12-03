import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import correlate
from refVals import ref0Vals, ref1Vals, ref2Vals, ref3Vals, prefixRef0, prefixRef1, prefixRef2, prefixRef3


def mseNumpy(exp):
    return (numpyMSEWindow(ref0Vals, exp), 
    numpyMSEWindow(ref1Vals, exp), 
    numpyMSEWindow(ref2Vals, exp), 
    numpyMSEWindow(ref3Vals, exp))

def maeNumpy(exp):
    return (numpyMAEWindow(ref0Vals, exp), 
    numpyMAEWindow(ref1Vals, exp), 
    numpyMAEWindow(ref2Vals, exp), 
    numpyMAEWindow(ref3Vals, exp))

def mseCorrelate(exp):
    return (correlationMSEWindow(ref0Vals, exp, prefixRef0), 
    correlationMSEWindow(ref1Vals, exp, prefixRef1), 
    correlationMSEWindow(ref2Vals, exp, prefixRef2), 
    correlationMSEWindow(ref3Vals, exp, prefixRef3))

def maeManual(exp):
    return (manualMAEWindow(ref0Vals, exp), 
    manualMAEWindow(ref1Vals, exp), 
    manualMAEWindow(ref2Vals, exp), 
    manualMAEWindow(ref3Vals, exp))


def mseManual(exp):
    return (manualMSEWindow(ref0Vals, exp), 
    manualMSEWindow(ref1Vals, exp), 
    manualMSEWindow(ref2Vals, exp), 
    manualMSEWindow(ref3Vals, exp))


def manualMAEWindow(ref, exp):
    n = len(ref)
    m = len(exp)

    errs = []

    for i in range(n - m + 1):
        window = ref[i:(i+m)]

        abs_error = 0

        for j in range(m):
            abs_error += abs(window[j] - exp[j])

        errs.append(abs_error/m)

    return (errs, np.argmin(errs))

def numpyMAEWindow(ref, exp):
    windows = sliding_window_view(ref, window_shape=len(exp))
    errs = np.mean(abs(windows - exp), axis=-1)
    return (errs, np.argmin(errs))


def manualMSEWindow(ref, exp):
    n = len(ref)
    m = len(exp)

    errs = []

    for i in range(n - m + 1):
        window = ref[i:(i+m)]
        sqr_error = 0

        for j in range(m):
            sqr_error += (window[j] - exp[j])**2

        errs.append(sqr_error/m)

    return (errs, np.argmin(errs))

def numpyMSEWindow(ref, exp):
    windows = sliding_window_view(ref, window_shape=len(exp))
    errs = np.mean((windows - exp)**2, axis=-1)
    return (errs, np.argmin(errs))

def correlationMSEWindow(ref, exp, prefix):
    m = len(exp)
    ref_squared = prefix[m:] - prefix[:-m]
    exp_squared = np.sum(exp**2)
    cross = correlate(ref, exp, mode='valid', method='direct')
    errs = ((ref_squared + exp_squared) - (2 * cross)) / m
    return (errs, np.argmin(errs))
