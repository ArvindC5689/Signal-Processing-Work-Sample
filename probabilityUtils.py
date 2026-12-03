import numpy as np

def normalizeProbability(errors):

    weights = [1 / (x + .000001) for x in errors]
    total = np.sum(weights)
    probabilities = [w / total for w in weights]

    return probabilities