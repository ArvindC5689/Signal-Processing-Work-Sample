'''
This file contains precomputed values and structs based on the reference signals.
Keeping specific objects in this file allows them to be calculated only once and reused as often as needed
'''

import pandas as pd
import numpy as np


ref0 = pd.read_csv('Data_Sets/reference/ref_signal0.csv')
ref1 = pd.read_csv('Data_Sets/reference/ref_signal1.csv')
ref2 = pd.read_csv('Data_Sets/reference/ref_signal2.csv')
ref3 = pd.read_csv('Data_Sets/reference/ref_signal3.csv')

ref0Vals = ref0['Intensity'].to_numpy()
ref1Vals = ref1['Intensity'].to_numpy()
ref2Vals = ref2['Intensity'].to_numpy()
ref3Vals = ref3['Intensity'].to_numpy()

prefixRef0 = np.cumsum(ref0Vals**2)
prefixRef0 = np.concatenate(([0], prefixRef0))

prefixRef1 = np.cumsum(ref1Vals**2)
prefixRef1 = np.concatenate(([0], prefixRef1))

prefixRef2 = np.cumsum(ref2Vals**2)
prefixRef2 = np.concatenate(([0], prefixRef2))

prefixRef3 = np.cumsum(ref3Vals**2)
prefixRef3 = np.concatenate(([0], prefixRef3))