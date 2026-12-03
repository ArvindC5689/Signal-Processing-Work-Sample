import functions
import plotUtils
import timerUtils
import probabilityUtils
import argparse
import os
import pandas as pd
import numpy as np

def main():
    parser = argparse.ArgumentParser(
        description="Match experimental signals to reference signals or benchmark a matching method."
    )
    parser.add_argument(
        "--file",
        type=str,
        help="path to an experimental signal CSV file; evaluates all experimental files when omitted",
    )
    parser.add_argument(
        "--timer",
        action="store_true",
        help="benchmark the selected matching method instead of evaluating and plotting results",
    )
    parser.add_argument("--iterations", type=int, default=10000,
                        help="number of benchmark iterations to run with --timer (default: 10000)")
    parser.add_argument(
        "--type",
        type=str,
        choices=["correlate", "mae_numpy", "mse_numpy", "mae_manual", "mse_manual"],
        default="correlate",
        help="matching method to use (default: correlate)",
    )

    args = parser.parse_args()

    if args.timer:
        return timerUtils.timeFunction(args.file, args.type, args.iterations)

    if args.file:
        return singleFileEval(args.file, args.type)

    return allFilesEval()


def singleFileEval(filename, matchType):
    exp = pd.read_csv(filename)['Intensity'].to_numpy()

    match matchType:
        case "mse_numpy":
            errVals0, errVals1, errVals2, errVals3 = functions.mseNumpy(exp)
        case "mae_numpy":
            errVals0, errVals1, errVals2, errVals3 = functions.maeNumpy(exp)
        case "mse_manual":
            errVals0, errVals1, errVals2, errVals3 = functions.mseManual(exp)
        case "mae_manual":
            errVals0, errVals1, errVals2, errVals3 = functions.maeManual(exp)
        case _:
            errVals0, errVals1, errVals2, errVals3 = functions.mseCorrelate(exp)

    minErrors = [errVals0[0][errVals0[1]], errVals1[0][errVals1[1]], errVals2[0][errVals2[1]], errVals3[0][errVals3[1]]]
    probabilityList = probabilityUtils.normalizeProbability(minErrors)

    print(minErrors)
    print(probabilityList)

    plotUtils.plotCharts(
        filename,
        errVals0[1],
        errVals1[1],
        errVals2[1],
        errVals3[1],
        minErrors,
        probabilityList,
    )

    return


def allFilesEval():
    directory = "Data_Sets/experimental/"
    files = []
    probabilities = []
    for filename in os.listdir(directory):
        files.append(filename)
        exp = pd.read_csv(directory+filename)['Intensity'].to_numpy()
        errVals0, errVals1, errVals2, errVals3 = functions.mseCorrelate(exp)
        minErrors = [errVals0[0][errVals0[1]], errVals1[0][errVals1[1]], errVals2[0][errVals2[1]], errVals3[0][errVals3[1]]]

        probabilities.append(probabilityUtils.normalizeProbability(minErrors))
        
    df = pd.DataFrame({'sample': np.array(files), 'probabilities': probabilities})  

    print(df)

    return    


if __name__ == "__main__":
    main()    
