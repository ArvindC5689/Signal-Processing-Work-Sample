import timeit
import pandas as pd
import functions

def timeFunction(filename, type, iterations):
    if not filename:
        filename = "Data_Sets/experimental/exp_signal0.csv"

    exp = pd.read_csv(filename)['Intensity'].to_numpy()

    match type:
        case "correlate":
            execution_time = timeit.timeit(lambda: functions.mseCorrelate(exp), number=iterations)
            print(f"MSE Correlate Optimized Time: {execution_time:.5f} seconds over {iterations} iterations")

        case "mae_numpy":
            execution_time = timeit.timeit(lambda: functions.maeNumpy(exp), number=iterations)
            print(f"MAE Numpy Optimized Time: {execution_time:.5f} seconds over {iterations} iterations")

        case "mae_manual":
            execution_time = timeit.timeit(lambda: functions.maeManual(exp), number=iterations)
            print(f"MAE Manual Time: {execution_time:.5f} seconds over {iterations} iterations")    

        case "mse_numpy":
            execution_time = timeit.timeit(lambda: functions.mseNumpy(exp), number=iterations)
            print(f"MSE Numpy Optimized Time: {execution_time:.5f} seconds over {iterations} iterations")

        case "mse_manual" :
            execution_time = timeit.timeit(lambda: functions.mseManual(exp), number=iterations)
            print(f"MSE Manual Time: {execution_time:.5f} seconds over {iterations} iterations")   

    return       














