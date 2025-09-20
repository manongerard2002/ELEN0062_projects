from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import numpy as np

from data import load_superconduct

TEST_SIZE = 0.33
RANDOM_STATE = 123
NUM_ROUNDS = 200
SAMPLE_SIZE = 1000

if __name__ == "__main__":
    X, y = load_superconduct()

    # Bayes model calculation
    X = tuple(map(tuple, X))
    bayesModelSum = {} 

    for xIndex, x in enumerate(X):
        if x not in bayesModelSum.keys():
            bayesModelSum[x] = (y[xIndex], 1)
        else:
            bayesModelSum[x] = (bayesModelSum[x][0] + y[xIndex], bayesModelSum[x][1] + 1)

    bayesModel = {}
    for x in bayesModelSum.keys():
        bayesModel[x] = bayesModelSum[x][0] / bayesModelSum[x][1]

    N = 20 # Number of learning sample for the expectation
    expectationLSOfy = {}
    for d in range(1, 11):
        for i in range(N):
            currentX = X[i * 500: (i + 1) * 500 - 1]
            currenty = y[i * 500: (i + 1) * 500 - 1]

            currentModelLR = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)
            pred = currentModelLR.fit(currentX, currenty).predict(sorted(bayesModel.keys()))

            for i, ithValue in enumerate(sorted(bayesModel.keys())):
                if (d, ithValue) not in expectationLSOfy.keys():
                    expectationLSOfy[(d, ithValue)] = pred[i] / N
                else:
                    expectationLSOfy[(d, ithValue)] += pred[i] / N

    # expectationLSOfy[(d, x)] contains the expectation_LS of y if the feature vector is equal to x

    expectationBias = {}

    for d, x in expectationLSOfy.keys():
        if d not in expectationBias.keys():
            expectationBias[d] = (expectationLSOfy[(d, x)] - bayesModel[x])**2 / len(bayesModel.keys())
        else:
            expectationBias[d] += (expectationLSOfy[(d, x)] - bayesModel[x])**2 / len(bayesModel.keys())
    
    variance = {}
    
    for d in range(1, 11):
        for i in range(N):
            currentX = X[i * 500: (i + 1) * 500 - 1]
            currenty = y[i * 500: (i + 1) * 500 - 1]     
            
            currentModelLR = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)
            pred = currentModelLR.fit(currentX, currenty).predict(sorted(bayesModel.keys()))
            
            for i, ithValue in enumerate(sorted(bayesModel.keys())):
                if (d, ithValue) not in variance.keys():
                    variance[(d, ithValue)] = (pred[i] - expectationLSOfy[(d, ithValue)])**2 / N
                else:
                    variance[(d, ithValue)] += (pred[i] - expectationLSOfy[(d, ithValue)])**2 / N

    expectedVariance = {}
    
    for d, x in variance.keys():
        if d not in expectedVariance.keys():
            expectedVariance[d] = variance[(d, x)] / len(bayesModel.keys())
        else:
            expectedVariance[d] += variance[(d, x)] / len(bayesModel.keys())
    
    
    plotXBias = [i for i in range(1, 11)]
    plotYBias = [expectationBias[d] for d in plotXBias]
    
    plotXVariance = [i for i in range(1, 11)]
    plotYVariance = [expectedVariance[d] for d in plotXVariance]

    plotXE = [i for i in range(1, 11)]
    plotYE = [x + y for x, y in zip(plotYBias, plotYVariance)]

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6, 6))

    axes[0].plot(plotXBias, plotYBias, 'brown', label='bias^2')
    axes[0].plot(plotXVariance, plotYVariance, 'yellow', label='variance')
    axes[0].plot(plotXE, plotYE, 'blue', label='average error')
    axes[0].set_title('Regression tree - Bias and Variance')
    axes[0].set_xlabel('Algorithm Complexity(max-depth)')
    axes[0].set_ylabel('Error')
    axes[0].legend()
    
    plt.tight_layout()
    plt.show()
