from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
import numpy as np

from data import load_superconduct

TEST_SIZE = 0.33
RANDOM_STATE = 123
NUM_ROUNDS = 200
SAMPLE_SIZE = 1000

def bootstrapSample(X, y, n):
    randomNumbers = np.random.randint(0, len(y), n)
    
    return tuple(map(tuple, [X[randomNumbers[i]] for i in range(n)])), tuple([y[randomNumbers[i]] for i in range(n)])

if __name__ == "__main__":
    X, y = load_superconduct()

    sizeList = (500, 750, 1000, 1250, 1500, 1750, 2000)
    bayesModelSum = [{} for i in range(len(sizeList))]
    bayesModel = [{} for i in range(len(sizeList))]
    expectationLSOfy = [{} for i in range(len(sizeList))]
    expectationBias = [{} for i in range(len(sizeList))]
    variance = [{} for i in range(len(sizeList))]
    expectedVariance = [{} for i in range(len(sizeList))]
    
    for size, sizeValue in enumerate(sizeList):
        # Bayes model calculation
        X = tuple(map(tuple, X))

        for xIndex, x in enumerate(X):
            if x not in bayesModelSum[size].keys():
                bayesModelSum[size][x] = (y[xIndex], 1)
            else:
                bayesModelSum[size][x] = (bayesModelSum[size][x][0] + y[xIndex], bayesModelSum[size][x][1] + 1)

        for x in bayesModelSum[size].keys():
            bayesModel[size][x] = bayesModelSum[size][x][0] / bayesModelSum[size][x][1]

        N = 10 #Number of learning sample for the expectation
        for d in (3, ):
            for i in range(N):
                currentX = X[i * sizeValue: (i + 1) * sizeValue - 1]
                currenty = y[i * sizeValue: (i + 1) * sizeValue - 1]

                currentModelLR = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)
                pred = currentModelLR.fit(currentX, currenty).predict(sorted(bayesModel[size].keys()))

                for i, ithValue in enumerate(sorted(bayesModel[size].keys())):
                    if (d, ithValue) not in expectationLSOfy[size].keys():
                        expectationLSOfy[size][(d, ithValue)] = pred[i] / N
                    else:
                        expectationLSOfy[size][(d, ithValue)] += pred[i] / N

        # expectationLSOfy[size][(d, x)] contains the expectation_LS of y if the feature vector is equal to x
        
        for d, x in expectationLSOfy[size].keys():
            if d not in expectationBias[size].keys():
                expectationBias[size][d] = (expectationLSOfy[size][(d, x)] - bayesModel[size][x])**2 / len(bayesModel[size].keys())
            else:
                expectationBias[size][d] += (expectationLSOfy[size][(d, x)] - bayesModel[size][x])**2 / len(bayesModel[size].keys())
        
        for d in (3,):
            for i in range(N):
                currentX = X[i * sizeValue: (i + 1) * sizeValue - 1]
                currenty = y[i * sizeValue: (i + 1) * sizeValue - 1]
                
                currentModelLR = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_STATE)
                pred = currentModelLR.fit(currentX, currenty).predict(sorted(bayesModel[size].keys()))
                
                for i, ithValue in enumerate(sorted(bayesModel[size].keys())):
                    if (d, ithValue) not in variance[size].keys():
                        variance[size][(d, ithValue)] = (pred[i] - expectationLSOfy[size][(d, ithValue)])**2 / N
                    else:
                        variance[size][(d, ithValue)] += (pred[i] - expectationLSOfy[size][(d, ithValue)])**2 / N
        
        for d, x in variance[size].keys():
            if d not in expectedVariance[size].keys():
                expectedVariance[size][d] = variance[size][(d, x)] / len(bayesModel[size].keys())
            else:
                expectedVariance[size][d] += variance[size][(d, x)] / len(bayesModel[size].keys())
    
    
    plotXBias = sizeList
    plotYBias = [expectationBias[size][3] for size, _ in enumerate(plotXBias)]
    
    plotXVariance = sizeList
    plotYVariance = [expectedVariance[size][3] for size, _ in enumerate(plotXVariance)]

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6, 6))

    axes[0].plot(plotXBias, plotYBias, 'brown', label='bias^2')
    axes[0].plot(plotXVariance, plotYVariance, 'yellow', label='variance')
    axes[0].set_title('Regression tree - depth = 3')
    axes[0].set_xlabel('LS size')
    axes[0].set_ylabel('Error')
    axes[0].legend()
    
    plt.tight_layout()
    plt.show()
