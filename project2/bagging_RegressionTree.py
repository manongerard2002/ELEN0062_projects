from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from mlxtend.evaluate import bias_variance_decomp

from data import load_superconduct

TEST_SIZE = 0.33
RANDOM_STATE = 123
NUM_ROUNDS = 200
SAMPLE_SIZE = 500

if __name__ == "__main__":
    X, y = load_superconduct()

    bias_class, var_class, error_class = [], [], []

    sample_sizes = list(range(50, 1500, SAMPLE_SIZE))

    for sample_size in tqdm(sample_sizes):
        X_train, X_test, y_train, y_test = train_test_split(X[:sample_size], y[:sample_size], test_size=TEST_SIZE, random_state=RANDOM_STATE)
        bagging = BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=None, random_state=RANDOM_STATE), n_estimators=5, random_state=RANDOM_STATE)
        avg_expected_loss, avg_bias, avg_var = bias_variance_decomp(bagging, X_train, y_train, X_test, y_test, 
                                                                    loss='mse', random_seed=RANDOM_STATE, num_rounds=NUM_ROUNDS)

        bias_class.append(avg_bias)
        var_class.append(avg_var)
        error_class.append(avg_expected_loss)

    plt.figure(figsize=(6, 8))
    plt.plot(sample_sizes, bias_class, 'brown', label='bias^2')
    plt.plot(sample_sizes, var_class, 'yellow', label='variance')
    plt.plot(sample_sizes, error_class, 'green', label='expected error')
    plt.title('Regression tree - Influence of Learning Set Size')
    plt.xlabel('Sample Size')
    plt.ylabel('Error')
    plt.legend()
    plt.tight_layout()
    plt.show()