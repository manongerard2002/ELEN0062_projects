"""
University of Liege
ELEN0062 - Introduction to machine learning
Project 1 - Classification algorithms
"""
#! /usr/bin/env python
# -*- coding: utf-8 -*-

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
from matplotlib import pyplot as plt

from data import make_dataset
from plot import plot_boundary

# (Question 2): k-Nearest Neighbors

from sklearn.neighbors import KNeighborsClassifier

def fit_estimator(n_points, neighbor_value, dataset):
    """Fit a k neighbors classifier model using the training set
    (X, y).

    Parameters
    ----------
    n_points : int >0
        The number of points generate in the dataset
        
    neighbor_value : int
        Number of neighbors

    dataset : (X, y)
        X : array of shape [n_points, 2]
            The feature matrix of the dataset
        y : array of shape [n_points]
            The labels of the dataset

    Returns
    -------
    neigh : KNeighborsClassifier
        Fitted estimator.
    score : float
        Mean accuracy of self.predict(X) wrt. the labels of the test set,
        where X is the test set.
    X : array of shape [TS_size, 2]
        The feature matrix of the testing part of the dataset
    y : array of shape [TS_size]
        The labels of the testing part of the dataset
    """
    X = dataset[0]
    y = dataset[1]

    LS_size = (int) (n_points/5) * 4
    TS_size = n_points - LS_size
    
    X_LS = X[:LS_size]
    X_TS = X[-TS_size:]
    y_LS = y[:LS_size]
    y_TS = y[-TS_size:]

    neigh = KNeighborsClassifier(n_neighbors=neighbor_value)
    neigh.fit(X_LS, y_LS)
    score = neigh.score(X_TS, y_TS)

    return neigh, score, X_TS, y_TS

def get_results(n_points, scores_dict, learning_dataset, K):
    """Get the accuracy score and plot the boundary and the testing set
    in case of generation 0.

    Parameters
    ----------
    n_points : int >0
        The number of points generate in the dataset
        
    scores_dict: dict
        The dictionary that will store the accuracy score of the different depth

    learning_dataset : (X, y)
        X : array of shape [n_points, 2]
            The feature matrix of the dataset
        y : array of shape [n_points]
            The labels of the dataset

    K : int
        Number of neighbors
    """
    neigh, score, X_TS, y_TS = fit_estimator(n_points, K, learning_dataset)
    scores_dict[K].append(score)
    file_name = "knn_" + str(K)
    if generation == 0:
        plot_boundary(file_name, neigh, X_TS, y_TS)

if __name__ == "__main__":
    n_points = 1500
    num_generations = 5
    scores_dict = {1: [], 5: [], 25: [], 125: [], 625: [], 1200: []}

    for generation in range(num_generations):
        learning_dataset = make_dataset(n_points, (generation + 1)*16)

        get_results(n_points, scores_dict, learning_dataset, 1)
        get_results(n_points, scores_dict, learning_dataset, 5)
        get_results(n_points, scores_dict, learning_dataset, 25)
        get_results(n_points, scores_dict, learning_dataset, 125)
        get_results(n_points, scores_dict, learning_dataset, 625)
        get_results(n_points, scores_dict, learning_dataset, 1200)

    print("{:<10} {:<20} {:<20}".format("K", "Average Accuracy", "Standard Deviation"))
    for neighbor_value, scores in scores_dict.items():
        avg_accuracy = np.mean(scores)
        std_deviation = np.std(scores)
        print("{:<10} {:<20f} {:<20f}".format(neighbor_value, avg_accuracy, std_deviation))
