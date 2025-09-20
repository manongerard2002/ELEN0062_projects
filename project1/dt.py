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

# (Question 1): Decision Trees

from sklearn.tree import DecisionTreeClassifier

def fit_estimator(n_points, depth, dataset):
    """Fit a decision tree classifier model using the training set
    (X, y).

    Parameters
    ----------
    n_points : int >0
        The number of points generate in the dataset
        
    depth : int, default=None
        The maximum depth of the tree. If None, then nodes are expanded until
        all leaves are pure or until all leaves contain less than
        min_samples_split samples.

    dataset : (X, y)
        X : array of shape [n_points, 2]
            The feature matrix of the dataset
        y : array of shape [n_points]
            The labels of the dataset

    Returns
    -------
    clf : DecisionTreeClassifier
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

    # Decision tree model
    clf = DecisionTreeClassifier(max_depth=depth, random_state=0)
    clf = clf.fit(X_LS, y_LS)
    score = clf.score(X_TS, y_TS)

    return clf, score, X_TS, y_TS

def get_results(n_points, scores_dict, learning_dataset, depth):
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

    depth : int, default=None
        The maximum depth of the tree. If None, then nodes are expanded until
        all leaves are pure or until all leaves contain less than
        min_samples_split samples.
    """
    clf, score, X_TS, y_TS = fit_estimator(n_points, depth, learning_dataset)
    scores_dict[depth].append(score)
    file_name = "max_depth" + str(depth)
    if generation == 0:
        plot_boundary(file_name, clf, X_TS, y_TS)

if __name__ == "__main__":
    n_points = 1500
    num_generations = 5
    scores_dict = {1: [], 2: [], 4: [], 8: [], None: []}

    for generation in range(num_generations):
        learning_dataset = make_dataset(n_points, (generation+16)*16)

        get_results(n_points, scores_dict, learning_dataset, 1)
        get_results(n_points, scores_dict, learning_dataset, 2)
        get_results(n_points, scores_dict, learning_dataset, 4)
        get_results(n_points, scores_dict, learning_dataset, 8)
        get_results(n_points, scores_dict, learning_dataset, None)

    # Show results    
    print("{:<10} {:<20} {:<20}".format("max_depth", "Average Accuracy", "Standard Deviation"))
    for max_depth, scores in scores_dict.items():
        avg_accuracy = np.mean(scores)
        std_deviation = np.std(scores)
        print("{:<10} {:<20f} {:<20f}".format(str(max_depth), avg_accuracy, std_deviation))
