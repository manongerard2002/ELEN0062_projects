"""
University of Liege
ELEN0062 - Introduction to machine learning
Project 1 - Classification algorithms
"""
#! /usr/bin/env python
# -*- coding: utf-8 -*-
import time

import warnings

from sklearn.naive_bayes import GaussianNB
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
from matplotlib import pyplot as plt

from data import make_dataset
from plot import plot_boundary

# (Question 4): Methods Comparison

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score

def get_best_depth(X_LS, y_LS, param_grid):
    """Return the best depth for the decision tree classifier model using
    the training set (X, y).

    Parameters
    ----------
    X_LS : array of shape [n_points, 2]
        The feature matrix of the training dataset
    y_LS : array of shape [n_points]
        The labels of the training dataset
        
    param_grid : dict or list of dictionaries
        Dictionary with the possible depths

    Returns
    -------
    grid_search.best_params_['max_depth'] : int
        Best depth
    """
    dtree = DecisionTreeClassifier(random_state=100)
    grid_search = GridSearchCV(dtree, param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_LS, y_LS)

    return grid_search.best_params_['max_depth']

def get_best_n_neighbors(X_LS, y_LS, param_grid):
    """Return the best neighbors for the k neighbors classifier model using
    the training set (X, y).

    Parameters
    ----------
    X_LS : array of shape [n_points, 2]
        The feature matrix of the training dataset
    y_LS : array of shape [n_points]
        The labels of the training dataset
        
    param_grid : dict or list of dictionaries
        Dictionary with the possible number of neighbors

    Returns
    -------
    grid_search.best_params_['n_neighbors'] : int
        Best number of neighbors
    """
    knn = KNeighborsClassifier()
    grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_LS, y_LS)

    return grid_search.best_params_['n_neighbors']

if __name__ == "__main__":
    n_points = 1500
    num_generations = 5
    dtree_accuracies = []
    dtree_fitting_time = []
    dtree_prediction_time = []
    knn_accuracies = []
    knn_fitting_time = []
    knn_prediction_time = []
    gnb_accuracies = []
    gnb_fitting_time = []
    gnb_prediction_time = []
    

    print("{:<10} {:<20} {:<20}".format("Generation", "Best max_depth", "Best n_neighbors"))
    for generation in range(num_generations):
        learning_dataset = make_dataset(n_points, (generation+15)*15)

        X = learning_dataset[0]
        y = learning_dataset[1]

        LS_size = (int) (n_points/5) * 4
        TS_size = n_points - LS_size
        
        X_LS = X[:LS_size]
        X_TS = X[-TS_size:]
        y_LS = y[:LS_size]
        y_TS = y[-TS_size:]
        param_grid_depth = {'max_depth': np.arange(1, 9)}
        best_depth = get_best_depth(X_LS, y_LS, param_grid_depth)
        param_grid_neighbors = {'n_neighbors': np.arange(1,101)}
        best_n_neighbors = get_best_n_neighbors(X_LS, y_LS, param_grid_neighbors)
        print("{:<10} {:<20} {:<20}".format(generation, best_depth, best_n_neighbors))

        #Decision tree
        dtree = DecisionTreeClassifier(max_depth=best_depth, random_state=0)
        #fitting
        start = time.time()
        dtree.fit(X_LS, y_LS)
        end = time.time()
        dtree_fitting_time.append(end-start)
        #prediction + scoring
        start = time.time()
        score = dtree.score(X_TS, y_TS)
        end = time.time()
        dtree_prediction_time.append(end-start)
        
        dtree_accuracies.append(score)
        
        #KNN
        knn = KNeighborsClassifier(n_neighbors=best_n_neighbors)
        #fitting
        start = time.time()
        knn.fit(X_LS, y_LS)
        end = time.time()
        knn_fitting_time.append(end-start)
        #prediction + scoring
        start = time.time()
        score = knn.score(X_TS, y_TS)
        end = time.time()
        knn_prediction_time.append(end-start)
        
        knn_accuracies.append(score)
        
        #GaussianNB
        gnb = GaussianNB()
        #fitting
        start = time.time()
        gnb.fit(X_LS, y_LS)
        end = time.time()
        gnb_fitting_time.append(end-start)
        #prediction + scoring
        start = time.time()
        score = gnb.score(X_TS, y_TS)
        end = time.time()
        gnb_prediction_time.append(end-start)
        
        gnb_accuracies.append(score)

    avg_accuracy_dtree = np.mean(dtree_accuracies)
    std_deviation_dtree = np.std(dtree_accuracies)
    avg_fitting_time_dtree = np.mean(dtree_fitting_time)
    avg_prediction_time_dtree = np.mean(dtree_prediction_time)
    
    print("{:<25} {:<20} {:<20} {:<20} {:<20}".format("method", "Average Accuracy", "Standard Deviation", "Fitting time", "Prediction time"))
          
    print("{:<25} {:<20f} {:<20f} {:<20f} {:<20f}".format("Decision tree", avg_accuracy_dtree, std_deviation_dtree, avg_fitting_time_dtree, avg_prediction_time_dtree))

    avg_accuracy_knn = np.mean(knn_accuracies)
    std_deviation_knn = np.std(knn_accuracies)
    avg_fitting_time_knn = np.mean(knn_fitting_time)
    avg_prediction_time_knn = np.mean(knn_prediction_time)
    print("{:<25} {:<20f} {:<20f} {:<20f} {:<20f}".format("K-nearest neighbors", avg_accuracy_knn, std_deviation_knn, avg_fitting_time_knn, avg_prediction_time_knn))

    avg_accuracy_gnb = np.mean(gnb_accuracies)
    std_deviation_gnb = np.std(gnb_accuracies)
    avg_fitting_time_gnb = np.mean(gnb_fitting_time)
    avg_prediction_time_gnb = np.mean(gnb_prediction_time)
    print("{:<25} {:<20f} {:<20f} {:<20f} {:<20f}".format("Naive Bayes Classifier", avg_accuracy_gnb, std_deviation_gnb, avg_fitting_time_gnb, avg_prediction_time_gnb))


    