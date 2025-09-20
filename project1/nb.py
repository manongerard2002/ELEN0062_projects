"""
University of Liege
ELEN0062 - Introduction to machine learning
Project 1 - Classification algorithms
"""
#! /usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
from matplotlib import pyplot as plt

from sklearn.base import BaseEstimator
from sklearn.base import ClassifierMixin

from data import make_dataset
from plot import plot_boundary

# (Question 3): Naive Bayes Classifier

class NaiveBayesClassifier(BaseEstimator, ClassifierMixin):
    yPriorProbability = None # yPriorProbability[y] = P(y)
    muY        = None        # muY[y][i] = E(X_i|y)
    sigmaYsqr  = None        # self.sigmaYsqr[y][i] = Var(X_i| y)
    classes_   = None
    
    def __conditionnalProbability(self, mu, sigmasqr, input):
        """
        Parameters
        ----------
        mu : mean

        sigmasqr : variance

        input: real value

        Returns
        -------
        phi(input; mu, sigmasqr): the value of the PDF of the normal distribution with mean as the mean and sigmasqr
                                  as the variance
        """ 
        return (1/np.sqrt(2*np.pi*sigmasqr)) * np.exp((input - mu)**2 / (-2*sigmasqr))

    def fit(self, X, y):
        """Fit a naive bayes classifier model using the training set
        (X, y).

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The training input samples.

        y : array-like, shape = [n_samples]
            The target values.

        Returns
        -------
        self : object
            Returns self.
        """
        # Input validation
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2 dimensional")

        y = np.asarray(y)
        if y.shape[0] != X.shape[0]:
            raise ValueError("The number of samples differs between X and y")

        nbSamples  = X.shape[0]
        nbFeatures = X.shape[1] 
        
        if nbSamples == 0:
            raise ValueError("The number of samples is equal to 0")
        
        if nbFeatures == 0:
            raise ValueError("The number of features is equal to 0")

        # Counting each different class
        unique, counts = np.unique(y, return_counts=True)
        self.classes_ = sorted(unique)
        # Dividing each counts by the number of samples to get a estimation of P(y)
        prob = counts / nbSamples
        # Storing these probabilities in a dictionnary
        self.yPriorProbability = dict(zip(unique, prob))
        
        # Dictionnaries containing means and variances
        self.muY = dict()
        self.sigmaYsqr = dict()
        for output in unique:
            self.muY[output]   = np.zeros_like(X[0])
            self.sigmaYsqr[output] = np.zeros_like(X[0])
        # We compute simultaneously the sum of each features and the sum of the square of each features
        # conditioned on the value of the sample output
        for index, _ in enumerate(X):
            self.muY[y[index]] += X[index]
            self.sigmaYsqr[y[index]] += X[index]**2
            
        for index, output in enumerate(unique):
            # The sample mean is equal to the sum of the features divided by the number of samples having the same output.
            self.muY[output] /= counts[index]
            # The sample variance is equal to the sample mean of the square of the features, minus the sample mean squared
            self.sigmaYsqr[output] /= counts[index]
            self.sigmaYsqr[output] -= self.muY[output]**2
        
        return self

    def predict(self, X):
        """Predict class for X.

        Parameters
        ----------
        X : array-like of shape = [n_samples, n_features]
            The input samples.

        Returns
        -------
        y : array of shape = [n_samples]
            The predicted classes, or the predict values.
        """

        result = np.empty(shape=X.shape[0])
        
        for index, _ in enumerate(X):
            maxProb   = 0
            outputMax = None
            # Using the formula given in the project statement
            for _, (output, probOutput)  in enumerate(self.yPriorProbability.items()):
                probValue = probOutput
                for nthFeature, featureValue in enumerate(X[index]):
                    probValue *= self.__conditionnalProbability(self.muY[output][nthFeature], self.sigmaYsqr[output][nthFeature], featureValue)
                
                # Implementing argmax
                if maxProb < probValue:
                    maxProb = probValue
                    outputMax = output
            
            result[index] = outputMax
        
        return result

    def predict_proba(self, X):
        """Return probability estimates for the test data X.

        Parameters
        ----------
        X : array-like of shape = [n_samples, n_features]
            The input samples.

        Returns
        -------
        p : array of shape = [n_samples, n_classes]
            The class probabilities of the input samples. Classes are ordered
            by lexicographic order.
        """

        result = np.empty((X.shape[0], len(self.yPriorProbability)))
        
        # Do the computation explained in the report
        for sampleIndex, _ in enumerate(X):
            for outputIndex, output in enumerate(self.classes_):
                probValue = self.yPriorProbability[output]
                for nthFeature, featureValue in enumerate(X[sampleIndex]):
                    probValue *= self.__conditionnalProbability(self.muY[output][nthFeature], self.sigmaYsqr[output][nthFeature], featureValue)
                result[sampleIndex][outputIndex] = probValue
        
        # Normalizing
        for index, _ in enumerate(result):
            result[index] /= np.sum(result[index])
        return result

    def predict_log_proba(self, X):
        """
        Predict logarithm of probability estimates.

        The returned estimates for all classes are ordered by the
        label of classes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Vector to be scored, where `n_samples` is the number of samples and
            `n_features` is the number of features.

        Returns
        -------
        T : array-like of shape (n_samples, n_classes)
            Returns the log-probability of the sample for each class in the
            model, where classes are ordered as they are in ``self.classes_``.
        """

        return np.log(self.predict_proba(X))
    
    def accuracy(self, X, y):
        """_summary_

        Args:
            X : Samples
            y : Corresponding output

        Raises:
            ValueError: X.shape[0] != y.shape[0]

        Returns:
            CorrectPrediction / sampleSize 
        """
        if y.shape[0] != X.shape[0]:
            raise ValueError("The number of samples differs between X and y")
        
        correctPrediction = 0
        
        prediction = self.predict(X)
        for index, _ in enumerate(prediction):
            if prediction[index] == y[index]:
                correctPrediction += 1
        
        return correctPrediction / X.shape[0]

if __name__ == "__main__":
    nb = NaiveBayesClassifier()
    X, y = make_dataset(1500, 0)
    nb.fit(X[0:1200], y[0:1200])
    
    plot_boundary("5NB", nb, X[1200:1500], y[1200:1500])
    
    nbGenerations = 5
    Accuracies = []
    for i in range(nbGenerations):
        Xtemp, ytemp = make_dataset(1500, (i+15)*15)
        nbtemp = NaiveBayesClassifier().fit(Xtemp[0:1200], ytemp[0:1200])
        accuracytemp = nbtemp.accuracy(Xtemp[1200:1500], ytemp[1200:1500])
        Accuracies.append(accuracytemp)

    print(Accuracies)
    print("Average:")
    print(np.mean(Accuracies))
    print("Standard deviation:")
    print(np.std(Accuracies))