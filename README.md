# Iris Flower Classification using Custom KNN

## Description

This project implements a classification model for the Iris Flower Dataset using a custom K-Nearest Neighbors (KNN) algorithm developed from scratch in Python.

Instead of using the built-in KNN classifier from Scikit-Learn, the project manually implements the KNN algorithm using Euclidean Distance and Majority Voting. Scikit-Learn is only used for dataset loading, preprocessing, train-test splitting, and evaluation metrics.

The model classifies iris flowers into three species:

- Setosa
- Versicolor
- Virginica

## Features

- Custom KNN implementation
- Euclidean Distance calculation
- Majority Voting classification
- Feature Scaling using StandardScaler
- Train-Test Split
- Accuracy Evaluation
- Confusion Matrix
- Classification Report
- F1 Score Calculation

## Technologies Used

- Python
- NumPy
- Scikit-Learn

## How to Run

Install the required libraries:

```bash
pip install numpy scikit-learn
```

Run the program:

```bash
python iris_classifier.py
```

## Output

The program displays:

- Dataset Information
- Accuracy Score
- Confusion Matrix
- Classification Report
- Weighted F1 Score

## Project Objective

The objective of this project is to understand how classification algorithms work internally by implementing the K-Nearest Neighbors algorithm from scratch and evaluating its performance on the Iris dataset.