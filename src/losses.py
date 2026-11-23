"""Loss/Cost functions and their derivatives for the MLP library"""


import numpy as np

_PROBABILITY_EPSILON = 1e-15


def _as_matching_arrays(y_true, y_predicted):
    y_true = np.asarray(y_true, dtype=float)
    y_predicted = np.asarray(y_predicted, dtype=float)

    if y_true.shape != y_predicted.shape:
        raise ValueError("Targets and predictions must have the same shape.")

    return y_true, y_predicted


def mean_squared_error(y_true, y_predicted):
    """Return the mean of the squared differences between targets and predictions.

    Raise ValueError if the inputs have different shapes.
    """

    y_true, y_predicted = _as_matching_arrays(y_true, y_predicted)

    return np.mean(np.square(y_true - y_predicted))


def mean_squared_error_derivative(y_true, y_predicted):
    """Return the mean squared error gradient with respect to predictions."""

    y_true, y_predicted = _as_matching_arrays(y_true, y_predicted)

    return 2.0 * (y_predicted - y_true) / y_true.size


def binary_cross_entropy(y_true, y_predicted):
    """Return the mean binary cross-entropy (BCE) for class probabilities.

    Raise ValueError if the inputs have different shapes.
    """

    y_true, y_predicted = _as_matching_arrays(y_true, y_predicted)
    y_predicted = np.clip(y_predicted, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON)

    return -np.mean(y_true * np.log(y_predicted) + (1.0 - y_true) * np.log(1.0 - y_predicted))


def binary_cross_entropy_derivative(y_true, y_predicted):
    """Return the mean BCE gradient evaluated at clipped probabilities."""

    y_true, y_predicted = _as_matching_arrays(y_true, y_predicted)
    y_predicted = np.clip(y_predicted, _PROBABILITY_EPSILON, 1.0 - _PROBABILITY_EPSILON)

    return (y_predicted - y_true) / (y_predicted * (1.0 - y_predicted)) / y_true.size


def categorical_cross_entropy(y_true, y_predicted):
    """Return the mean categorical cross-entropy (CCE) for multi-class probabilities."""

    y_true, y_predicted = _as_matching_arrays(y_true, y_predicted)
    y_predicted = np.clip(y_predicted, _PROBABILITY_EPSILON, 1.0)

    return -np.mean(np.sum(y_true * np.log(y_predicted), axis=1))


def categorical_cross_entropy_derivative(y_true, y_predicted):
    """Return the mean CCE gradient with respect to probabilities."""

    y_true, y_predicted = _as_matching_arrays(y_true, y_predicted)
    y_predicted = np.clip(y_predicted, _PROBABILITY_EPSILON, 1.0)

    m = y_true.shape[0]

    return -y_true / (y_predicted * m)


LOSS_FUNCTIONS = {
    "mse": (mean_squared_error, mean_squared_error_derivative),
    "bce": (binary_cross_entropy, binary_cross_entropy_derivative),
    "cce": (categorical_cross_entropy, categorical_cross_entropy_derivative),
}
