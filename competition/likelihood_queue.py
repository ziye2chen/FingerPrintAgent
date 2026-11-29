"""Rank passages for the two expensive GLM scorers using their potential to change a decision."""
import numpy as np


def queue_order(log_probability, labels, alpha):
    """Interpolate GLM probability mass and the value of perfectly distinguishing both GLMs."""
    glm = np.array([labels.index("glm-5.3"), labels.index("glm-5.3-flash")])
    p = np.exp(log_probability)
    mass = p[:, glm].sum(1)
    if alpha == 0:
        return np.argsort(-mass, kind="stable")
    other = np.ones(len(labels), dtype=bool)
    other[glm] = False
    # With perfect evidence on the two GLMs, the best non-GLM class retains its probability.
    gain = mass + p[:, other].max(1) - p.max(1)
    score = (1 - alpha) * np.log(np.maximum(mass, 1e-15)) + alpha * np.log(np.maximum(gain, 1e-15))
    return np.argsort(-score, kind="stable")
