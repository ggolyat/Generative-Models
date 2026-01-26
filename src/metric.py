import numpy as np
import ot

def cal_2_wasserstein_dist(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Calculates the 2-Wasserstein Distance between two point clouds.
    WD = (min_p sum p_ij ||x_i - y_j||^2)^(1/2)
    """
    X = np.atleast_2d(X).astype(float)
    Y = np.atleast_2d(Y).astype(float)

    n = X.shape[0]
    m = Y.shape[0]

    a, b = np.ones((n,)) / n, np.ones((m,)) / m

    M = ot.dist(X, Y, metric='sqeuclidean')

    wd_squared = ot.emd2(a, b, M)

    return np.sqrt(wd_squared)


def cal_energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Calculates the Energy Distance.
    ED(X, Y) = 2*E[||X-Y||] - E[||X-X'||] - E[||Y-Y'||]
    """
    X = np.atleast_2d(X).astype(float)
    Y = np.atleast_2d(Y).astype(float)
    
    n = X.shape[0]
    m = Y.shape[0]

    d_xy = ot.dist(X, Y, metric='euclidean')
    d_xx = ot.dist(X, X, metric='euclidean')
    d_yy = ot.dist(Y, Y, metric='euclidean')

    term_xy = np.sum(d_xy) / (n * m)
    term_xx = np.sum(d_xx) / (n * n)
    term_yy = np.sum(d_yy) / (m * m)

    return 2 * term_xy - term_xx - term_yy