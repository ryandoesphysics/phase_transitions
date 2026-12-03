import numpy as np


def analytical_changing_J(J: np.ndarray) -> np.ndarray:
    z = np.exp(-2 * J)
    m_s = -((1 + z**2) ** 0.25) * (1 - 6 * z**2 + z**4) ** 0.125 / np.sqrt(1 - z**2)
    return m_s

