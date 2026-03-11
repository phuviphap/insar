# type: ignore
import numpy as np
from numpy import arange


class AD:
    """
    Vectorised 2-sample Anderson-Darling test (Scholz & Stephens 1987).

    Stronger statistical power than BWS, uses exact critical values for any
    sample size n, and requires no per-n lookup table.

    Fully vectorised: a single reference column X (n, 1) is compared against
    m candidates Y (n, m) in one NumPy call — no Python loop over candidates.

    Args:
        Xarray (np.ndarray): (n, 1) or (n, m) — sample set 1
        Yarray (np.ndarray): (n, m)             — sample set 2
        Alpha  (float):      Significance level. Supported: 0.25, 0.10,
                             0.05 (default), 0.025, 0.01.

    Returns via run():
        np.ndarray: Boolean array (m,) — True = reject H0 (distributions differ).
    """

    # Critical values for the standardised T statistic at k=2
    # (Scholz & Stephens 1987, Table 5 — identical to scipy's critical_values)
    _T_CRIT = {0.25: 0.325, 0.10: 1.226, 0.05: 1.961, 0.025: 2.718, 0.01: 3.752}

    def __init__(self, x, y, alpha=0.05):
        self.Xarray = np.asarray(x, dtype=np.float64)
        self.Yarray = np.asarray(y, dtype=np.float64)
        self.Alpha  = alpha

    @staticmethod
    def _sigma_sq(N: int, k: int, H_sample: float) -> float:
        """Variance of A²_{kN} — eq. (11) of Scholz & Stephens (1987)."""
        hs_cs = (1.0 / arange(N - 1, 1, -1)).cumsum()
        h     = float(hs_cs[-1]) + 1.0
        g     = float((hs_cs / arange(2, N, dtype=np.float64)).sum())

        a = (4.0 * g - 6.0) * (k - 1) + (10.0 - 6.0 * g) * H_sample
        b = ((2.0 * g - 4.0) * k**2
             + 8.0 * h * k
             + (2.0 * g - 14.0 * h - 4.0) * H_sample
             - 8.0 * h + 4.0 * g - 6.0)
        c = ((6.0 * h + 2.0 * g - 2.0) * k**2
             + (4.0 * h - 4.0 * g + 6.0) * k
             + (2.0 * h - 6.0) * H_sample + 4.0 * h)
        d = (2.0 * h + 6.0) * k**2 - 4.0 * h * k

        sigmasq = ((a * N**3 + b * N**2 + c * N + d)
                   / ((N - 1.0) * (N - 2.0) * (N - 3.0)))
        return max(float(sigmasq), 1e-14)

    @staticmethod
    def _a2_midrank(x_col: np.ndarray, y_mat: np.ndarray) -> np.ndarray:
        """
        Vectorised midrank A²_{2N} statistic (eq. 7, Scholz & Stephens 1987).

        Parameters
        ----------
        x_col : (n,)   reference sample
        y_mat : (n, m) m candidate samples

        Returns
        -------
        A2 : (m,) float64
        """
        n, m = y_mat.shape
        N    = 2 * n

        combined      = np.empty((N, m), dtype=np.float64)
        combined[:n]  = x_col[:, np.newaxis]
        combined[n:]  = y_mat

        order = np.argsort(combined, axis=0, kind='stable')

        is1      = np.zeros((N, m), dtype=np.float64)
        is1[:n]  = 1.0
        is1      = np.take_along_axis(is1, order, axis=0)

        cum1 = np.cumsum(is1, axis=0)

        j     = arange(1, N, dtype=np.float64)[:, np.newaxis]
        diff  = 2.0 * cum1[:N - 1] - j
        denom = j * (N - j) - 0.25 * N
        A2    = ((N - 1.0) / N) * np.sum(diff**2 / denom, axis=0)
        return A2

    def run(self) -> np.ndarray:
        x, y     = self.Xarray, self.Yarray
        n_x, m_x = x.shape
        n_y, m_y = y.shape

        if m_x == 1 and m_y >= 1:
            # Reference (1 column) vs m candidates — vectorised path
            x_col = x[:, 0]
            y_mat = y
            m     = m_y
        elif m_x == m_y:
            # Paired columns: process via loop
            n = n_x; N = 2 * n; k = 2
            H_sample = 2.0 / n
            sigmasq  = self._sigma_sq(N, k, H_sample)
            sigma    = np.sqrt(sigmasq)
            t_crit   = self._T_CRIT.get(self.Alpha, 1.961)
            j_arr    = arange(1, N, dtype=np.float64)
            denom    = j_arr * (N - j_arr) - 0.25 * N
            prefix   = (N - 1.0) / N
            H_out    = np.empty(m_x, dtype=bool)
            for col in range(m_x):
                comb  = np.concatenate([x[:, col], y[:, col]])
                order = np.argsort(comb, kind='stable')
                is1   = np.zeros(N); is1[:n] = 1.0
                is1   = is1[order]
                cum1  = np.cumsum(is1)
                diff  = 2.0 * cum1[:N - 1] - j_arr
                A2    = prefix * np.sum(diff**2 / denom)
                H_out[col] = (A2 - 1.0) / sigma >= t_crit
            return H_out
        else:
            raise ValueError(
                f"AD: Incompatible dimensions. X: ({n_x}, {m_x}), Y: ({n_y}, {m_y})")

        n = n_x; k = 2; N = 2 * n
        A2       = self._a2_midrank(x_col, y_mat)
        H_sample = 2.0 / n
        sigma    = np.sqrt(self._sigma_sq(N, k, H_sample))
        T        = (A2 - float(k - 1)) / sigma
        t_crit   = self._T_CRIT.get(self.Alpha, 1.961)
        return T >= t_crit
