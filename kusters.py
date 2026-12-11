"""Collision efficiencies for the Kusters aggregation kernel."""

import numpy as np


class Kusters():
    """Evaluate colloidal and permeability-induced collision efficiencies.

    Pairwise methods expect a scalar larger diameter d1 and a scalar or
    one-dimensional array d2, with d0 <= d2 <= d1. Diameters are in metres.
    """
    # Permeability-induced collision efficiency data based on:
    # Adler (1981), Heterocoagulation in Shear Flow.
    # https://doi.org/10.1016/0021-9797(81)90015-1
    # Kaminski et al. (2011), Motion and Collisions of Two Small Spherical
    # Particles in a Shear Flow. https://doi.org/10.1134/S0040579511010040
    # Rows: [alpha, rho(lambda=0), ..., rho(lambda=1)], where
    # rho = (rH1 + rH2)/(r1 + r2) and lambda = rH2/rH1.
    # Reverse rows to obtain increasing rho for interpolation.
    LAMBDA = np.array([0, 0.1, 0.2, 0.5, 1.0])
    ALPHA_P = np.array([[0, 1, 1, 1, 1, 1],
        [0, 0.8651, 0.94281, 0.97925, 0.9999, 0.99999],
        [0.01, 0.8526, 0.9289, 0.97738, 0.9995, 0.9999],
        [0.03, 0.8385, 0.91247, 0.96976, 0.9992, 0.9995],
        [0.05, 0.82614, 0.90075, 0.96123, 0.99778, 0.999],
        [0.1, 0.80013, 0.8745, 0.93941, 0.99271, 0.998],
        [0.15, 0.77603, 0.85097, 0.91899, 0.9842, 0.99604],
        [0.2, 0.7528, 0.8283, 0.89789, 0.97312, 0.98835],
        [0.25, 0.73082, 0.80669, 0.87695, 0.95995, 0.97909],
        [0.3, 0.70865, 0.78491, 0.85546, 0.94507, 0.96932],
        [0.35, 0.68725, 0.76263, 0.83301, 0.92819, 0.95789],
        [0.4, 0.66526, 0.73902, 0.80906, 0.90916, 0.94441],
        [0.45, 0.64219, 0.71445, 0.78369, 0.88786, 0.92817],
        [0.5, 0.61827, 0.68866, 0.75692, 0.86361, 0.90956],
        [0.55, 0.59359, 0.66154, 0.72948, 0.83648, 0.88843],
        [0.6, 0.56656, 0.63307, 0.70066, 0.80514, 0.86225],
        [0.65, 0.5388, 0.60256, 0.66837, 0.76866, 0.82858],
        [0.7, 0.50763, 0.56829, 0.63271, 0.72411, 0.78664],
        [0.75, 0.4793, 0.53613, 0.59472, 0.67639, 0.74137],
        [0.8, 0.45171, 0.50841, 0.55688, 0.63363, 0.69609],
        [0.85, 0.42598, 0.48139, 0.515, 0.58553, 0.64641],
        [0.9, 0.39762, 0.44631, 0.47, 0.525, 0.59755],
        [0.95, 0.3765, 0.40569, 0.42, 0.44, 0.52529],
        [0.98, 0.33931, 0.34579, 0.37, 0.38, 0.49434],
        [0.99, 0.30071, 0.31389, 0.32, 0.3, 0.46],
        [1, 0.25, 0.2755, 0.24, 0.25, 0.41852],
        [1, 0, 0, 0, 0, 0]])[::-1, :]

    # Colloidal collision-efficiency coefficients based on Han and Lawler
    # (1992), The (Relative) Insignificance of G in Flocculation, Table 4.
    # https://doi.org/10.1002/j.1551-8833.1992.tb05869.x
    # The supplied table includes an extension to log10(HA) = -14.
    # Rows: [log10(HA), a, b, c, d], for a cubic in the diameter ratio.
    # Reverse rows to obtain increasing log10(HA) for interpolation.
    ALPHA_C = np.array([[1, -1.128, 2.498, -2.042, 0.671],
                        [0, -1.228, 2.498, -2.042, 0.671],
                        [-1, -1.482, 3.189, -3.468, 1.581],
                        [-2, -1.704, 3.116, -2.881, 1.121],
                        [-3, -2.523, 5.55, -6.098, 2.553],
                        [-4, -3.723, 10.039, -12.569, 5.557],
                        [-5, -5.775, 18.267, -24.344, 10.992],
                        [-6, -7.037, 20.829, -25.589, 10.755],
                        [-7, -8.733, 25.663, -30.703, 12.555],
                        [-8, -9.955, 26.97, -29.34, 10.92],
                        [-9, -11.15, 28.18, -28.39, 9.763],
                        [-10, -12.27, 28.85, -26.96, 8.570],
                        [-11, -13.24, 28.42, -23.77, 6.591],
                        [-12, -14.09, 26.92, -18.86, 3.818],
                        [-13, -14.81, 24.35, -12.23, 0.2518],
                        [-14, -15.39, 20.72, -3.871, -4.108]])[::-1, :]

    def __init__(self, Df=2.4, G=10.0, d0=1e-6, mu=1.0e-3, alphaMax=1.0, A=3.5e-21):
        """Initialize the collision-efficiency model.

        Df : fractal dimension (dimensionless).
        G : mean shear rate (s^-1).
        d0 : primary particle diameter (m).
        mu : liquid dynamic viscosity (Pa s).
        alphaMax : upper limit of combined collision efficiency.
        A : Hamaker constant (J).
        K01 is initialized to 0.10 (dimensionless).
        """
        self.Df = Df
        self.G = G
        self.d0 = d0
        self.mu = mu
        self.A = A
        self.K01 = 0.10
        self.alphaMax = alphaMax

    def getRHrel(self, ksi):
        """Return the dimensionless hydrodynamic radius rH/r.

        ksi is the scalar ratio r/sqrt(kappa). The original polynomial
        is used below ksi = 20 and the analytical expression otherwise.
        No smoothing is applied at the branch transition.
        """
        return (-1.620797e-5 * ksi ** 4 + 9.718108e-4 * ksi ** 3 - 2.172123e-2 * ksi ** 2 + 0.2241497 * ksi - 0.02908472) if ksi < 20 else (1 - np.tanh(ksi) / ksi) / (1 + 3 / 2 / ksi ** 2 - 3 / 2 * np.tanh(ksi) / ksi ** 3)

    def getKappa(self, phi, d0):
        """Return aggregate permeability (m^2).

        phi is the internal solid volume fraction (0 < phi <= 1),
        and d0 is the primary particle diameter (m). phi may be an array.
        """
        return (3 - 4.5 * phi ** 0.3333 + 4.5 * phi ** 1.667 - 3 * phi ** 2) / (9 * phi * (3 + 2 * phi ** 1.667)) * d0 ** 2


    def toNumpy(self, x):
        """Convert a scalar or list to an array, or copy a NumPy array.

        Scalar inputs are wrapped in a one-element array.
        """
        if type(x) != np.ndarray:
            if type(x) == list:
                X = np.array(x)
            else:
                X = np.array([x])
        else:
            X = x.copy()
        return X

    def getAlphaC(self, d1, d2, G=None, mu=None, A=None):
        """Return colloidal collision efficiencies as a NumPy array.

        d1 is the larger diameter (m); d2 contains smaller diameters (m).
        G (s^-1), mu (Pa s), and A (J) override instance defaults if given.
        The correlation accounts for van der Waals attraction and uses
        a cubic polynomial in d2/d1 with interpolation in log10(HA).
        """
        G = self.G if G is None else G
        mu = self.mu if mu is None else mu
        A = self.A if A is None else A
        D2 = self.toNumpy(d2)

        # Geometric diameter ratio and dimensionless attraction parameter.
        Lambda = D2 / d1
        lHA = np.log10(A / (18 * 3.141592 * mu * G * d1**3))
        # Apply the prescribed limits outside the tabulated range.
        if lHA < self.ALPHA_C[0, 0]:
            return np.zeros_like(Lambda)
        if lHA > self.ALPHA_C[-1, 0]:
            return np.ones_like(Lambda)
        # Evaluate the cubic at each tabulated HA, then interpolate.
        powers = np.vstack([np.ones_like(Lambda), Lambda, Lambda ** 2, Lambda **3])
        F = self.ALPHA_C[:, 1:] @ powers
        F = np.array([
            np.interp(lHA, self.ALPHA_C[:, 0], F[:, i])
            for i in range(len(Lambda))
        ])
        Alpha = 8 / (1 + Lambda)**3 * np.power(10, F)
        return Alpha

    def getAlphaP(self, d1, d2, d0=None, Df=None):
        """Return permeability-induced collision efficiencies as an array.

        d1 and d2 are ordered aggregate diameters (m). Optional d0 (m)
        and Df override instance defaults. The lookup uses the relative
        sum and ratio of hydrodynamic radii. Pore-size attenuation is
        applied separately in getAlpha().
        """
        d0 = self.d0 if d0 is None else d0
        Df = self.Df if Df is None else Df
        D2 = self.toNumpy(d2)

        # Internal solid fraction from the fractal mass-size relation.
        phi1 = np.clip((d1 / d0)**(Df - 3), 1e-12, 1)
        kappa1 = self.getKappa(phi1, d0)
        if (kappa1)<1e-20:
            return np.zeros_like(D2)
        ksi1 = max(1, d1 / 2 / np.sqrt(kappa1))
        rh1 = self.getRHrel(ksi1) * d1 / 2

        # Calculate the hydrodynamic radii of the smaller particles.
        Phi2 = np.clip((D2 / d0)**(Df - 3), 1e-12, 1)
        Kappa2 = self.getKappa(Phi2, d0)
        # Approximate compact particles with a small positive permeability.
        Kappa2[Phi2 > 0.9999] = 1e-40
        Kappa2[Kappa2 < 1e-40] = 1e-40
        Ksi2 = D2 / 2 / np.sqrt(Kappa2)
        RH2Rel = np.array([self.getRHrel(ksi) for ksi in Ksi2])
        Rh2 = RH2Rel * D2 / 2

        # Hydrodynamic radius ratio and relative sum of radii.
        Lambda = Rh2 / rh1
        Rho = (Rh2 + rh1) * 2 / (D2 + d1)

        # Interpolate first in rho for each tabulated lambda, then in lambda.
        Alpha = []
        for i in range(len(Lambda)):
            alphaInt = np.array([
                np.interp(Rho[i], self.ALPHA_P[:, j + 1], self.ALPHA_P[:, 0])
                for j in range(len(self.LAMBDA))
            ])
            alpha = np.interp(Lambda[i], self.LAMBDA, alphaInt)
            Alpha.append(alpha)
        return np.asarray(Alpha)

    def getAlpha(self, d1, d2, Df=None, G=None, alphaMax=None, d0=None, mu=None, A=None, K01=None):
        """Return combined collision efficiencies as a NumPy array.

        d1 is the larger diameter (m); d2 is a scalar or 1-D array (m).
        Df, G (s^-1), alphaMax, d0 (m), mu (Pa s), A (J), and K01
        override instance defaults when supplied. K01 is the ratio
        d2/sqrt(kappa1) at which the permeability contribution is
        attenuated to approximately 10% of its unattenuated value.
        The combined efficiency is clipped to [0, alphaMax].
        """
        Df = self.Df if Df is None else Df
        d0 = self.d0 if d0 is None else d0
        alphaMax = self.alphaMax if alphaMax is None else alphaMax
        K01 = self.K01 if K01 is None else K01
        D2 = self.toNumpy(d2)

        # Colloidal contribution for impermeable particles in shear flow.
        Alpha_C = self.getAlphaC(d1, D2, G=G, mu=mu, A=A)

        # Internal solid fraction from the fractal mass-size relation.
        phi1 = np.clip((d1 / d0)**(Df - 3), 1e-12, 1)
        kappa1 = self.getKappa(phi1, d0)
        if kappa1 < 1e-20:
            # Negligible permeability: retain only the colloidal contribution.
            return np.clip(Alpha_C, 0.0, alphaMax)

        # Additional contribution due to aggregate permeability.
        Alpha_P = self.getAlphaP(d1, D2, d0, Df)

        # Attenuate the permeability contribution for small collision partners.
        # At d2/sqrt(kappa1) = K01, the multiplier is approximately 0.1.
        Kexp = 2.302 * K01
        delta = np.sqrt(kappa1)
        Alpha_P *= np.exp(-Kexp * delta / D2)

        Alpha = Alpha_C + Alpha_P

        return np.clip(Alpha, 0.0, alphaMax)
