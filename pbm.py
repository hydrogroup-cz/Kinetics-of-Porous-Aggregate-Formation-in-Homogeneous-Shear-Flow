"""Population balance solver for porous aggregate formation in shear flow.

Uses Kusters collision efficiencies, an exponential breakage kernel,
and a geometric solid-mass grid. Requires NumPy, sparse and kusters.
Run this module directly for the three-stage demonstration simulation.
"""

import numpy as np
import sparse
from kusters import Kusters


class pbm():
    """Discrete population balance for aggregation, breakage and restructuring.

    Classes are indexed by increasing solid mass on a geometric grid.
    N contains number concentrations (m^-3), not total particle counts.
    """

    def __init__(self, M=40, G=10, d0=1e-6, Df=3.0, omega=2, sigma=0.5):
        """Initialize the class grid, physical properties and kinetic parameters.

        M : int
            Number of size classes.
        G : float
            Mean shear rate (s^-1), positive.
        d0 : float
            Primary particle diameter (m).
        Df : float
            Default fractal dimension (dimensionless).
        omega : float
            Consecutive class mass ratio, greater than one.
        sigma : float
            First daughter mass fraction, between zero and one.

        Set phi before implicit integration or sizeDist; set Beta_a,
        Beta_alpha, Beta_beta and Gamma as required for the simulation.
        """
        # default values
        self.M = M
        self.d0 = d0
        self.Df = Df
        self.G = G
        self.Alpha = None
        self.Beta = None
        self.Kappa = None
        self.Sigma = None
        # Restructuring rate constant (s^-1) and dimensionless breakage parameters.
        self.Gamma = 0


        self.Beta_a = 1
        self.Beta_alpha = 1
        self.Beta_beta = 1
        self.phi0 = 1  # solid volume fraction within a primary particle
        self.phi = None  # bulk solid volume fraction (m³/m³)
        self.DfMax = 3  # maximum fractal dimension
        self.sigma = sigma  # mass fraction of the first daughter in binary breakage
        self.omega = omega  # ratio of consecutive class masses

        # Liquid properties and interaction constants (SI units).
        self.rhoL = 997.04  # (kg/m3) water, 25C
        self.muL = 0.8905e-3  # (Pa s) water, 25C
        self.A = 3.5e-21 # (J) Hamaker constant, polystyrene
        self.SMALL = 1e-6
        self.VSMALL = 1e-12


        # Solid volumes remain fixed; envelope diameters depend on Df.
        self.V = self.getV()
        self.d = self.getD(Df)

    def getD(self, Df=None):
        """Return class diameters (m) from the fractal mass–size relation.

        Df defaults to self.Df. A scalar or a length-M vector gives a
        classwise result; other one-dimensional arrays give a row per Df.
        The returned array follows the existing NumPy broadcasting rules.
        """
        Df = self.Df if Df is None else Df
        Df = np.asarray(Df)
        if Df.ndim == 1 and Df.shape[0] != self.M:
            return self.d0 * self.omega ** (np.arange(self.M)[None, :] / Df[:, None])
        return self.d0 * self.omega ** (np.arange(self.M) / Df)

    def getV(self):
        """Return the solid material volume (m^3) of each class.

        The geometric grid is independent of fractal dimension.
        """
        return self.phi0 * np.pi / 6 * self.d0 ** 3 * self.omega ** np.arange(self.M)

    def getPhi(self, d=None, Df=None):
        """Return the internal solid volume fraction of aggregates.

        Parameters d (m) and Df default to the stored values. A 1-D Df
        array is broadcast along rows; scalar and 2-D inputs are used directly.
        """
        d = self.d if d is None else d
        Df = self.Df if Df is None else Df
        d = np.asarray(d)
        Df = np.asarray(Df)

        if Df.ndim == 0 or Df.ndim == 2:
            return self.phi0 * (d / self.d0) ** (Df - 3)

        return self.phi0 * (d / self.d0) ** (Df[:, None] - 3)


    def getAlpha(self, G=None, d=None, Df=None):
        """Calculate and store the symmetric aggregation kernel (m^3/s).

        G : float, optional
            Mean shear rate (s^-1).
        d : ndarray, optional
            Class diameters (m), shape (M,).
        Df : float, optional
            Fractal dimension used in the Kusters collision efficiency.

        Omitted arguments use stored values. Returns an (M, M) array.
        """
        # constructs the Alpha matrix
        G = self.G if G is None else G
        d = self.d if d is None else d
        Df = self.Df if Df is None else Df

        # calculate the turbulence length scale and effective velocity gradient
        nu = self.muL / self.rhoL
        etaKol = (nu / G ) ** 0.5  # Kolmogorov length, assumes G = sqrt(P/V/mu)
        rMax = 0.025
        GMax = 5.326 * G ** 0.6667 * nu ** 0.3333 / rMax ** 0.6667
        b = -np.log(0.01) / 3 / rMax
        a = GMax / np.exp(-rMax * b)
        alpha = np.zeros((self.M, self.M))
        Kusters_ = Kusters(Df=Df, G=G, d0=self.d0, A=self.A, mu=self.muL)

        # get collision efficiency
        for i in range(self.M):
            d1 = d[i]
            d2 = d[:i + 1]
            alphaij = Kusters_.getAlpha(d1=d1, d2=d2)
            alpha[i, :i + 1] = alphaij

        # construct Aggregation kernel matrix
        self.Alpha = np.zeros((self.M, self.M))
        for i in range(self.M):
            for j in range(i + 1):
                r = (d[i] + d[j]) / 2
                if r < 6 * etaKol:
                    Geff = G
                elif r < 25 * etaKol:
                    Geff = 1.829 * G ** 0.8333 * nu ** 0.1667 / r ** 0.3333
                elif r < rMax:
                    Geff = 5.326 * G ** 0.6667 * nu ** 0.3333 / r ** 0.6667
                else:
                    Geff = a * np.exp(-b * r)

                self.Alpha[i, j] = 1.294 * alpha[i, j] * Geff / 8 * (d[i] + d[j]) ** 3
                self.Alpha[j, i] = self.Alpha[i, j]

        return self.Alpha


    def getBeta(self, G=None, d=None):
        """Calculate and store the breakage frequency (s^-1) for each class.

        G and d default to the stored shear rate (s^-1) and diameters (m).
        The fractal dimension affects breakage through the diameters d.
        Beta_a, Beta_alpha and Beta_beta are dimensionless parameters.
        Returns an array of shape (M,).
        """

        G = self.G if G is None else G
        d = self.d if d is None else d

        nuL = self.muL / self.rhoL
        etaKol = (nuL / G) ** 0.5  # Kolmogorov length, assumes G = sqrt(P/V/mu)
        rMax = 0.025
        GMax = 5.326 * G ** 0.6667 * nuL ** 0.3333 / rMax ** 0.6667
        b = -np.log(0.01) / 3 / rMax
        a = GMax / np.exp(-rMax * b)

        self.Beta = np.zeros(self.M)

        for i in range(self.M):
            r = d[i] / 2
            if r < 6 * etaKol:
                Geff = (G)
            elif r < 25 * etaKol:
                Geff = 1.829 * (G) ** 0.8333 * nuL ** 0.1667 / r ** 0.3333
            elif r < rMax:
                Geff = 5.326 * (G) ** 0.6667 * nuL ** 0.3333 / r ** 0.6667
            else:
                Geff = a * np.exp(-b * r)

            # Exponential breakage probability with dimensionless shear and size ratios.
            d0 = d[0] #m
            G0 = 1.00 #s^(-1)
            self.Beta[i] = (4 / 15 / np.pi) ** 0.5 * Geff * np.exp(- self.Beta_a * (G0/G) ** self.Beta_alpha * (d0/d[i]) ** self.Beta_beta)
        return self.Beta

    def getKappa(self):
        """Construct the sparse aggregation redistribution tensor.

        Kappa[k, i, j] gives the net change in class k per collision-rate
        term for the unordered pair i <= j. Diagonal terms include the
        factor 1/2. Redistribution conserves solid mass, including at the
        upper grid boundary. Returns and stores a sparse (M, M, M) tensor.
        """
        M = self.M
        omega = self.omega
        logOmega = np.log(omega)
        Kappa = np.zeros((M, M, M), dtype=float)
        mi = omega ** np.arange(M, dtype=float)
        for i in range(M):
            for j in range(i, M):
                mij = mi[i] + mi[j]
                k = np.floor(np.log(mij) / logOmega).astype(int)
                # Distribute product mass between adjacent classes.
                if k < M - 1:
                    l = (mij - mi[k]) / (mi[k + 1] - mi[k])
                    beta = l * mij / mi[k + 1]
                    alpha = (1 - l) * mij / mi[k]
                    Kappa[k, i, j] += alpha
                    Kappa[k + 1, i, j] += beta
                else:
                    # Retain excess mass in the largest represented class.
                    k = M - 1
                    alpha = mij / mi[k]
                    Kappa[k, i, j] += alpha
                # Remove the two colliding particles.
                Kappa[i, i, j] -= 1
                Kappa[j, i, j] -= 1

                # Avoid double counting collisions within the same class.
                if i == j:
                    Kappa[:, i, j] *= 0.5

        self.Kappa = sparse.COO.from_numpy(Kappa)
        return self.Kappa

    def getSigma(self):
        """Construct the sparse binary-breakage redistribution matrix.

        Sigma[i, k] gives the net change in class i per breakage of class k.
        Daughter classes are rounded on the logarithmic mass grid and
        weighted to conserve solid mass. Primary particles cannot break.
        Returns and stores a sparse (M, M) matrix.
        """
        M = self.M
        omega = self.omega
        sigma = self.sigma
        Sigma = np.zeros((M, M), dtype=float)
        # Map daughter mass fractions to logarithmic class offsets.
        deltaKA = np.round(np.log(sigma) / np.log(omega)).astype(int)
        deltaKB = np.round(np.log(1 - sigma) / np.log(omega)).astype(int)

        for k in range(1, M):
            Sigma[k, k] -= 1
            i = np.max([0, k + deltaKA])
            j = np.max([0, k + deltaKB])
            # Correct daughter multiplicities for exact solid-mass conservation.
            alpha = sigma * omega ** (k - i)
            beta = (1 - sigma) * omega ** (k - j)
            Sigma[i, k] += alpha
            Sigma[j, k] += beta

        self.Sigma = sparse.COO.from_numpy(Sigma)
        return self.Sigma

    def D32(self, N, d=None):
        """Return the Sauter mean diameter, sum(N*d**3)/sum(N*d**2), in m.

        N contains class number concentrations; d defaults to self.d.
        Inputs may be class vectors or compatible arrays of population rows.
        Returns a one-dimensional array, including for a single population.
        """
        d = self.d if d is None else d
        N = np.asarray(N)
        d = np.asarray(d)
        if N.ndim == 1:
            N = N[None, :]
        if d.ndim == 1:
            d = d[None, :]
        return np.sum(N * d ** 3, axis=1) / np.sum(N * d ** 2, axis=1)

    def D43(self, N, d=None):
        """Return the volume-weighted mean diameter, sum(N*d**4)/sum(N*d**3), in m.

        N contains class number concentrations; d defaults to self.d.
        Inputs may be class vectors or compatible arrays of population rows.
        Returns a one-dimensional array, including for a single population.
        """
        d = self.d if d is None else d
        N = np.asarray(N)
        d = np.asarray(d)
        if N.ndim == 1:
            N = N[None, :]
        if d.ndim == 1:
            d = d[None, :]
        return np.sum(N * d ** 4, axis=1) / np.sum(N * d ** 3, axis=1)

    def sizeDist(self, N):
        """Return the classwise solid-volume fractions normalized by self.phi.

        N has class number concentrations (m^-3) along its last axis.
        This is a solid-material distribution, not an aggregate-envelope
        volume distribution. Set self.phi to a positive bulk solid fraction.
        """
        return N * self.V / self.phi


    # explicit formulation of dN
    def dN(self, N, Df=None):
        """Evaluate the explicit population balance derivative (m^-3 s^-1).

        N : ndarray
            Class number concentrations, shape (M,). Values below VSMALL
            are set to zero in place.
        Df : float, optional
            If supplied, refresh diameters and both kinetic kernels.
            Otherwise use the cached kernels.

        Requires initialized kernels and redistribution tensors. Raises
        RuntimeError if the relative solid-volume rate is nonfinite or
        exceeds SMALL in magnitude.
        """
        # clean-up of potential numerical errors from previous iteration steps
        N[N < self.VSMALL] = 0

        if Df is not None:
            # if Df changes, the particle sizes and flocculation kernels must be updated
            self.d = self.getD(Df)
            Alpha = self.getAlpha(d=self.d, Df=Df)
            Beta = self.getBeta(d=self.d)
        else:
            Alpha = self.Alpha
            Beta = self.Beta

        # aggregation tensor Kappa[k,i,j]::dN[k]=sum_ij {Kappa[k,i,j]*N[i]*N[j]*Alpha[i,j]}
        Kappa = self.Kappa
        # breakage tensor Sigma[k,i]:: dN[k]=sum_i {Sigma[k,i]*Beta[i]*N[i]}
        Sigma = self.Sigma


        # constructing a contraction product between collision rate tensor R[i,j] = Alpha[i,j]*N[i]*N[j]
        # and a sparse Kappa[k,i,j] tensor using np.add.at() function

        k, i, j = Kappa.coords
        kappa = Kappa.data
        dN = np.zeros(self.M)
        np.add.at(dN, k, kappa * Alpha[i, j] * N[i] * N[j])


        # correcting to breakage contributions: scalar product of breakage rate vector Beta*N
        # and sparse Sigma[k,i] tensor

        dN += Sigma.dot(Beta * N)

        # check volume change
        dVrel = np.sum(dN * self.V) / np.sum(N * self.V)
        if not np.isfinite(dVrel) or abs(dVrel) > self.SMALL:
            raise RuntimeError(f"Material balance violated: relative rate = {dVrel:.6e} s^-1")

        return dN

    # alternative formulation of dN for implicit integration
    def dNImp(self, N, h, Df=None, order=2):
        """Advance the population by one implicit time step using Newton iteration.

        N : ndarray
            Initial class concentrations (m^-3); negative entries are clipped
            in place.
        h : float
            Requested step duration (s), which may be reduced internally.
        Df : float, optional
            Refresh diameters and kernels if supplied.
        order : int
            2 selects Crank–Nicolson; other values select backward Euler.

        Returns (h, N_next, order). The iteration may switch to backward
        Euler. The existing iteration limit returns the last iterate even
        if the residual tolerance has not been reached.
        """
        N[N < 0] = 0
        if Df is not None:
            self.d = self.getD(Df)
            Alpha = self.getAlpha(d=self.d, Df=Df)
            Beta = self.getBeta(d=self.d)
        else:
            Alpha = self.Alpha
            Beta = self.Beta

        # sparse aggregation tensor Kappa[k,i,j]::dN[k]=sum_ij {Kappa[k,i,j]*N[i]*N[j]*Alpha[i,j]}
        Kappa = self.Kappa
        k, i, j = Kappa.coords
        kappa = Kappa.data

        # sparse breakage tensor Sigma[k,i]:: dN[k]=sum_i {Sigma[k,i]*Beta[i]*N[i]}
        Sigma = self.Sigma
        ks, js = Sigma.coords
        sigma = Sigma.data


        # explicit calculation of dN
        # constructing a contraction product between collision rate tensor R[i,j] = Alpha[i,j]*N[i]*N[j]
        # and a sparse Kappa[k,i,j] tensor using np.add.at() function
        # correcting to breakage contributions: scalar product of breakage rate vector Beta*N
        # and sparse Sigma[k,i] tensor


        dNe = np.zeros(self.M)
        np.add.at(dNe, k, kappa * Alpha[i, j] * N[i] * N[j])
        dNe += Sigma.dot(Beta * N)


        # implicit calculation of dN based on the Newton method solving N(t+h) - N(t) = h * [xi * dN(t+h) + (1 - xi) * dN(t)]
        # xi = 1: backward Euler; xi = 0.5: Crank–Nicolson.
        # f - error vector, F - its norm
        # J - analytical expression of Jacobian
        # delta solves J @ delta = -f; D is its norm.
        # automatically checks for stale or diverging solutions, first try to lower integration step h,
        # if highly stiff, switches to implicit Euler (1st order)

        N0 = N.copy()

        D_last = 1000
        F_last = 1e99
        m = 0

        # switch between second and first order integrator
        xi = 0.5 if order == 2 else 1

        for l in range(200):
            N0[N0 < 0] = 0
            # implicit calculation of dN
            dNi = np.zeros(self.M)
            np.add.at(dNi, k, kappa * Alpha[i, j] * N0[i] * N0[j])
            dNi += Sigma.dot(Beta * N0)

            # Assemble the nonlinear residual and its analytical Jacobian.
            f = N - N0 + h * xi * dNi + h * (1 - xi) * dNe
            J = - np.eye(self.M)
            np.add.at(J, (k, i), h * xi * kappa * Alpha[i, j] * N0[j])
            np.add.at(J, (k, j), h * xi * kappa * Alpha[i, j] * N0[i])
            np.add.at(J, (ks, js), h * xi * sigma * Beta[js])
            F = np.linalg.norm(f)
            delta = np.linalg.solve(J, -f)
            D = np.linalg.norm(delta)
            if F < 0.001:
                break
            N0 = N0 + delta
            # Reduce the step on stagnation, residual growth or every tenth iteration.
            if abs(D - D_last) < 0.01 or F > F_last or (l + 1) % 10 == 0:
                h /= 2
                N0 = 0.5 * N + 0.5 * N0
                m += 1
            D_last = D
            F_last = F
            # Switch to backward Euler after repeated reductions.
            if m > 10:
                order = 1
                xi = 1

        return h, N0, order

    def dDf(self, Df=None):
        """Return the restructuring rate Gamma * (DfMax - Df) (s^-1).

        Df defaults to self.Df; Gamma is the restructuring rate constant
        (s^-1).
        """
        if Df is None:
            Df = self.Df
        return self.Gamma * (self.DfMax - Df)

    def RK4(self, tList, N0, Df0=None, hMax=1.0, DfUpdate=10, endCriteria={}, debug=False):
        """Integrate the population using classical four-stage Runge–Kutta.

        See integrate for parameter meanings and output shapes. The supplied
        list tList is consumed in place; kernels must already be initialized.
        The step is limited by estimated population depletion and output times.
        When Df0 is supplied, restructuring is integrated with RK4 and the
        kinetic kernels are refreshed periodically, not at every RK stage.
        Returns four None values if the step-reduction safeguard fails.
        """
        t = tList.pop(0)
        N = N0.copy()
        Df = Df0 if Df0 is not None else self.Df
        tOut = [t]
        NOut = [N]
        DfOut = [Df]
        D43Out = [self.D43(N, self.getD(Df))]
        DfUpdatedAt = -1000

        while len(tList) > 0:
            # calculate the k1 slope - remains the same regardless of the time step
            # Df is integrated at the same rate as N, linking between dDf and dN is only at DfUpdate
            if Df0 is not None and t - DfUpdatedAt >= DfUpdate:
                k1 = self.dN(N=N.copy(), Df=1.0 * Df)
                DfUpdatedAt = t
            else:
                k1 = self.dN(N=N.copy())

            if Df0 is not None:
                l1 = self.dDf(Df=1.0 * Df)

            # the time step initial guess
            h = 1000
            # the time step required for the next write time
            h_write = tList[0] - t
            # Estimate a depletion-limited step from the relative population rates.
            h_stab = np.abs(-1 / (np.min(k1 / (N + self.SMALL)) + self.SMALL))
            h_try = np.min([hMax, h_write, h_stab])
            h_try = np.max([h_try, self.SMALL])
            loop_index = 0
            # loop to limit the time step preventing negative N values
            while h != h_try and loop_index < 10:
                h = h_try
                loop_index += 1
                # Runge-Kutta steps
                k2 = self.dN(N=N + h / 2 * k1)
                k3 = self.dN(N=N + h / 2 * k2)
                k4 = self.dN(N=N + h * k3)
                if Df0 is not None:
                    l2 = self.dDf(Df=Df + h / 2 * l1)
                    l3 = self.dDf(Df=Df + h / 2 * l2)
                    l4 = self.dDf(Df=Df + h * l3)

                # correct the time step
                dN = 1 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                # Estimate a depletion-limited step from the relative population rates.
                h_stab = np.abs(-1 / (np.min(dN / (N + self.SMALL)) + self.SMALL))
                h_try = np.min([h, h_write, h_stab])
                h_try = np.max([h_try, self.SMALL])

            # Signal failure if step reduction has not converged or the limit is too small.
            if h_try < h or h_stab < self.SMALL:
                return None, None, None, None

            # find the solution for specified time steps
            if (h - h_write) >= -self.SMALL:
                h = h_write
                tList.pop(0)
                write = True
            else:
                write = False
            t = t + h
            N = N + h * dN
            N[N < self.VSMALL] = 0

            if Df0 is not None:
                Df = Df + h / 6 * (l1 + 2 * l2 + 2 * l3 + l4)



            if write:
                tOut.append(t)
                NOut.append(N)
                DfOut.append(Df)
                D43Out.append(self.D43(N, self.getD(Df)))
                if debug:
                    print("Time:", t, "Df:", Df, "D43", self.D43(N, self.getD(Df)), 'h:', h)

            if 'D43' in endCriteria and self.D43(N, self.getD(Df)) >= endCriteria['D43']:
                break

            if 'D32' in endCriteria and self.D32(N, self.getD(Df)) >= endCriteria['D32']:
                break

            if 'Df' in endCriteria and Df >= endCriteria['Df']:
                break

        return np.array(tOut), np.array(NOut), np.array(DfOut), np.ravel(np.array(D43Out))

    def iAM2(self, tList, N0, Df0=None, hMax=1.0, DfUpdate=10, endCriteria={}, debug=False, ):
        """Integrate using implicit Crank–Nicolson with backward-Euler fallback.

        See integrate for parameter meanings and output shapes. The supplied
        list tList is consumed in place. Requires initialized kernels and
        self.phi. Restructuring, when enabled, uses an explicit two-stage
        trapezoidal (Heun) update. A material-balance deviation above 0.1%
        triggers a backward-Euler retry; the retry is not checked again.
        """

        N = N0.copy()
        Df = Df0 if Df0 is not None else self.Df
        h = hMax
        t = tList.pop(0)
        tOut = [t]
        NOut = [N]
        DfOut = [Df]
        D43Out = [self.D43(N, self.getD(Df))]

        DfUpdatedAt = -1000
        h_last = h
        N_last = N
        order = 2

        while len(tList) > 0:
            h_write = tList[0] - t
            if (h - h_write) >= -self.SMALL:
                h_last = h
                h = h_write

            if Df0 is not None and (t - DfUpdatedAt >= DfUpdate):
                h, N, order = self.dNImp(N, h, Df, order)
                DfUpdatedAt = t
            else:
                h, N, order = self.dNImp(N, h, None, order)

            t += h

            # check the material balance
            phi = np.sum(N * self.V)
            if np.abs(phi / self.phi - 1) > 0.001:
                order = 1
                t -= h
                N = N_last.copy()
                h, N, order = self.dNImp(N, h, None, order)
                t += h
                print("Material balance violated by %.2f%%" % (100 * phi / self.phi - 100))

            if Df0 is not None:

                l1 = self.dDf(Df=Df)
                l2 = self.dDf(Df=Df + h * l1)
                Df = Df + h / 2 * (l1 + l2)
            if debug:
                print("Time:", t, "; Df:", Df, "; D43", self.D43(N, self.getD(Df)), '; h:', h, '; order:', order)

            if (h - h_write) >= -self.SMALL:
                t = tList.pop(0)
                D43 = self.D43(N, self.getD(Df=Df))
                tOut.append(t)
                NOut.append(N)
                DfOut.append(Df)
                D43Out.append(D43)
                h = h_last
                if debug:
                    print("Time:", t, "; Df:", Df, "; D43", self.D43(N, self.getD(Df)), '; h:', h, '; order:', order)

            if 'D43' in endCriteria and self.D43(N, self.getD(Df)) >= endCriteria['D43']:
                break

            if 'D32' in endCriteria and self.D32(N, self.getD(Df)) >= endCriteria['D32']:
                break

            if 'Df' in endCriteria and Df >= endCriteria['Df']:
                break

            # Recover a larger step after an unchanged successful step.
            if h == h_last:
                h = min(hMax, h * 1.2)
                if h >= 0.1:
                    order = 2

            h_last = h
            N_last = N.copy()

        return np.array(tOut), np.array(NOut), np.array(DfOut), np.ravel(np.array(D43Out))

    def integrate(self, tList, N0, Df0=None, nPoints=0, hMax=1.0, debug=False, DfUpdate=10, implicit=False, endCriteria={}):
        """Initialize the model and integrate over the requested output times.

        Parameters
        ----------
        tList : list of float
            Increasing output times (s), including the initial time.
        N0 : ndarray
            Initial class number concentrations (m^-3), shape (M,).
        Df0 : float, optional
            Initial fractal dimension; enables restructuring if supplied.
            Otherwise self.Df is held constant.
        nPoints : int
            If greater than len(tList), generate this many uniform times.
        hMax : float
            Maximum requested integration step (s).
        debug : bool
            Print integration progress.
        DfUpdate : float
            Interval between kernel updates during restructuring (s).
        implicit : bool
            Force implicit integration. Otherwise try RK4 for Df > 1.8,
            falling back to implicit integration if RK4 returns failure.
        endCriteria : dict
            Optional upper thresholds for D43 (m), D32 (m), or Df.
            Integration stops when a threshold is reached; only scheduled
            output points are returned.

        Returns
        -------
        tOut, NOut, DfOut, D43Out : tuple of ndarray
            Output times (s), populations (m^-3, shape (n, M)), fractal
            dimensions (dimensionless), and volume-weighted diameters (m).
            The other arrays have shape (n,).
        """

        # Generate uniformly spaced output times if more points are requested.
        if nPoints and len(tList) < nPoints:
            tList = (np.linspace(tList[0], tList[-1], nPoints)).tolist()

        Df = Df0 if Df0 is not None else self.Df
        self.d = self.getD(Df)
        self.getAlpha(d=self.d, Df=Df)
        self.getBeta(d=self.d)

        self.getKappa()
        self.getSigma()

        # for larger Df0, try to use explicit integration
        if Df > 1.8 and not implicit:
            if debug:
                print("Trying explicit integration")

            tOut, NOut, DfOut, D43Out = self.RK4(tList.copy(), N0, Df0, hMax, DfUpdate, endCriteria, debug)
            # switch to implicit method if explicit integration fails
            if tOut is None:
                if debug:
                    print("Explicit integration failed, switching to implicit method")
                tOut, NOut, DfOut, D43Out = self.iAM2(tList.copy(), N0, Df0, hMax, DfUpdate, endCriteria, debug)
        else:
            if debug:
                print("Integrating using implicit method")
            tOut, NOut, DfOut, D43Out = self.iAM2(tList.copy(), N0, Df0, hMax, DfUpdate, endCriteria, debug)

        return tOut, NOut, DfOut, D43Out


if __name__ == "__main__":

    # Example configuration: geometric grid, suspension and kinetic parameters.
    omega = 2
    sigma = 0.5
    M = 40
    d0 = 1.1e-6
    phi = 4e-5
    Df0 = 2.2
    G = 21
    a = 1000
    alpha = 0.4
    beta = 0.6
    gamma = 3.5e-5


    PBM = pbm(M=M, G=G, d0=d0, Df=Df0, sigma=sigma, omega=omega)
    PBM.Beta_a = a
    PBM.Beta_alpha = alpha
    PBM.Beta_beta = beta
    PBM.Gamma = gamma
    PBM.DfMax = 3
    PBM.phi = phi

    # ----- initial period of disintegration -----
    #
    # calculation of initial population having D43 ~ D430
    D430 = 50e-6
    di = PBM.getD(Df=Df0)
    N0 = 1 / np.sqrt(2 * np.pi) / (0.15 * D430) / di ** 2 * np.exp(-(di - D430) ** 2 / 2 / (0.15 * D430) ** 2)
    # Normalize the initial population to the prescribed solid volume fraction.
    N0 = phi / np.sum(N0 * PBM.V) * N0
    D430 = PBM.D43(N0, di)

    # integration of the disintegration period at high G of 1736 s^{-1}
    PBM.G = 1736
    T0, NT0, DfT0, D43T0 = PBM.integrate(N0=N0, tList=[0, 300], nPoints=6, hMax=1, debug=True)
    N0 = NT0[-1]

    # Ten one-second deceleration stages from 1736 to 31 s^-1.
    for i in range(10):
        PBM.G = 1736 + (31 - 1736) / 10 * (i + 1)
        Tt, NTt, DfTt, D43Tt = PBM.integrate(N0=N0, tList=[0, 1], nPoints=2, hMax=0.5, debug=True)
        N0 = NTt[-1]

    # integration of the model at constant G for two hours
    PBM.G = G
    T1, NT1, DfT1, D43T1 = PBM.integrate(N0=N0, Df0=Df0, tList=[0, 7200], nPoints=121, hMax=5, debug=True)


