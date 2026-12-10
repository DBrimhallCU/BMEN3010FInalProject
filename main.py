
"""
BMEN 3010 - Biotransport Final Project
Parts C and D

Object-oriented implementation using:
    - Inheritance
    - Recursion
    - Reusable methods
    - RK45 numerical integration

Units:
    Time: min
    Concentration: mol/L (M)
    Cellular populations: molecules/cell
"""

import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from pathlib import Path


# ============================================================
# BASE CLASS: PART C - CED AND CELLULAR UPTAKE
# ============================================================

class Biotransport:

    def __init__(self):

        # Physical constants
        self.NA = 6.02214076e23
        self.kB = 1.380649e-23

        # Parts A and B: Diffusion parameters
        self.T = 310
        self.mu = 0.7e-3
        self.RL = 4e-9
        self.RR = 2e-9
        self.Rc = 10e-6
        self.NR = 3e4
        self.tortuosity = 2

        # Part C: Kinetic rate constants (min^-1)
        self.km1 = 1e-4
        self.keR = 0.03
        self.keC = 0.3
        self.krec = 0.05
        self.kdegR = 0.002
        self.kdegL = 0.01
        self.krelease = 0.05
        self.kdegLr = 0.0005

        # Tumor and receptor parameters
        self.fR = 0.2
        self.fL = 0.5
        self.nc = 1e11
        self.eps = 0.5
        self.NRT = 5.2e4
        self.threshold = 10

        # Concentration scaling factor
        self.alpha = self.nc / (self.eps * self.NA)

        # Calculate prerequisite parameters
        self.k1 = self.association_rate()

        self.Rs, self.Ri, self.Vs = self.steady_state()

        # Simulation settings
        self.t = np.linspace(0, 360, 2001)

        self.concentrations = np.logspace(-15, -10, 6)

        # Output directory
        self.folder = Path("Biotransport_Results")
        self.folder.mkdir(exist_ok=True)

        # Graph formatting
        plt.rcParams.update({
            "figure.figsize": (8, 5),
            "font.size": 12,
            "lines.linewidth": 2,
            "savefig.dpi": 300
        })

    # ========================================================
    # PARTS A AND B: ASSOCIATION RATE
    # ========================================================

    def association_rate(self):
        """Stokes-Einstein and Berg-Purcell equations."""

        D = self.kB * self.T / (
            6 * np.pi * self.mu * self.RL
        )

        capture = self.NR * self.RR / (
            self.NR * self.RR + np.pi * self.Rc
        )

        k_plus = 4 * np.pi * self.Rc * D * capture

        k_vitro = k_plus * self.NA * 1000 / self.NR

        # Correct for tortuosity and convert to minutes
        k_tissue = k_vitro * 60 / self.tortuosity**2

        print("\nPARTS A AND B")
        print(f"Diffusivity: {D:.6e} m^2/s")
        print(f"Capture rate: {k_plus:.6e} m^3/s")
        print(f"In vitro k1: {k_vitro:.6e} M^-1 s^-1")
        print(f"Tissue k1: {k_tissue:.6e} M^-1 min^-1")

        return k_tissue

    # ========================================================
    # PART C(b): ANALYTICAL STEADY STATE
    # ========================================================

    def steady_state(self):
        """Calculate ligand-free receptor populations."""

        aR = (
            self.kdegR * self.fR
            + self.krec * (1 - self.fR)
        )

        Rs = self.NRT * aR / (aR + self.keR)
        Ri = self.NRT - Rs
        Vs = self.kdegR * self.fR * Ri

        print("\nPART C(b): STEADY STATE")
        print(f"Surface receptors: {Rs:.4f}")
        print(f"Internal receptors: {Ri:.4f}")
        print(f"Synthesis rate: {Vs:.4f} receptors/cell/min")

        return Rs, Ri, Vs

    # ========================================================
    # PART C: SIX GOVERNING ODEs
    # ========================================================

    def odes(self, t, y):
        """
        State vector:
        QL = scaled extracellular ligand concentration
        Rs = free surface receptors
        Cs = surface ligand-receptor complexes
        Ri = intracellular receptors
        Li = internalized ligand
        Lr = released cytosolic exotoxin

        Actual concentration: CL = alpha * QL
        """

        QL, Rs, Cs, Ri, Li, Lr = y

        # Transport and reaction rates
        B = self.k1 * self.alpha * QL * Rs
        U = self.km1 * Cs

        ER = self.keR * Rs
        EC = self.keC * Cs

        RR = self.krec * (1 - self.fR) * Ri
        RL = self.krec * (1 - self.fL) * Li

        DR = self.kdegR * self.fR * Ri
        DL = self.kdegL * self.fL * Li

        release = self.krelease * Li
        degradation = self.kdegLr * Lr

        # Equations C.1 through C.6
        return np.array([
            -B + U + RL,
            -B + U - ER + RR + self.Vs,
            B - U - EC,
            ER + EC - DR - RR,
            EC - DL - RL - release,
            release - degradation
        ])

    # ========================================================
    # GENERAL NUMERICAL SOLVER
    # ========================================================

    def solve(self, y0, rhs=None, final_only=False):
        """Reusable RK45 solver for either model."""

        if rhs is None:
            rhs = self.odes

        sol = solve_ivp(
            rhs,
            (0, 360),
            y0,
            method="RK45",
            t_eval=[360] if final_only else self.t,
            rtol=1e-8,
            atol=1e-10
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        if np.min(sol.y) < -1e-6:
            print("Warning: Negative population detected.")

        return sol.y

    # ========================================================
    # GENERAL PLOTTING METHOD
    # ========================================================

    def plot(self, curves, title, ylabel, filename,
             references=None, x=None, xlabel="Time (min)",
             logx=False, logy=False):

        """Generate and save graphs using one method."""

        x = self.t if x is None else x

        fig, ax = plt.subplots()

        for label, values in curves.items():
            ax.plot(x, values, label=label)

        if references:
            for label, value in references.items():
                ax.axhline(value, linestyle="--", label=label)

        if logx:
            ax.set_xscale("log")

        if logy:
            ax.set_yscale("log")

        ax.set(
            title=title,
            xlabel=xlabel,
            ylabel=ylabel
        )

        ax.legend()
        ax.grid(alpha=0.3, which="both")

        fig.tight_layout()
        fig.savefig(self.folder / filename)

    # ========================================================
    # PART C(c): STEADY-STATE VALIDATION
    # ========================================================

    def validate(self):

        # All receptors initially on the cell surface
        y = self.solve([0, self.NRT, 0, 0, 0, 0])

        self.plot(
            {
                "Surface receptors": y[1],
                "Internal receptors": y[3]
            },
            "C(c): Receptor Steady-State Validation",
            "Receptors/cell",
            "C1_Steady_State.png",
            references={
                "Analytical surface": self.Rs,
                "Analytical internal": self.Ri
            }
        )

        print("\nPART C(c): VALIDATION")

        for label, numerical, analytical in [
            ("Surface", y[1, -1], self.Rs),
            ("Internal", y[3, -1], self.Ri)
        ]:
            error = abs(numerical - analytical) / analytical * 100

            print(
                f"{label}: {numerical:.4f}, "
                f"Difference = {error:.4f}%"
            )

    # ========================================================
    # PART C(d): CED SIMULATION
    # ========================================================

    def simulate_ced(self, CL0, final_only=False):
        """Simulate a specified initial concentration."""

        y0 = [
            CL0 / self.alpha,
            self.Rs,
            0,
            self.Ri,
            0,
            0
        ]

        return self.solve(y0, final_only=final_only)

    def uptake(self):
        """Simulate all six concentrations and plot results."""

        results = {
            f"{C:.0e} M": self.simulate_ced(C)
            for C in self.concentrations
        }

        # State index, graph title, filename
        graphs = [
            (2, "Surface-Bound Drug", "C2_Surface.png"),
            (4, "Intracellular Drug", "C3_Internal.png"),
            (5, "Cytosolic Exotoxin", "C4_Cytosol.png")
        ]

        for index, title, filename in graphs:

            self.plot(
                {
                    label: y[index]
                    for label, y in results.items()
                },
                f"C(d): {title}",
                "Molecules/cell",
                filename,
                references=(
                    {"Therapeutic threshold": self.threshold}
                    if index == 5 else None
                )
            )

        print("\nPART C(d): UPTAKE")

        for label, y in results.items():
            print(f"{label}: {y[5, -1]:.6f} molecules/cell")

        return results

    # ========================================================
    # PART C(e): RECURSIVE THRESHOLD CALCULATION
    # ========================================================

    def final_exotoxin(self, C):
        """Cytosolic population at 360 minutes."""

        return self.simulate_ced(C, final_only=True)[5, -1]

    def find_threshold(self, low=-15, high=-10,
                       tol=1e-7, depth=0):
        """
        Recursive bisection in log10 concentration space.

        Finds the concentration satisfying:
            N_Lr(360 min) = 10 molecules/cell
        """

        # Check that the original interval brackets the root.
        if depth == 0:
            f_low = self.final_exotoxin(10.0**low)
            f_high = self.final_exotoxin(10.0**high)

            if not f_low <= self.threshold <= f_high:
                raise ValueError("Threshold not bracketed.")

        # Midpoint in logarithmic concentration space
        mid = (low + high) / 2
        C = 10.0**mid

        value = self.final_exotoxin(C)

        # Base case: desired precision has been reached.
        if high - low < tol or abs(value - self.threshold) < tol:
            return C

        # Prevent unlimited recursion.
        if depth >= 60:
            raise RuntimeError("Threshold did not converge.")

        # Recursive case: search the appropriate half.
        if value < self.threshold:
            return self.find_threshold(
                mid, high, tol, depth + 1
            )

        return self.find_threshold(
            low, mid, tol, depth + 1
        )

    def threshold_plot(self):

        C_star = self.find_threshold()

        concentrations = np.sort(
            np.append(np.logspace(-15, -10, 80), C_star)
        )

        values = np.array([
            self.final_exotoxin(C)
            for C in concentrations
        ])

        self.plot(
            {"Cytosolic exotoxin at 6 h": values},
            "C(e): Therapeutic Concentration Threshold",
            "Molecules/cell at 360 min",
            "C5_Threshold.png",
            references={"Threshold": self.threshold},
            x=concentrations,
            xlabel="Initial ligand concentration (M)",
            logx=True
        )

        # Mark the recursively calculated threshold.
        ax = plt.gca()
        ax.axvline(C_star, linestyle=":")
        ax.scatter(C_star, self.final_exotoxin(C_star))
        ax.set_title(f"C(e): Threshold = {C_star:.3e} M")

        plt.tight_layout()
        plt.savefig(self.folder / "C5_Threshold.png")

        print("\nPART C(e): THRESHOLD")
        print(f"Threshold concentration: {C_star:.8e} M")
        print(f"Final exotoxin: {self.final_exotoxin(C_star):.8f}")

        np.savetxt(
            self.folder / "C_Threshold_Data.csv",
            np.column_stack((concentrations, values)),
            delimiter=",",
            header="Initial_concentration_M,Exotoxin_per_cell",
            comments=""
        )

        return C_star

    # ========================================================
    # PART C: MATERIAL BALANCE CHECK
    # ========================================================

    def check_ced_balance(self, results):

        print("\nPART C: MATERIAL BALANCE")

        for label, y in results.items():

            total = y[0] + y[2] + y[4] + y[5]

            loss = (
                self.kdegL * self.fL * y[4]
                + self.kdegLr * y[5]
            )

            degraded = np.sum(
                (loss[1:] + loss[:-1])
                * np.diff(self.t) / 2
            )

            error = abs(
                total[0] - total[-1] - degraded
            ) / total[0] * 100

            print(f"{label}: Error = {error:.6f}%")

    def run_c(self):
        """Execute all required Part C simulations."""

        self.validate()
        results = self.uptake()
        self.threshold_plot()
        self.check_ced_balance(results)


# ============================================================
# CHILD CLASS: PART D - MB+FUS BBB DISRUPTION
# ============================================================

class BBBTransport(Biotransport):

    def __init__(self):

        # Inherit all Part C parameters and methods.
        super().__init__()

        # Pharmacokinetic parameters
        self.kelim = 0.05
        self.ktrans = 1e-5

        # Mouse and tumor properties
        self.mass = 25e-3      # kg
        self.Vp = 1e-3        # L
        self.Vt = 0.02e-3     # L
        self.MW = 80e3        # g/mol

        self.Vecf = self.eps * self.Vt

        # Administered doses in g/kg
        self.doses = {
            "0.1 mg/kg": 0.1e-3,
            "0.1 ug/kg": 0.1e-6
        }

    # ========================================================
    # PART D: DOSE CONVERSION
    # ========================================================

    def plasma_initial(self, dose):
        """Convert dose (g/kg) to plasma concentration (M)."""

        return dose * self.mass / (self.MW * self.Vp)

    # ========================================================
    # PART D: SEVEN GOVERNING ODEs
    # ========================================================

    def bbb_odes(self, t, y):
        """
        State vector:
        Qp, QL, Rs, Cs, Ri, Li, Lr

        Qp = Cp / alpha
        QL = CL / alpha
        """

        Qp, QL = y[:2]

        # Equation D.1: Plasma concentration balance
        dQp = (
            -self.kelim * Qp
            - self.ktrans * (Qp - QL)
        )

        # Inherit Equations C.1 through C.6.
        dy = super().odes(t, y[1:])

        # Equation D.2: Add BBB transport to tumor balance.
        dy[0] += (
            self.ktrans
            * self.Vp / self.Vecf
            * (Qp - QL)
        )

        # Remaining equations are unchanged.
        return np.concatenate(([dQp], dy))

    # ========================================================
    # PART D: IV SIMULATIONS
    # ========================================================

    def simulate_iv(self, dose):

        Cp0 = self.plasma_initial(dose)

        y0 = [
            Cp0 / self.alpha,
            0,
            self.Rs,
            0,
            self.Ri,
            0,
            0
        ]

        return self.solve(y0, rhs=self.bbb_odes)

    # ========================================================
    # PART D: GENERATE GRAPHS
    # ========================================================

    def run_d(self):

        results = {
            label: self.simulate_iv(dose)
            for label, dose in self.doses.items()
        }

        # Index, scaling, title, units, filename
        graphs = [
            (0, self.alpha, "Plasma Concentration",
             "Concentration (M)", "D1_Plasma.png"),

            (1, self.alpha, "Tumor Concentration",
             "Concentration (M)", "D2_Tumor.png"),

            (3, 1, "Surface Complexes",
             "Molecules/cell", "D3_Surface.png"),

            (6, 1, "Cytosolic Exotoxin",
             "Molecules/cell", "D4_Cytosol.png")
        ]

        for index, scale, title, units, filename in graphs:

            self.plot(
                {
                    label: scale * y[index]
                    for label, y in results.items()
                },
                f"D: {title}",
                units,
                filename,
                references=(
                    {"Therapeutic threshold": self.threshold}
                    if index == 6 else None
                )
            )

        self.analyze_iv(results)

    # ========================================================
    # PART D: ANALYSIS AND DATA EXPORT
    # ========================================================

    def analyze_iv(self, results):

        print("\nPART D: IV DELIVERY")

        for i, (label, y) in enumerate(results.items()):

            Cp = self.alpha * y[0]
            CL = self.alpha * y[1]
            Cs = y[3]
            Lr = y[6]

            print(f"\nDose: {label}")
            print(f"Initial plasma: {Cp[0]:.6e} M")

            # Report peak values and corresponding times.
            for name, values in [
                ("Tumor concentration (M)", CL),
                ("Surface complexes/cell", Cs),
                ("Cytosolic exotoxin/cell", Lr)
            ]:
                j = np.argmax(values)

                print(
                    f"Peak {name}: {values[j]:.6e} "
                    f"at {self.t[j]:.2f} min"
                )

            print(f"Exotoxin at 6 h: {Lr[-1]:.6f}")

            achieved = Lr[-1] >= self.threshold

            print(
                "Threshold achieved"
                if achieved else "Threshold not achieved"
            )

            # First sampled threshold crossing
            crossings = np.flatnonzero(Lr >= self.threshold)

            if crossings.size:
                j = crossings[0]

                crossing_time = (
                    np.interp(
                        self.threshold,
                        Lr[j-1:j+1],
                        self.t[j-1:j+1]
                    ) if j > 0 else self.t[0]
                )

                print(f"Threshold crossing: {crossing_time:.2f} min")

            # Material balance in total moles
            cells = self.nc * self.Vt

            total = (
                Cp * self.Vp
                + CL * self.Vecf
                + (Cs + y[5] + Lr) * cells / self.NA
            )

            loss = (
                self.kelim * Cp * self.Vp
                + (
                    self.kdegL * self.fL * y[5]
                    + self.kdegLr * Lr
                ) * cells / self.NA
            )

            integrated_loss = np.sum(
                (loss[1:] + loss[:-1])
                * np.diff(self.t) / 2
            )

            error = abs(
                total[0] - total[-1] - integrated_loss
            ) / total[0] * 100

            print(f"Material balance error: {error:.6f}%")

            # Export numerical results
            np.savetxt(
                self.folder / f"D_Dose_{i+1}.csv",
                np.column_stack((
                    self.t, Cp, CL, y[2:].T
                )),
                delimiter=",",
                header="Time_min,Cp_M,CL_M,Rs,Cs,Ri,Li,Lr",
                comments=""
            )


# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    model = BBBTransport()

    model.run_c()
    model.run_d()

    print("\nAll simulations completed.")
    print(f"Results saved to: {model.folder.resolve()}")

    plt.show()