# hifu-sim

[![CI](https://github.com/Shgabnaz1377/hifu-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/Shgabnaz1377/hifu-sim/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**hifu-sim** simulates high-intensity focused ultrasound (HIFU) in heterogeneous tissue.
It is a small, tested Python package. A finite-difference time-domain (FDTD) solver for
the acoustic wave equation, linear or with quadratic (B/A) nonlinearity, computes the pressure field of a focused transducer,
either a steerable arc array on a planar 2D grid or a real 3D spherical bowl (annular
array) on an axisymmetric grid. A Pennes bioheat solver then turns the absorbed acoustic
power into a temperature rise and a CEM43 thermal dose.

![Focusing in water: medium, instantaneous pressure and steady-state amplitude](docs/figures/water_focus.png)

* **Physics:** linear or nonlinear (B/A) acoustics with heterogeneous sound speed, density,
  attenuation and nonlinearity maps; harmonic extraction; split-field perfectly matched
  layer (PML); arc transducer with per-element delays for steering; axisymmetric (3D) mode
  with spherical bowls and annular arrays; optional power-law absorption of harmonics;
  peak-pressure, intensity and power-flux measurements; Pennes bioheat equation (continuous
  or pulsed) and CEM43 dose.
* **Numerics:** staggered-grid leapfrog scheme (Yee/Virieux type), fourth order in space by
  default (second order available), CFL-based time step, semi-implicit damping terms,
  sub-cell placement of curved sources, and lock-in (single-bin DFT) extraction of
  steady-state amplitude, phase and harmonics.
* **Performance:** fully vectorised NumPy kernel with no temporaries in the hot loop, plus an
  optional multithreaded Numba kernel. If Numba is not installed, the code falls back to
  NumPy with a warning.
* **Validation:** 221 pytest tests compare the solver with closed-form results: phase speed,
  absorption, reflection, cylindrical and spherical spreading, focal gain, focal width,
  O'Neil's bowl solution, the Rayleigh integral, the Fubini solution for harmonics, energy
  balance, PML energy decay, the CFL bound, Pennes and CEM43. The suite runs in 40 to 60 s.
* **Tooling:** typed `src/` package, YAML configs, a `hifu-sim` CLI, four executed example
  notebooks, and CI running ruff, mypy and pytest on Python 3.11 to 3.13 and executing the notebooks.

---

## Physics

### Acoustics

The solver integrates the first-order linear acoustic equations for pressure $p$ and
particle velocity $\mathbf{u}$ in a medium with sound speed $c(\mathbf{x})$, density
$\rho(\mathbf{x})$ and amplitude attenuation $\alpha(\mathbf{x})$:

$$
\rho\,\frac{\partial \mathbf{u}}{\partial t} = -\nabla p ,
\qquad
\frac{\partial p}{\partial t} = -\rho c^2\,\nabla\cdot\mathbf{u} \;-\; \eta\,p \;+\; S(\mathbf{x},t),
\qquad \eta = 2\alpha c .
$$

Eliminating $\mathbf{u}$ in a homogeneous region gives the damped wave equation
$p_{tt} + \eta\,p_t = c^2\nabla^2 p$. For $\eta \ll \omega$ its plane-wave solution decays as
$e^{-\alpha x}$, with $\alpha = \eta/(2c)$. Tissue attenuation follows a power law
$\alpha(f) = \alpha_0 f^{y}$ (with $\alpha_0$ in dB cm⁻¹ MHz⁻ʸ). By default the power law is evaluated at the drive
frequency, which is appropriate for linear continuous-wave runs; nonlinear runs use a
two-term fit that absorbs harmonics more strongly (see
[Frequency-dependent absorption](#frequency-dependent-absorption)).

From the steady-state complex amplitude $\hat p$ the code reports

$$
I = \frac{|\hat p|^2}{2\rho c} \quad\text{(time-averaged plane-wave intensity)},\qquad
Q = 2\alpha I \quad\text{(absorbed power density)} .
$$

### Focused source

The transducer is a circular arc of radius $R$ (the 2D analogue of a spherical bowl). It
is centred on the geometric focus and split into $N$ elements. To steer to a target
$\mathbf{x}_t$, element $n$ fires with the delay

$$
\tau_n = \frac{\max_m |\mathbf{x}_m - \mathbf{x}_t| - |\mathbf{x}_n - \mathbf{x}_t|}{c_0},
$$

so all wavefronts arrive at $\mathbf{x}_t$ together. The source is an additive pressure
(mass) source. Its scaling comes from the 1D jump condition $p = S\,\Delta x/(2c)$, so a
straight row of source cells radiates a plane wave of exactly the requested amplitude $A$.
For the arc, the 2D Rayleigh integral gives the expected linear focal gain

$$
G = \frac{|\hat p(\text{focus})|}{A} = \frac{L}{\sqrt{\lambda R}}, \qquad L = 2R\theta
\;\text{(arc length)} .
$$

### Axisymmetric (3D) mode

Real HIFU transducers are spherical bowls, which focus in 3D. With
`Grid(..., axisymmetric=True)` (or `geometry: axisymmetric` in a config) the grid is the
meridional half-plane $(x, r)$ of a problem that is rotationally symmetric about the $x$
axis, and the divergence takes its cylindrical form

$$
\nabla\cdot\mathbf{u} = \frac{\partial u_x}{\partial x} + \frac{1}{r}\frac{\partial (r u_r)}{\partial r} .
$$

The solver stores $w = r u_r$ on the radial faces, so the same kernels serve both
geometries and $w = 0$ on the axis face is exactly the symmetry condition. The PML sits at
both axial ends and the outer radius only. A `BowlTransducer` is the cap
$0 \le \theta \le \theta_{max}$ swept around the axis; `n_elements` splits it into annular
rings that can steer along the axis. Its focal gain is O'Neil's $G = k h$, with
$h = R - \sqrt{R^2 - a^2}$ the depth of a cap of aperture radius $a$, and
`oneil_on_axis()` and `rayleigh_bowl()` give the analytic on-axis curve and a direct
quadrature of the Rayleigh integral anywhere in the field. The bioheat solver uses the same
cylindrical operator, so temperatures and doses are those of a 3D focus.

![Spherical bowl vs O'Neil and the Rayleigh integral](docs/figures/bowl_validation.png)

### Nonlinear propagation

With `nonlinear=True` (`simulation.nonlinear: true`) the pressure equation becomes

$$
\frac{\partial p}{\partial t} = -\frac{\rho c^2\,\nabla\cdot\mathbf{u}}{1 - 2\beta p/(\rho c^2)} - \eta p + S,
\qquad \beta = 1 + \frac{B}{2A},
$$

so the local wave speed is $c\,(1 + \beta p/\rho c^2)$: the quadratic nonlinearity of the
Westervelt equation for progressive waves. Each material has a $B/A$ (water 5.2, soft
tissue 6.6, fat 9.9). `run_cw(harmonics=N)` extracts the amplitudes at $f_0 \ldots N f_0$, and
the intensity used for heating is $\langle p^2\rangle/(\rho c)$, which includes the harmonics.
For a plane wave the harmonics follow Fubini's pre-shock solution
$B_n = 2 J_n(n\sigma)/(n\sigma)$, $\sigma = x/x_{\text{shock}}$, which the tests check.

The scheme has no shock capturing, so it is valid below shock formation, and the
harmonics need resolving: an under-resolved harmonic travels at the wrong numerical speed
and stops growing, so a coarse grid *underestimates* nonlinear effects instead of failing.
`run_cw` warns when a harmonic above 5 % of the fundamental has fewer than 8 points per
wavelength (15 with the second-order stencil). Convergence of the focal harmonics of
`bowl_nonlinear.yaml`, relative to the fundamental:

| Stencil, Δx (points per wavelength at f0) | 2 f0 | 3 f0 | 4 f0 | p+/\|p−\| |
|---|---|---|---|---|
| 4th order, 0.10 mm (15), warns | 0.211 | 0.054 | 0.011 | 1.45 |
| 4th order, 0.05 mm (30), the config | 0.209 | 0.059 | 0.019 | 1.46 |
| 4th order, 0.033 mm (45) | 0.208 | 0.058 | 0.018 | 1.46 |
| 2nd order, 0.10 mm (15), warns | 0.064 | 0.004 | 0.000 | 1.12 |
| 2nd order, 0.05 mm (30) | 0.176 | 0.030 | 0.005 | 1.42 |

![Nonlinear bowl: focal waveform and harmonics](docs/figures/bowl_nonlinear.png)

### Frequency-dependent absorption

With a single damping term every frequency loses the same Np/m, but tissue absorbs the
harmonics of a nonlinear wave more strongly ($\alpha \propto f^{y}$, $y \approx 1$ to 2), and
that is where nonlinear heating comes from. `absorption="power_law"` (the default for
nonlinear configs, `simulation.absorption`) splits each cell's attenuation into the
constant term and a bulk viscosity, $\rho\,\partial_t\mathbf{u} = -\nabla p + \nabla(\zeta\,\nabla\cdot\mathbf{u})$,
which adds $\omega^2\zeta/(2\rho c^3)$:

$$
\alpha(f) = a_0 + a_2\,(f/f_0)^2, \qquad a_2 = \alpha(f_0)\,\frac{h^{y}-1}{h^2-1},\quad a_0 = \alpha(f_0) - a_2,
$$

which is exact at $f_0$ and at $h f_0$ ($h$ = `absorption_fit_harmonic`, default 3), and
exact at every frequency for $y = 2$ (water). For $y = 1$ the model is 12 % low at $2f_0$
and 19 % high at $4f_0$, against 50 % and 75 % low for the constant term. Measured plane-wave
attenuation matches the model within 1.5 % (`test_absorption.py`). Dispersion that goes
with power-law absorption (Kramers–Kronig) is not modelled.

The heat source then counts every harmonic at its own attenuation,
$Q = \sum_n 2\,\alpha(n f_0)\,|p_n|^2/(2\rho c)$ (`Simulation.heat_source`), so the heat equals
the acoustic power the run dissipated: for a distorting plane wave in tissue the heat
deposited between two planes matches the drop in intensity within 2 %
(`test_absorption.py`). With the `bowl_tissue.yaml` bowl driven at 0.25 MPa
(Δx = 0.05 mm, 2 s of heating), nonlinear
propagation raises the peak temperature from 76.8 to 77.7 °C and the lesion volume from
15.1 to 15.6 mm³: modest, as expected well below shock formation.

### Heating and thermal dose

The temperature follows the Pennes bioheat equation, with perfusion $w_b$ and blood
specific heat $c_b$:

$$
\rho C\,\frac{\partial T}{\partial t} = \nabla\cdot(k\nabla T) - w_b c_b\,(T - T_a) + Q .
$$

The thermal dose is expressed in cumulative equivalent minutes at 43 °C (Sapareto & Dewey):

$$
\mathrm{CEM43} = \sum_n R^{\,43 - T_n}\,\frac{\Delta t}{60},\qquad
R = \begin{cases} 0.5, & T \ge 43\,^\circ\mathrm{C}\\ 0.25, & T < 43\,^\circ\mathrm{C}\end{cases}
$$

A dose of 240 min is the threshold commonly used for thermal necrosis in soft tissue.

Clinical sonications are often pulsed to let tissue near the focus cool between bursts.
`thermal.duty_cycle` and `thermal.pulse_period` switch the heat source on for
`duty_cycle × pulse_period` at the start of every period; each time step gets the source
scaled by the fraction of the step it was on, so the delivered energy is exact whether or
not the pulses line up with the steps. Leaving `pulse_period` unset with `duty_cycle < 1`
gives the time-averaged limit of fast pulsing.

`thermal.perfusion_shutdown: 240` stops blood perfusion for good in each cell once its
dose reaches 240 CEM43, a simple model of the vascular shutdown in coagulated tissue
(off by default). `BioheatSolver.simulate_sequence([(q1, t1), (q2, t2), ...])` applies
several heat sources in turn, for example the fields of a focus steered from point to
point, or a pause (zero source) between sonications.

Tissue absorbs more ultrasound once it has coagulated (see e.g. Damianou et al., 1997),
so a growing lesion heats itself faster and shadows the tissue behind it.
`thermal.coagulation_absorption: F` with `thermal.feedback_interval: Δt` couples the two
solvers: heating runs in parts of about Δt, and after each part the attenuation of every
cell above 240 CEM43 becomes F times its original value, and the CW field and heat source
are recomputed before heating continues from the current temperature and dose. For
`tissue_layer.yaml` heated for 8 s with F = 2 and Δt = 0.5 s (8 acoustic updates), the peak
temperature rises from 73.0 to 91.4 °C, the lesion widens from 2.6 to 3.4 mm (area +22 %),
and the focal pressure drops by 2 % behind the coagulated tissue. With F = 1 the coupled
run reproduces the plain run exactly. Runs warn when the peak temperature reaches 100 °C,
because boiling is not modelled.

Heated tissue also changes its sound speed, which bends the beam (thermal lensing).
`thermal.thermal_lensing: true`, again with `thermal.feedback_interval`, sets the sound
speed from the current temperature at every acoustic update:

* water follows the Marczak (1997) fit for pure water (0–95 °C),
* `soft_tissue` rises by 11/13 ≈ 0.85 m/s per K, the slope of rabbit and beef liver
  measured from 37 to 50 °C by Ghoshal et al. (2011); outside that range it keeps the
  value at the nearer end, because the measured trend flattens and reverses above about
  60 °C,
* `fat` and `bone` keep their sound speed, because I found no single coefficient to cite
  (fat is known to slow down as it warms, Bamber & Hill 1979). Give your own with
  `thermal.sound_speed_slopes: {fat: -2.0}` (m/s per K, applied linearly; it also
  overrides the built-in data for water or soft tissue).

For `tissue_layer.yaml` heated for 8 s with Δt = 1 s (7 updates), the sound speed at the
focus rises by up to 11 m/s, the focal pressure falls by 1.8 % and the peak temperature by
0.5 K (73.0 to 72.5 °C). With no heating the coupled run matches the plain run. The heated
map is saved as `sound_speed_heated` in the `.npz` file.

## Numerical method

| Item | Choice |
|---|---|
| Grid | Uniform Cartesian. $p$ sits at cell centres and $u_x, u_y$ on cell faces (staggered). Densities on faces are arithmetic means. |
| Spatial differences | Fourth order by default (Levander 1988): $\partial_x f \approx [\tfrac98(f_{i+1}-f_i) - \tfrac1{24}(f_{i+2}-f_{i-1})]/\Delta x$, with mirror-image ghost values at walls and on the axis. `order=2` gives the classic two-point stencil. |
| Time stepping | Leapfrog, second order in time |
| Stability | $c_{\max}\,\Delta t\,\sqrt{\Delta x^{-2}+\Delta y^{-2}}\,s \le 1$ with stencil norm $s$ = 7/6 (fourth order) or 1 (second order), i.e. Courant number $< 0.606$ or $< 0.707$ for square cells (default 0.3). $\Delta t$ is snapped to a whole number of steps per period. |
| Absorbing boundary | Split-field PML, $p = p_x + p_y$, with $\sigma(d) = \sigma_{\max}(d/L)^3$ and $\sigma_{\max} = 4c\ln(1/R_0)/(2L)$. The PML sits inside the grid, 20 cells by default. |
| Damping terms | Crank–Nicolson on the decay terms, $a = (1-\sigma\Delta t/2)/(1+\sigma\Delta t/2)$. This is unconditionally stable for any $\sigma$ or $\eta$. |
| Source | Arc or bowl rasterised at $\Delta x/8$, with cell weights equal to the arc length inside the cell and a sub-cell delay that moves each cell's emission back onto the true curve (without it, half-cell position errors cost about $(k\Delta x)^2/24$ of focal gain). Includes the discrete source-response correction $K'(k)$: $\cos(k\Delta x/2)$ at second order, $\tfrac98\cos(k\Delta x/2) - \tfrac18\cos(3k\Delta x/2)$ at fourth. |
| Steady state | Raised-cosine ramp, then a run of about 1.2 domain-diagonal transit times, then a lock-in over 4 whole periods |
| Thermal | Explicit finite-volume scheme with harmonic-mean face conductivities and Dirichlet $T = T_0$ on the outer boundary. $\Delta t$ comes from the diffusion and perfusion stability limit and is shrunk slightly so heating and cooling end exactly on time. With Numba, one fused kernel does the step, the running maximum and the dose (6.5× faster than NumPy on a 1200 × 440 grid). |

Plane-wave phase-speed error at 1 MHz in water against points per wavelength (PPW):

| PPW | 15 | 10 | 8 | 6 |
|---|---|---|---|---|
| 2nd order | −0.67 % | −1.55 % | −2.46 % | wraps |
| 4th order | +0.05 % | +0.07 % | +0.05 % | −0.12 % |

So the fourth-order stencil at 6 to 8 PPW beats the second-order one at 15, and at 15 PPW
it is limited by the time step, not by space. With Numba a fourth-order step costs about
1.2× a second-order one (NumPy about 2×). The tests check both stencils against their own
discrete dispersion relation, $\sin(\omega\Delta t/2)/C = \sum_m a_m \sin((2m-1)k\Delta x/2)$.
One case favours the second-order stencil: a single-cell point source sitting *on* the
symmetry axis comes out about 8 % weak at fourth order, because the axis ghosts are chosen
to be accurate for smooth fields. Extended sources such as bowls are unaffected.

## Validation

Every number below comes from the test suite (`tests/`) or from `scripts/make_figures.py`
on the grids used there.

| Check | Expectation | Result |
|---|---|---|
| CFL bound (`test_cfl.py`) | Stable at 0.98× the von Neumann limit, unstable at 1.03×, for both stencils | Bounded vs growth > 10⁶; invalid Courant numbers and `dt` values are rejected |
| PML energy decay (`test_pml.py`) | A Gaussian pulse leaves a 160² box | $E/E_0 = 9\times10^{-7}$ after 40 µs. A rigid box keeps $E/E_0 = 1.01$ |
| Plane-wave speed (`test_plane_wave.py`) | $c$ = 1500 and 2500 m/s, 15 points per wavelength | +0.05 % and +0.02 % (2nd order: −0.67 % and −0.24 %), identical (to 10⁻⁷) to the discrete dispersion relation |
| Plane-wave amplitude | $A$ = 1000 Pa | 1000.0 Pa (within 2×10⁻⁵) |
| Absorption, $\alpha$ = 20 Np/m | $e^{-\alpha\,\Delta x}$ = 0.6703 over 20 mm | 0.6707 (+0.05 %) |
| Water to bone-like interface | $R = (Z_2-Z_1)/(Z_2+Z_1)$ = 0.551, $T$ = 1.551 | 0.5515, 1.5513 |
| 2D point source (`test_analytic.py`) | $\lvert p\rvert = A\,\Delta x\sqrt{k/(2\pi r)}$ (Hankel far field) | Within 0.11 % at 3 to 7 mm in four directions (2nd order: 1.2 %) |
| Focal gain (`test_focus.py`) | $L/\sqrt{\lambda R}$ = 4.28 | 4.26 (−0.4 %) at the geometric focus |
| Focal width | −6 dB width of $\lvert\int e^{iky\sin\varphi}d\varphi\rvert$ | Within 0.5 % |
| Focal position | Peak near the geometric focus | On axis. The peak sits 0.65 mm in front of the focus (expected focal shift) |
| Steering | +3 mm lateral target | Peak within half a cell of the target; gain drops 1.2 % |
| 3D point source (`test_axisymmetric.py`) | $\lvert p\rvert = k A\,\Delta r^2/(2r)$ (spherical spreading, 2nd order) | Within 1.6 % along, across and diagonal to the axis; exact $1/r$ decay |
| Bowl focal gain | O'Neil maximum 22.68 (`bowl_water.yaml`, $kh$ = 22.45) | 22.62 (−0.3 %) |
| Bowl on-axis curve | O'Neil (1949) | Mean error 0.21 % of the peak, worst 0.43 % (2nd order: 4 % and 11 %) |
| Bowl focal plane | Rayleigh integral, direct quadrature | Main lobe (first 6 mm) within 0.1 % of the peak |
| Fubini harmonics (`test_nonlinear.py`) | Plane wave, $p_0$ = 3 MPa, $\sigma$ = 0.2 to 0.8 | $B_1$ to $B_5$ all within 0.1 % at 75 points per wavelength |
| Nonlinear linear limit | 1 kPa: same as the linear solver | Agrees to $10^{-4}$, no harmonics |
| Axisymmetric heat | Heat conserved; 3D Gaussian spreading | Heat conserved to $10^{-9}$, variance within 2 % |
| Pennes (`test_thermal.py`) | No losses: $\Delta T = Qt/\rho C$. Perfusion: $Q/(w_bc_b)\,(1-e^{-t/\tau})$. Diffusion: $\sigma^2 = \sigma_0^2 + 2\kappa t$ | Matches to $10^{-6}$, $10^{-3}$ and 3 %. Heat is conserved to 1 % |
| Pennes, axisymmetric | 3D Gaussian hot spot: $\langle x^2 + r^2\rangle = 3(\sigma_0^2 + 2\kappa t)$, peak $\propto (\sigma_0/\sigma)^3$ | Both within 1 %; heat conserved to $10^{-3}$ |
| Pulsed heating | Rise equals $Q\,t_\mathrm{on}/\rho C$ for pulses that do not line up with the steps; duty $D$ scales the rise by exactly $D$ | Exact to $10^{-9}$ |
| CEM43 | 1 min at 43/44/46/42 °C gives 1/2/8/0.25 min | Exact |
| Perfusion shutdown, sequences | After 240 CEM43 the cell heats at $Q/\rho C$; a sequence of sonications adds $\sum Q_k t_k/\rho C$ | Exact to $10^{-9}$; Numba = NumPy |
| Energy balance (`test_power.py`) | Power in − power out through a closed box (`power_flux`, flux $\overline{p\,u}$) = absorbed $\int 2\alpha I\,dV$ | Within 0.8 % (bowl in tissue, axisymmetric) and 2 % (arc, planar); in water (`bowl_water.yaml`) the residual is 0.01 % of the radiated power |
| Source power | $P = p_0^2 S/(2\rho c)$ | Disc just in front of the `bowl_water.yaml` bowl carries 0.995 $P$; 0.989 $P$ for a bowl 7 wavelengths across |
| Kernels (`test_kernels.py`) | Naive = NumPy = Numba | Identical up to round-off on a random heterogeneous medium, both stencils, planar and axisymmetric, linear and nonlinear |

![Validation against analytic solutions](docs/figures/validation.png)

## Example results

The planar configs in [`configs/`](configs) run at 1 MHz on a 500 × 440 grid
(Δx = 0.1 mm, 15 points per wavelength), with a 70° arc, R = 30 mm and 32 elements. The two
`bowl_*` configs are axisymmetric 3D runs (600 × 260 grid) of a 1 MHz bowl with R = 40 mm and
a 40 mm aperture (F-number 1, 16 rings).

| Config | Peak \|p\| | Peak position vs focus | −6 dB width (axial × lateral) | T<sub>max</sub> | Max CEM43 | Runtime (Numba) |
|---|---|---|---|---|---|---|
| `water.yaml` (A = 0.1 MPa) | 0.55 MPa (gain 5.46, theory 5.46) | −0.35 mm axial | 10.0 × 1.5 mm | – | – | 4.8 s |
| `tissue_layer.yaml` (A = 0.6 MPa) | 2.95 MPa | −1.05 mm axial | 9.7 × 1.5 mm | 59.6 °C | 1120 min | 2.7 s |
| `bone_inclusion.yaml` (A = 0.6 MPa) | 2.34 MPa | −3.55 mm axial, +0.45 mm lateral | 9.9 × 1.7 mm | 63.1 °C (at the bone) | 10900 min | 4.1 s |
| `tissue_scan.yaml` (A = 0.7 MPa, 5 points × 2 s) | 3.44 MPa at every point | scanned ±3 mm laterally | – | 62.6 °C | 32800 min | 12 s |
| `bowl_water.yaml` (A = 0.1 MPa, 4.5 W) | 2.26 MPa (gain 22.6, O'Neil 22.7) | −0.85 mm axial | 13.3 × 2.1 mm | – | – | 2.1 s |
| `bowl_tissue.yaml` (A = 0.15 MPa, 10 W) | 3.18 MPa | −1.55 mm axial | 12.7 × 2.1 mm | 61.2 °C | 3740 min | 1.6 s |
| `bowl_nonlinear.yaml` (A = 0.3 MPa, 40 W, Δx = 0.05 mm) | 6.72 MPa at f0; p+ 8.49, p− −5.80 MPa | −0.87 mm axial | 13.3 × 2.1 mm | – | – | 24 s |

All runs use the default fourth-order stencil and were timed with Numba on a 4-core cloud
machine (the timings vary by ±30 % between runs there). The 2D configs keep Δx = 0.1 mm;
with fourth order they would also be accurate to well under 1 % at 0.15 mm, three times
faster.

With 10 W of acoustic power the 3D bowl reaches the same peak temperature as the 2D arc
does with 0.6 MPa, and its 240 CEM43 lesion is a small cigar of about 1 × 5 mm around the
focus:

![Bowl in tissue: thermal](docs/figures/bowl_tissue_thermal.png)

**Electronic steering.** The same array in water is steered to (0, −5), (0, 0) and
(−4, +5) mm. Dot shade shows the firing delay.

![Steering](docs/figures/steering.png)

**Scanning a line.** `tissue_scan.yaml` steers the 64-element array through five points
1.5 mm apart (`source.scan`, one CW run per point) and dwells 2 s at each. The separate foci
merge into one lesion strip 6 mm wide and 14 mm long. The last points are the hottest
because they start from tissue the earlier points have already warmed.

![Scanned line lesion](docs/figures/tissue_scan_thermal.png)

**Bone-like inclusion.** The bone has about 3.2× the impedance of soft tissue. It reflects a
large part of the beam (fringes in front of it), shadows the lower half of the aperture,
and weakens and shifts the focus. Because bone absorbs strongly, its surface heats more
than the target: the only region above 240 CEM43 is at the bone, not at the focus.

![Bone inclusion: acoustic field](docs/figures/bone_inclusion_acoustic.png)
![Bone inclusion: thermal](docs/figures/bone_inclusion_thermal.png)

For comparison, here is the tissue-only case:

![Tissue layer: thermal](docs/figures/tissue_layer_thermal.png)

## Performance

Time for one leapfrog step (`python benchmarks/bench_kernels.py --sizes 64 128 256 512 1024`,
add `--order 2` for the second-order stencil), best of 3 runs.

Second order, on an Intel Core (14 logical CPUs, Numba using 14 threads) running Windows 11,
Python 3.12.10, NumPy 2.5.5 and Numba 0.68.1:

| Grid | Naive loops [ms/step] | NumPy [ms/step] | Numba [ms/step] | NumPy vs naive | Numba vs NumPy |
|---|---|---|---|---|---|
| 64×64 | 10.1 | 0.0345 | 0.0492 | 292× | 0.7× |
| 128×128 | 33.5 | 0.0814 | 0.061 | 412× | 1.3× |
| 256×256 | – | 0.408 | 0.0985 | – | 4.1× |
| 512×512 | – | 2.98 | 0.543 | – | 5.5× |
| 1024×1024 | – | 15.6 | 3.34 | – | 4.7× |

Fourth order (the default), on a 4-core Linux cloud machine with Python 3.13, NumPy 2.5.3 and
Numba 0.68.1:

| Grid | Naive loops [ms/step] | NumPy [ms/step] | Numba [ms/step] | NumPy vs naive | Numba vs NumPy |
|---|---|---|---|---|---|
| 64×64 | 19.5 | 0.0948 | 0.0237 | 205× | 4.0× |
| 128×128 | 73.1 | 0.299 | 0.0502 | 244× | 6.0× |
| 256×256 | – | 1.46 | 0.125 | – | 11.7× |
| 512×512 | – | 7.03 | 0.486 | – | 14.5× |
| 1024×1024 | – | 39.1 | 2.40 | – | 16.3× |

Vectorisation alone is worth two to three orders of magnitude. On the same cloud machine the
fourth-order Numba step costs 1.0 to 1.4× the second-order one and the NumPy step about 2×,
so Numba is strongly recommended with the default stencil. End to end, a full `water.yaml`
run (220 k cells, 3019 steps) takes about 19 s with NumPy and 5 s with Numba there.
Peak pressures and the lock-in are accumulated only over the recorded steady-state
periods, so the start-up transient neither costs time nor inflates the peaks; on a
4-core cloud machine this cut a Numba `water.yaml` run from 5.8 s to 4.5 s.

## Installation

```bash
git clone https://github.com/Shgabnaz1377/hifu-sim.git
cd hifu-sim
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[numba]"          # numba is optional but recommended
pip install -e ".[dev,notebooks]"  # tests, linters, notebook tooling
```

## Usage

### Command line

```bash
hifu-sim run configs/tissue_layer.yaml -o results/tissue
hifu-sim run configs/water.yaml --backend numpy --no-plots
hifu-sim run configs/bowl_tissue.yaml     # 3D bowl (axisymmetric), with heating
hifu-sim plan configs/tissue_layer.yaml --tmax 65         # amplitude for a 65 degC peak
hifu-sim plan configs/bowl_tissue.yaml --lesion-size 20   # ... for a 20 mm^3 lesion
hifu-sim info                      # backends and material library
python -m hifu_sim run ...         # same thing without the console script
```

`hifu-sim plan` (or `hifu_sim.planning.plan`) finds the surface pressure at which a
config reaches a peak temperature or a 240 CEM43 lesion length, width or size. With linear
acoustics the heat scales with the amplitude squared, so it runs the acoustics once and
repeats only the bioheat step: once more for a temperature target, which is linear in the
heat (exact), and about 12 times for a lesion target, by bisection to 0.1 %. For example,
`bowl_tissue.yaml` needs 0.184 MPa (15.2 W) for a 20 mm³ lesion. A full re-run at the
planned amplitude reproduces the target temperature to 10⁻⁶ K (`test_planning.py`).

A run writes:

* `<name>.npz`: every map (`pressure_amplitude`, `pressure_phase`, `peak_positive`,
  `peak_negative`, `intensity`, `heat_source`, `sound_speed`, `density`,
  `alpha_np_per_m`, `temperature_max`, `cem43`, …) plus the x and y axes;
* `<name>_metrics.json`: the resolved configuration and focal metrics (peak, position,
  −6 dB widths, p+/|p−|, harmonics, and the lesion's length, width and area or volume);
* `<name>_acoustic.png`, `<name>_profiles.png` and `<name>_thermal.png`.

Runs check themselves and warn instead of silently returning poor numbers:

* **Resolution:** fewer than 6 grid points per wavelength (12 with `order: 2`) in the
  slowest material, or a strong harmonic below 8 (15) points per wavelength.
* **Steady state:** the fundamental is extracted separately from the first and second half
  of the recorded periods; if they differ by more than 2 % of the peak, the run was too
  short (set `simulation.t_end`). The drift is printed and kept in
  `CWResult.extra["steady_state_change"]` (about 10⁻⁵ for the example configs).
* **Geometry:** a focus or steering target outside the grid or inside the PML, and a
  steered arc whose element pitch exceeds half a wavelength (grating lobes).

Sources can be specified by power instead of surface pressure: `source.power` (W for a
bowl, W/m for a planar arc) sets `amplitude` $= \sqrt{2\rho c P/S}$ with the sound speed
and density at the source. Every run reports the surface pressure and radiated power.
`source.scan: [[dx1, dy1], [dx2, dy2], ...]` lists steering offsets from the focus that
are sonicated in turn, each for `thermal.heating_time` (axial offsets only for a bowl).
`Simulation.power_flux(x_planes, y_planes)` measures the time-averaged power through planes
after a CW run, which gives a direct energy-balance check of any setup.

Configs are short YAML files, for example:

```yaml
grid:   {size: [0.050, 0.044], spacing: 1.0e-4}   # m
pml:    {thickness: 20}
medium:
  background: water
  regions:
    - {kind: layer,  material: soft_tissue, x_min: 0.018, x_max: 1.0}
    - {kind: circle, material: bone, center: [0.028, 0.016], radius: 0.003}
source: {frequency: 1.0e6, amplitude: 6.0e5, radius: 0.030, aperture_deg: 70,
         n_elements: 32, focus: [0.038, 0.022], steer: [0.0, 0.0]}
thermal: {enabled: true, heating_time: 4.0, cooling_time: 6.0}
```

### Python API

```python
import hifu_sim as hs

f0 = 1e6
grid = hs.Grid.from_size(0.05, 0.044, 1e-4)
medium = hs.Medium.from_regions(
    grid, "water",
    [hs.Region(kind="layer", material="soft_tissue", x_min=0.018, x_max=1.0)],
    frequency=f0,
)
array = hs.ArcTransducer(f0, radius=0.03, aperture_deg=70, focus=(0.038, 0.022),
                         amplitude=6e5, n_elements=32, steer=(0.0, 2e-3))

sim = hs.Simulation(grid, medium, f0, pml=hs.PML(20), cfl=0.3, backend="auto")
sim.add_source(array.to_source(grid, c0=1500.0))
field = sim.run_cw()                       # CWResult: amplitude, phase, peaks, intensity
print(hs.focal_metrics(field, array))

q = hs.absorbed_power_density(medium.alpha, field.intensity)
heat = hs.BioheatSolver(grid, medium).simulate(q, heating_time=4.0, cooling_time=6.0)
print(heat.temperature_max.max(), heat.cem43.max())
```

For a 3D bowl, use an axisymmetric grid whose `y` axis is the radius and a
`BowlTransducer` focused on the axis:

```python
grid = hs.Grid.from_size(0.06, 0.026, 1e-4, axisymmetric=True)   # length, max radius
bowl = hs.BowlTransducer(f0, radius=0.04, aperture_deg=60, focus=(0.045, 0.0),
                         amplitude=1e5, n_elements=16)
sim = hs.Simulation(grid, hs.Medium.homogeneous(grid, "water", f0), f0, pml=hs.PML(20))
sim.add_source(bowl.to_source(grid, c0=1500.0))
field = sim.run_cw()
print(field.amplitude.max() / bowl.amplitude, bowl.focal_gain_estimate(1500.0))  # ~ k h
```

Lower-level pieces are public too: `Simulation.step()`, `record()` (pressure traces at
chosen points), `set_initial_pressure()` (initial-value problems), `energy()`,
`point_source()` and `plane_source()` with `cw_waveform()` or `gaussian_pulse()`.

### Notebooks

* [`examples/01_focusing_in_water.ipynb`](examples/01_focusing_in_water.ipynb): API tour,
  comparison with the diffraction integral, steering, and backend timing.
* [`examples/02_tissue_bone_heating.ipynb`](examples/02_tissue_bone_heating.ipynb): tissue
  and bone configs, the temperature rise, and the CEM43 lesion area.
* [`examples/03_bowl_axisymmetric.ipynb`](examples/03_bowl_axisymmetric.ipynb): a 3D
  spherical bowl on the axisymmetric grid, checked against O'Neil and the Rayleigh
  integral, its nonlinear focal waveform, and linear vs nonlinear heating in tissue.

* [`examples/04_designing_a_sonication.ipynb`](examples/04_designing_a_sonication.ipynb):
  planning the amplitude for a 6 mm lesion, pulsed versus continuous heating, scanning a
  line, and coagulated tissue absorbing more.

The first two run in under a minute on coarse grids, the third and fourth in one to two
minutes. CI executes all four on every change. They are committed with their executed
outputs. `python scripts/make_figures.py` regenerates every figure in this README.

## Project layout

```
src/hifu_sim/   grid, medium, pml, source, kernels, solver, thermal, analysis, config,
                planning, cli, plotting
tests/          validation tests (pytest)
configs/        water.yaml, tissue_layer.yaml, bone_inclusion.yaml, tissue_scan.yaml (planar 2D),
                bowl_water.yaml, bowl_tissue.yaml, bowl_nonlinear.yaml (axisymmetric 3D)
examples/       executed Jupyter notebooks
benchmarks/     naive vs NumPy vs Numba kernel benchmark
scripts/        make_figures.py (README figures + docs/figures/metrics.json)
docs/figures/   figures used in this README
```

## Limitations

This is a teaching and research-prototype code, **not** a treatment-planning tool.

* **2D or axisymmetric.** The planar arc focuses in a plane, so it behaves like a
  cylindrical (line-focus) transducer with much lower gain than a bowl. The axisymmetric
  mode gives true 3D bowl fields, but only for media and arrays that are rotationally
  symmetric about the axis: an off-axis bone inclusion becomes a ring, and annular
  arrays steer only along the axis. There is no full 3D solver.
* **Nonlinearity without shocks.** Nonlinear propagation is optional and valid only before
  shock formation, and it needs harmonics resolved (see above).
* **Fluid model.** Bone is treated as a fast, dense, lossy fluid. Shear waves and mode
  conversion are not modelled.
* **Absorption.** By default a single damping term evaluated at the drive frequency; the
  optional two-term power-law fit is approximate between its fit points for $y \ne 2$, and
  the dispersion that accompanies power-law absorption is ignored.
* **Finite differences.** The fourth-order stencil is accurate to about 0.1 % at 6 to 8 points
  per wavelength, but time stepping stays second order, and material interfaces are still
  staircased to the grid (a curved bone surface is a staircase of cells).
* **Thermal model.** Perfusion shutdown and a higher attenuation of coagulated tissue are
  optional on/off switches at a dose threshold. There is no boiling or cavitation.
  Thermal lensing is optional and uses measured slopes only for water and soft tissue;
  attenuation, density and the thermal properties do not follow the temperature, apart
  from the coagulation switch. The outer boundary is held at the initial temperature,
  and the explicit time step is limited by diffusion.
* Material values are representative and rounded (see `MATERIALS` in `medium.py`), not
  patient-specific.

## References

* L. E. Kinsler, A. R. Frey, A. B. Coppens, J. V. Sanders, *Fundamentals of Acoustics*,
  4th ed., Wiley, 2000.
* A. D. Pierce, *Acoustics: An Introduction to Its Physical Principles and Applications*,
  Acoustical Society of America, 1989.
* T. L. Szabo, *Diagnostic Ultrasound Imaging: Inside Out*, 2nd ed., Academic Press, 2014.
* F. A. Duck, *Physical Properties of Tissue: A Comprehensive Reference Book*, Academic
  Press, 1990.
* A. Taflove, S. C. Hagness, *Computational Electrodynamics: The Finite-Difference
  Time-Domain Method*, 3rd ed., Artech House, 2005.
* K. S. Yee, "Numerical solution of initial boundary value problems involving Maxwell's
  equations in isotropic media," *IEEE Trans. Antennas Propag.* 14(3), 302–307 (1966).
* J. Virieux, "P-SV wave propagation in heterogeneous media: Velocity-stress
  finite-difference method," *Geophysics* 51(4), 889–901 (1986).
* J.-P. Berenger, "A perfectly matched layer for the absorption of electromagnetic waves,"
  *J. Comput. Phys.* 114(2), 185–200 (1994).
* B. E. Treeby, B. T. Cox, "k-Wave: MATLAB toolbox for the simulation and reconstruction of
  photoacoustic wave fields," *J. Biomed. Opt.* 15(2), 021314 (2010).
* H. T. O'Neil, "Theory of focusing radiators," *J. Acoust. Soc. Am.* 21(5), 516–526 (1949).
* H. H. Pennes, "Analysis of tissue and arterial blood temperatures in the resting human
  forearm," *J. Appl. Physiol.* 1(2), 93–122 (1948).
* C. A. Damianou, N. T. Sanghvi, F. J. Fry, R. Maass-Moreno, "Dependence of ultrasonic
  attenuation and absorption in dog soft tissues on temperature and thermal dose,"
  *J. Acoust. Soc. Am.* 102(1), 628–634 (1997).
* J. C. Bamber, C. R. Hill, "Ultrasonic attenuation and propagation speed in mammalian
  tissues as a function of temperature," *Ultrasound Med. Biol.* 5(2), 149–157 (1979).
* G. Ghoshal, A. C. Luchies, J. P. Blue, M. L. Oelze, "Temperature dependent ultrasonic
  characterization of biological media," *J. Acoust. Soc. Am.* 130(4), 2203–2211 (2011).
* W. Marczak, "Water as a standard in the measurements of speed of sound in liquids,"
  *J. Acoust. Soc. Am.* 102(5), 2776–2779 (1997).
* S. A. Sapareto, W. C. Dewey, "Thermal dose determination in cancer therapy,"
  *Int. J. Radiat. Oncol. Biol. Phys.* 10(6), 787–800 (1984).
* G. ter Haar, C. Coussios, "High intensity focused ultrasound: Physical principles and
  devices," *Int. J. Hyperthermia* 23(2), 89–104 (2007).

## License

[MIT](LICENSE) © 2026 Shabnaz Ghaffari
