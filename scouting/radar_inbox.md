# AstroLab Weekly arXiv Radar Inbox (Internal — Not Published)

Staging pool populated weekly (Mondays 09:00 `Asia/Dubai`) with high-method-value preprints from `astro-ph.HE` and `astro-ph.IM`, filtered against `scouting/method_roadmap.md` and `methods/INDEX.md`.
Entries stay here until promoted into `scouting/queue.yaml` during a 6–9 paper three-track batch review.

---


## 2026-12-21 Weekly Radar

*Inaugural live test run (`astro-ph.HE` 25 newest + `astro-ph.IM` 15 newest; deduplicated against `scouting/queue.yaml`, skipping already-completed `2612.28952v1` / Roy 2026).*

### 1. [arXiv:2612.27386v1](https://arxiv.org/abs/2612.27386v1) — *A Radiation Transport Module Based on M1 Closure for the Athena++ MHD Code*
- **Authors / Venue**: Shengtang Wang, Tianhao Li, Xue-Ning Bai (2026, *RAA* accepted; `astro-ph.IM`, DOI `10.1088/1674-4527/aeb239`)
- **Core Methodological Contribution**: Two-moment radiation transport with Levermore M1 Eddington-tensor closure, reduced speed of light approximation (RSLA), and IMEX time integration using a forward–backward Lorentz transformation for stiff comoving-frame radiation–matter coupling, plus a physically consistent outflow boundary condition.
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Cross-cutting radiative transport foundation (bridges MHD & G3 polarized/anisotropic radiation transfer). Candidate modules: `astrolab/radiation_m1.py` (M1 Eddington factor & flux limiter), `astrolab/imex_rad_coupling.py` (comoving-frame Lorentz-transformed implicit coupling).
- **Local CPU Feasibility**: High for 1D/2D benchmark suite (streaming, diffusion, Marshak wave, shadowed beam, and 1D/2D equilibrium temperature profiles in Cartesian/curvilinear grids; sub-minute in NumPy/SciPy).
- **Recommendation**: ★★★★☆ (4/5)

### 2. [arXiv:2612.28859v1](https://arxiv.org/abs/2612.28859v1) — *NEEDLES: a Sampler for Extremely Multimodal Posteriors with Application to Transit Timing Variations and Beyond*
- **Authors / Venue**: Sheng Jin et al. (2026, *A&A* accepted; `astro-ph.IM` / `stat.CO`)
- **Core Methodological Contribution**: Parallel-chain MCMC sampler using a discrete set of periodically oscillating proposal scales so chains resolve spiky local posterior modes while retaining jumps across widely separated modes, paired with Gelman–Rubin convergence diagnostics.
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Direct hit on **G4 (Modern Statistical Inference & Sampling)**; generalizable to degenerate leptohadronic SED and spectral-timing posteriors. Candidate modules: `astrolab/multimodal_mcmc.py` (oscillating-scale parallel proposal kernel), `astrolab/mcmc_diagnostics.py` (mode-clustering + split-$\hat{R}$ diagnostics).
- **Local CPU Feasibility**: Very high (pure NumPy/SciPy synthetic multimodal Gaussian-mixture and exoplanet RV/TTV benchmarks run in seconds).
- **Recommendation**: ★★★★☆ (4/5)

### 3. [arXiv:2612.28356v1](https://arxiv.org/abs/2612.28356v1) — *Warped Accretion Disks around Black Holes. I. Continuum Reverberation Mapping*
- **Authors / Venue**: Bo-An Chen, Bei You, Hai-Cheng Feng, Sha-Sha Li (2026, `astro-ph.HE`)
- **Core Methodological Contribution**: Lamppost X-ray reprocessing and continuum reverberation transfer functions on a steady Bardeen–Petterson warped thin disk including disk–disk self-irradiation, explaining the $\sim 2\text{--}3\times$ inter-band optical lag excess ($\tau \propto \lambda^{4/3}$) and frequency-dependent lags in NGC 5548.
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Direct hit on **G5 (Extragalactic AGN Accretion Systems)** while organically extending existing disk-geometry & cross-correlation lag playbooks. Candidate modules: `astrolab/warped_disk.py` (Bardeen–Petterson surface geometry & self-irradiation visibility), `astrolab/reverb_transfer.py` (wavelength- and frequency-dependent lamppost response/lag kernels).
- **Local CPU Feasibility**: High (ray-visibility & annulus transfer functions on a 2D $(r,\phi)$ disk grid run cleanly in seconds on 1 CPU).
- **Recommendation**: ★★★★☆ (4/5)

---

## 2026-12-28 Weekly Radar

*Scanned `astro-ph.HE` 25 newest + `astro-ph.IM` 15 newest (38 unique preprints; deduplicated against `scouting/queue.yaml` and prior radar entries; skipped invited book-chapter review `2612.40829v1` per the no-reviews rule and paired companion Letter `2612.40906v1` with `2612.40905v1`).*

### 1. [arXiv:2612.39446v1](https://arxiv.org/abs/2612.39446v1) — *Neutrinos from magnetized Seyfert coronae: Probing magnetic reconnection with IceCube*
- **Authors / Venue**: Jose Maria Sanchez Zaballa, Despina Karavola, Alessandra Azzollini, Damiano Fiorillo, Maria Petropoulou, Georgios Vasilopoulos, Annette Bremer, Sara Buson (2026, *A&A* submitted; `astro-ph.HE`)
- **Core Methodological Contribution**: Forward coronal neutrino emission model driven by magnetospheric current-sheet reconnection (parameterized by proton plasma magnetization $\sigma_p$), explicitly incorporating synchrotron cooling losses of intermediate pions and muons before decay, convolved with the 10-year public IceCube detector response for unbinned maximum-likelihood and binomial population constraints across X-ray-selected BASS Seyfert galaxies (constraining $10^3 \lesssim \sigma_p \lesssim 10^4$ in NGC 1068 and excluding universal $\sigma_p \gtrsim 10^5$).
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Multi-gap hit on **G1 (Photohadronic $p\gamma$ & Meson-Cooled Neutrino Production)**, **G4 (Forward Instrument Folding & Population Likelihood)**, and **G5 (Extragalactic AGN/Seyfert Coronae)** (with reconnection magnetization scaling bridging **G2**). Candidate modules: `astrolab/photohadronic_pgamma.py` (coronal photohadronic & synchrotron-cooled pion/muon decay neutrino kernels), `astrolab/instrument_folding.py` (effective-area and energy-dispersion forward detector convolution).
- **Local CPU Feasibility**: High (1-zone steady coronal proton-to-neutrino radiative/cooling integrals, public IceCube IRF convolution, and ~20–100-source BASS sample likelihood scans run in seconds to <1 min on 1 CPU in NumPy/SciPy).
- **Recommendation**: ★★★★★ (5/5)

### 2. [arXiv:2612.40905v1](https://arxiv.org/abs/2612.40905v1) — *Fractional Bayes Factor in Gravitational-Wave Model Comparisons*
- **Authors / Venue**: Ziming Wang, Junjie Zhao, Lijing Shao (2026, `gr-qc` / `astro-ph.HE` / `astro-ph.IM`; paired with companion Letter `arXiv:2612.40906v1`)
- **Core Methodological Contribution**: Prior-robust Bayesian model-comparison estimator applying the Fractional Bayes Factor (FBF)—training weakly informative priors with a fractional power $b$ of the likelihood ($L^b$) and comparing models on the remaining $L^{1-b}$—together with an asymptotic SNR-calibrated training-fraction schedule ($\mathrm{SNR}_{\mathrm{train}}^2$ growing logarithmically with total $\mathrm{SNR}^2$) that reduces $100\times$ prior-width Bayes-factor sensitivity to $\sim 2\times$ while preserving hypothesis-test consistency.
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Direct hit on **G4 (Modern Statistical Inference & Bayesian Model Selection)**; broadly transferable to nested multi-component SED, spectral-line, and timing model comparisons under wide uniform priors. Candidate module: `astrolab/fractional_bayes.py` (power-likelihood fractional evidence ratios, SNR-calibrated training-fraction selector, and prior-volume sensitivity diagnostics).
- **Local CPU Feasibility**: Very high (analytic/quadrature linear-Gaussian model comparisons, power-posterior evidence evaluations, and two-decade prior-width scans run in seconds to <1 min on 1 CPU in pure NumPy/SciPy).
- **Recommendation**: ★★★★☆ (4/5)

### 3. [arXiv:2612.39174v1](https://arxiv.org/abs/2612.39174v1) — *PTABlox: joint Bayesian inference of pulsar timing and noise parameters using a delayed acceptance architecture*
- **Authors / Venue**: Golam M. Shaifullah (2026, `astro-ph.IM` / `astro-ph.HE`)
- **Core Methodological Contribution**: Two-stage delayed-acceptance block-adaptive MCMC sampler for joint inference of nonlinear deterministic pulsar timing models and correlated red noise: warm-up parameter covariance learning drives joint block proposals, a Stage 1 local quadratic log-likelihood surrogate + prior screens costly residual evaluations, and a Stage 2 exact full-likelihood Metropolis–Hastings correction preserves detailed balance and posterior credible-interval width at $0.2\%$ of reference `TempoNest` compute cost.
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Direct hit on **G4 (Modern Statistical Inference & Time-Domain GP)** while reinforcing Compact Objects & Timing. Candidate modules: `astrolab/delayed_acceptance_mcmc.py` (two-stage quadratic-surrogate delayed-acceptance Metropolis–Hastings kernel with adaptive block proposals), `astrolab/gp_time_series.py` (Fourier-basis power-law red-noise Gaussian-process timing likelihood).
- **Local CPU Feasibility**: Moderate-to-High (standalone synthetic and polynomial/Keplerian TOA + Fourier-basis GP red-noise benchmarks run in <1 min on 1 CPU in pure NumPy/SciPy; full 40-parameter EPTA DR2full TOA residual recalculation requires external `Tempo2` and ~2.85 h/chain on 1 core).
- **Recommendation**: ★★★★☆ (4/5)


---

## 2026-12-31 Supplemental Radar (Dec 29–30 Window)

*In-chat scan of newest `astro-ph.HE` (40) + `astro-ph.IM` (25) covering `2026-12-29`–`2026-12-30` after the Dec 28 Monday run.*

### 1. [arXiv:2612.49088v1](https://arxiv.org/abs/2612.49088v1) — *Impacts of the Eddington Ratio Distribution on High-Energy Neutrino and Gamma-Ray Emission from Coronae of Active Galactic Nuclei*
- **Authors / Venue**: Yu-Jia Wei, Demma Al-Fadhel, Kohta Murase (2026, `astro-ph.HE`)
- **Core Methodological Contribution**: Magnetically powered AGN-corona multimessenger population framework folding an observationally motivated $(L_X, z)$-dependent Eddington-ratio distribution into diffuse 10 TeV–PeV neutrino, cosmic X-ray background (CXB), and MeV $\gamma$-ray background integrals, quantifying $L_\nu$–$L_X$ scatter and low-$\lambda_{\mathrm{Edd}}$ sensitivity above $100\,\mathrm{TeV}$.
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Direct hit on **G1 ($p\gamma$ coronal emission)** + **G5 (Extragalactic AGN Coronae)**, pairing cleanly with `2612.39446v1` and AstroLab's population-synthesis playbook. Candidate modules: `astrolab/agn_corona_emission.py`, `astrolab/eddington_population.py`.
- **Local CPU Feasibility**: High (1D coronal radiative/neutrino spectra + redshift/luminosity/Eddington-ratio quadrature run in seconds to <1 min in NumPy/SciPy).
- **Recommendation**: ★★★★★ (5/5)

### 2. [arXiv:2612.48271v1](https://arxiv.org/abs/2612.48271v1) — *Kadane's algorithm for fast boxcar pulse detection*
- **Authors / Venue**: Dotan Gazith, Pravir Kumar, Eran Assaf, Barak Zackay (2026, *MNRAS* submitted; `astro-ph.IM` / `astro-ph.HE`; code public)
- **Core Methodological Contribution**: Linear-time $O(N)$ bias-subtracted Kadane maximum-subarray surrogate for multi-width boxcar transient searches ($1 \le w \le 128$ via one full-resolution + one $4\times$-decimated pass), matching full power-of-two boxcar injection recovery at $3.7\times$ speed over Heimdall and $+47\%$ recoveries per unit runtime over SIGPROC.
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Direct hit on **G4 (Fast Time-Domain Detection & Statistical Estimators)**, transferable across FRB, X-ray burst, and GRB light-curve transient searches. Candidate module: `astrolab/fast_pulse_search.py` (calibrated bias-subtracted Kadane detector + injection-recovery ROC/completeness benchmark).
- **Local CPU Feasibility**: Very high (pure NumPy/Numba or C-speed reference; synthetic injection-recovery benchmarks run in seconds).
- **Recommendation**: ★★★★☆ (4/5)

### 3. [arXiv:2612.46595v1](https://arxiv.org/abs/2612.46595v1) — *Optimal Statistic for Searching for Alternative Polarizations in Pulsar Timing Arrays: Distribution and Significance*
- **Authors / Venue**: Yu Hu, Ji-Ming Yu, Cheng-Gang Shao (2026, `gr-qc` / `astro-ph.IM`)
- **Core Methodological Contribution**: Exact generalized-$\chi^2$ null and signal-plus-cosmic-variance distributions for whitened frequency-domain quadratic-form Optimal Statistics (standard and minimum-variance estimators) across alternative GW polarizations, deriving calibrated exact $p$-values, false-alarm rates, and detection probabilities where Gaussian SNR approximations fail in the heavy tail.
- **Roadmap Alignment & Candidate `astrolab/` Modules**: Direct hit on **G4 (Exact Null Distributions & Frequentist Calibration)**, complementing existing `catalog_association` / `multiplicity_likelihood` statistical modules. Candidate module: `astrolab/quadratic_form_stats.py` (generalized-$\chi^2$ characteristic-function / Imhof inversion + minimum-variance optimal statistic).
- **Local CPU Feasibility**: Very high (eigenvalue decomposition + Imhof/Davies numerical inversion of generalized $\chi^2$ CDFs runs in seconds in SciPy).
- **Recommendation**: ★★★★☆ (4/5)
