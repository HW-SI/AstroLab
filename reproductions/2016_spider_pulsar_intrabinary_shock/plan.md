# Reproduction Plan — Romani & Sanchez (2016) + Roberts et al. (2014)

- **Papers**: R. W. Romani & N. Sanchez (2016), *ApJ* **828**, 7 (`arXiv:1606.03518`), paired with M. S. E. Roberts et al. (2014), *AN* **335**, 313 (`arXiv:1402.5507`)
- **Slug**: `2016_spider_pulsar_intrabinary_shock`
- **Target Status / Evidence Level**: `partial / L4`
- **Method Playbook Target**: New playbook `methods/intrabinary_shock_emission.md`

## 1. Scientific Scope & Goals

1. **Exact & Approximate 3D Swept-Back IBS Geometry + Relativistic MHD Shock Jump (`astrolab.intrabinary_shock`)**:
   - Solve both the exact implicit Cantó, Raga & Wilkin (1996) momentum-balance curve $\theta\cot\theta = 1 + \beta(\theta_1\cot\theta_1 - 1)$ and Romani & Sanchez's closed-form CRW96 Eq. (28) approximation across $\beta \in [0.05, 10]$, quantifying asymptotic opening angles and tail divergence.
   - Build 3D Archimedean-spiral swept-back IBS surface meshes with $\sin^n\theta$ ($n = 0, 2, 4$) pulsar winds, Komissarov & Lyutikov (2011) oblique MHD shock jumps ($\chi(\sigma), \delta_2, \Gamma_2$), and Bogovalov et al. (2012) slow-cooling tangential acceleration $\Gamma_\parallel(dr/r_0) = 1.2(1 + dr/r_0)$.
2. **2D Synchrotron X-Ray Skymaps, Companion Eclipses & Real 3-Pulsar X-Ray Light Curves**:
   - Synthesize full $(\phi_B, i)$ synchrotron emission skymaps and orbital X-ray light curves across $\beta \in \{0.1, 0.3, 1.0, 3.0, 10.0\}$ at $v_{\rm Rel} = 3$ and $i \in \{90^\circ, 70^\circ, 50^\circ\}$ (reproducing Fig. 2's $\beta < 1 \to \beta > 1$ phase-flip from $\phi_B = 0$-centered to $\phi_B = 0.5$-centered double peaks).
   - Independently fit/compare our 3D IBS X-ray model directly against the **3 real X-ray spider pulsar light curves** staged in `reference/`: **PSR J1959+2048** (XMM, $\beta < 1$ BW), **PSR J2129–0429** (XMM, $\beta > 1$ RB), and **PSR J2215+5135** (Chandra ACIS, $\beta = 0.5, v_{\rm Rel} = 0.28$ asymmetric single-peak RB) plus Romani & Sanchez's Fig. 6 curve.
3. **3D Roche-Lobe Companion, Direct vs. IBS Heating & Optical Light-Curve Asymmetry (`astrolab.irradiated_companion`)**:
   - Construct exact 3D Roche equipotential companion meshes with filling factor $f_1$, von Zeipel gravity darkening, limb darkening, and exact $\cos\chi$ obliquity.
   - Compute direct pulsar heating vs. swept-back IBS-mediated companion heating across $(\beta, v_{\rm Rel})$, quantifying the negative optical-maximum phase shift $\Delta\phi(v_{\rm Rel})$ (reproducing PSR J2215+5135's $\Delta\phi \approx -0.01$ at $v_{\rm Rel} \approx 0.28$ and the $\sim 1.5\text{–}2\times$ higher $L_H$ requirement of prompt IBS reprocessing vs. direct heating!).
   - Verify the PSR J2215+5135 companion evaporation timescale ($\tau_{\rm evap} \approx 135\text{–}150\,\mathrm{Myr}$), the $(1+q)$ factor audit on `ms_v1.tex` L592, the post-shock $B_{\rm IBS} \approx 20\,\mathrm{G}$ / cooling-time benchmarks, the Roberts et al. (2014) shock-flux scaling $(\dot E / d^2)(R_L / (2a))^2$, and the companion magnetic-channeling threshold $B_C$.

Status is `partial / L4` because our optical synthesis uses limb-darkened blackbody BVR passbands rather than proprietary SVO PHOENIX atmosphere tables inside ICARUS, and we fit the 3 staged X-ray light curves while comparing our optical J2215+5135 predictions to Table 1 & Fig. 4–5 parameters.

## 2. Reusable Toolkit Modules

- **New**: `astrolab/intrabinary_shock.py` (exact & approx CRW96 geometry, 3D swept-back IBS meshes, Komissarov–Lyutikov MHD jump, Bogovalov $\Gamma_\parallel$, 2D synchrotron skymaps & eclipsed orbital X-ray light curves, $B_{\rm IBS}$/cooling/Roberts shock-flux scalings).
- **New**: `astrolab/irradiated_companion.py` (binary mass function, Eggleton $R_L$, exact 3D Roche equipotential mesh, direct & IBS-mediated heating with $\cos\chi$ obliquity, limb-darkened multi-band BVR light curves, phase-shift measurement, evaporation mass-loss & magnetospheric channeling).

## 3. Planned Figures (4 Publication Panels)

1. `fig1_ibs_geometry_and_mhd_jump.png`: Exact vs. approx CRW96 shock curves across $\beta = 0.05..10$, 2D orbital-plane swept-back spirals for $v_{\rm Rel} = 0.28, 1, 3, \infty$, Komissarov–Lyutikov $\chi(\sigma)$ & $\Gamma_2(\delta_1)$, and post-shock cooling vs. flow timescale.
2. `fig2_synchrotron_skymaps_and_beta_transition.png`: 2D $(\phi_B, i)$ IBS synchrotron skymaps and $i = 90^\circ, 70^\circ, 50^\circ$ orbital X-ray light curves across $\beta \in \{0.1, 0.3, 1.0, 3.0, 10.0\}$ at $v_{\rm Rel} = 3$ (Fig. 2 analogue showing the $\beta < 1 \to \beta > 1$ phase flip).
3. `fig3_spider_xray_lightcurves_comparison.png`: Real X-ray light curves of **PSR J1959+2048** (XMM, $\beta < 1$), **PSR J2129–0429** (XMM, $\beta > 1$), and **PSR J2215+5135** (Chandra ACIS, $\beta = 0.5, v_{\rm Rel} = 0.28$ + Romani & Sanchez Fig. 6 benchmark) vs. our 3D IBS synchrotron model.
4. `fig4_roche_heating_optical_asymmetry_and_evaporation.png`: 3D Roche-lobe temperature map comparison (direct vs. swept-back IBS heating), BVR optical light curves & phase-shift $\Delta\phi(v_{\rm Rel})$ + luminosity penalty $L_{H,\rm IBS}/L_{H,\rm dir}$, and PSR J2215+5135 evaporation timescale / magnetospheric channeling threshold.
