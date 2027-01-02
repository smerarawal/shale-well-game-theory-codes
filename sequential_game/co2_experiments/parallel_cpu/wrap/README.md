# 3D monitoring and fault screening review

## Decision

Close the exploratory simulation study. Retain the numerical solver for verification. Withdraw any claim that sharing itself reduced the number of stress crossings at the same injection mass. None of these scenarios estimates actual earthquake frequency or field safety. The GPU surrogate study is separate.

## Matched mass

Batch E used six maps and four layouts per map, six injection months and two shut-in months. The new comparison preserves each private schedule until its realized cumulative delivery reaches the paired shared outcome, reducing the final request proportionally. This target is known retrospectively, so the comparison cannot be deployed as a real-time policy. Sixteen cases needed new simulator runs. Eight were already mass matched. The same single noise realization per map underlies the policies. Operator-specific mass and timing may differ.

| Measure | Private original | Private capped | Shared |
|---|---:|---:|---:|
| Average kg | 3999.39 | 3706.56 | 3706.56 |
| Average maximum buildup MPa | 0.23908 | 0.21135 | 0.21372 |
| Threshold crossings out of 456 | 36 | 28 | 28 |

Mass differences were below 0.000001 kg in every matched pair. Shared peak pressure was higher in 16 matched pairs and tied within 1 Pa in eight. The largest mean difference by map was 0.00846 MPa in Upper Ness 1. This test evaluates this specific control rule only.

## Alarm evaluation

D covers four maps, six controls and 12 monthly readings. C transfer checks use only the two maps absent from D, with three controls each. The stress ensemble has 19 initially stable synthetic states. The 64 paired noise draws reuse the same noise across controls. They do not create independent geologies. A timely alarm is strictly before the first sampled crossing. A false alert means any alarm on a noncrossing trajectory. The conditions are exploratory. The fixed rule uses six gauges, with fresh random arrays for ten candidate sites. This differs slightly from the earlier six-sensor noise draw.

| Rule on D | Timely % | False % |
|---|---:|---:|
| Six pressures at 0.08 MPa | 85.35 | 98.50 |
| Monthly change of 0.04 MPa | 63.75 | 100 |
| Known fault limits, no buffer | 33.28 | 3.02 |
| Known limits minus 0.08 MPa | 93.20 | 5.83 |
| One-step positive slope projection, 0.04 MPa buffer | 84.65 | 7.55 |
| Two consecutive buffered warnings | 39.34 | 4.85 |

The known-limit result is optimistic. Randomly substituting a different stable stress assumption half the time gives expected rates of 49.27% and 10.09%. Always substituting reduces timeliness to 5.33%. The prior files also sweep assumed probability mass on the true stress state with a 50% vote. These weights are oracle sensitivity parameters, not Bayesian posteriors or field probabilities.

With true stress limits, a common outage on days 90 and 120 reduced timeliness to 73.55%. Bimonthly sampling gave 51.99%, one-month latency 45.39%, and outage plus negative drift and latency 15.98%. Noise SD was 0.04 MPa, independent missingness 5%, total signed drift one noise SD. These repeat or perturb previous exploratory settings.

All 45 pairs among ten locations were ranked on three D maps by timely rate minus false rate. Nearest gauge pressure approximates each fault pressure. Coordinates in feet are wells A and B (indices 0,1), four probes in fault_xyz_ft.csv (2–5) and four interior sites (6–9, see monitor.py). The pooled four held-out D folds gave 94.96% for optimized pairs versus 94.30% for well gauges. On two separate C maps, the D-selected pair (B plus site 7) gave 80.63% versus 81.09% for well gauges. No consistent relocation benefit. The reference stress thresholds are assumed known for this comparison.

## Instrument scope

Pressure probes use interpolated 3D fields. Distributed vertical readings are pressure changes and spans at one column. They cannot be interpreted as DAS strain or acoustic signals. Gas columns and saturation footprints are targets for time-lapse monitoring, not seismic amplitudes. No thermal model is present for DTS. No displacement model is present for InSAR. The passive event sweep assumes each threshold crossing emits one detectable event with illustrative efficiencies of 50%, 75% or 100%. That idealization only detects the crossing at or after occurrence. It contains no waveforms, magnitude, location error or precursor model.

Physical.csv uses three vertical columns per D case. The cell-scale electrical resistivity index is (1−gas saturation) raised to minus n with illustrative n = 1, 2, 3. It excludes electrode and inversion physics. At day 180, the median peak index at n=2 was 1.029 at A, 1.053 at B and 1.066 at the middle column. The point-cell gravity calculation uses only the phase substitution density difference (650−1030 kg/m³), porosity and Newtonian vertical attraction. At the middle station the median signal was −0.01791 microGal at 48 ft above the model roof and −0.000825 at 480 ft. Neither height is a site depth. No total mass redistribution, background, resolution, or detectability claim is included.

Sources for measurement context and the resistivity relationship:
- [Ketzin geophysical monitoring review](https://www.sciencedirect.com/science/article/pii/S092041051530214X)
- [US DOE NETL monitoring manual](https://netl.doe.gov/sites/default/files/netl-file/BPM-MVA-2012.pdf)

## Economic sensitivity

We enumerated all pure equilibria using the previous normalized payoffs. The 36 positive-fee games cross six maps, two fees and three exposure penalties. No game admitted mutual transmission under voluntary payment or half reimbursement. Full reimbursement allowed mutual transmission in 36/36 but none required it across all equilibria. An exploratory bonus of 0.01 above reimbursement made mutual transmission universal. The mandate mechanically requires transmission. Excluding transfers, the best mandate equilibrium beat the best private-only equilibrium in zero of 54 games across all fees. This does not value benefits outside the assumed payoffs.

For brine removal the maximum variable spend per additional cubic metre is (extra injected kg × net value per kg + reduction in crossing fraction × assigned exposure cost − incremental fixed costs) / additional m³. Pooling four maps, before exposure value and fixed costs, the 50% target earns the equivalent of 6.63 kg per m³ and the 100% target 3.38 kg per m³. All meaningful extra injection came from challenging 11. Going from 50% to 100% requires another 15.90 m³ for effectively zero additional CO₂ and four fewer modeled crossings. No disposal price or field producer performance is assumed.

## Reproduction

Run from the parallel CPU workspace with extracted C and D archives at full/C and full/D, E at output/E, cpu_suite.npz here and in input/ (or original CPU_suite_input.zip in input/), CO2_E.ipynb here and these scripts in wrap/. Run monitor.py, economics.py and physical.py. Run match.py with worker arguments 0,1,2,3 then compare.py. Each completed pair is saved. Use an empty wrap output directory after any change of inputs. Only these derived files are included. The CPU files are independent of the GPU output.
