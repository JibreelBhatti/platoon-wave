# Sources

One entry per source. The **key** matches the `[SRC key]` / `[VERIFY key]` tags in
`src/platoonwave/config.py`, so every constant traces back to a citation here.
This file becomes the works cited for the proposal (Dec 6) and the technical report.

Status: **checked** = opened and confirmed for this project. **to check** = confirm
before citing.

---

## Constants in `config.py`

### treiber2000 · checked
Treiber, M., Hennecke, A., & Helbing, D. (2000). Congested traffic states in empirical
observations and microscopic simulations. *Physical Review E, 62*(2), 1805–1824.
- Used for: car IDM parameters (`CAR`), v0 120 km/h, T 1.6 s, s0 2 m, a 0.73 m/s², b 1.67 m/s².
  These are the E1 baseline values.

### kesting2010 · checked
Kesting, A., Treiber, M., & Helbing, D. (2010). Enhanced intelligent driver model to access
the impact of driving strategies on traffic capacity. *Philosophical Transactions of the
Royal Society A, 368*(1928), 4585–4605. https://arxiv.org/pdf/0912.3613
- Used for: truck IDM parameters (`TRUCK`), from Table 1: v0 85 km/h, T 2.0 s, s0 4 m,
  a 0.7 m/s², b 2.0 m/s², δ 4.

### tdot2025 · checked
Tennessee Department of Transportation. (2026, revised January 15). *2025 Tennessee
Statewide Freight Bottleneck Study*. Passenger Transportation, Rail & Freight Division.
https://www.tn.gov/content/dam/tn/tdot/freight-and-logistics/grants-bid/2025-TN-SFBS_Final_20260115%20DEP%201-16-25.pdf
- Used for: Antioch segment volumes (23,288 trucks of 77,630 vehicles per day, so truck
  share ≈ 0.30). I-24 segments ranked 1–3. 10 of 25 bottlenecks involve I-24.
- Re-check the exact table and page for the Antioch numbers before citing.

### gloudemans2023 · checked
Gloudemans, D., Wang, Y., Ji, J., Zachár, G., Barbour, W., Hall, E., Cebelak, M., Smith, L.,
& Work, D. B. (2023). I-24 MOTION: An instrument for freeway traffic science.
*Transportation Research Part C, 155*, 104311. https://arxiv.org/abs/2301.11198v1
- Used for: wave speed check (waves move upstream at about 12–13 mph), testbed description
  (276 cameras, 4.2 mi, 4–5 lanes per direction).

### atri2026 · checked
American Transportation Research Institute. (2026, July). *An Analysis of the Operational
Costs of Trucking: 2026 Update*. https://truckingresearch.org/wp-content/uploads/2026/07/ATRI-Operational-Costs-of-Trucking-07-2026.pdf
- Used for: fuel cost $0.482/mi (2025 data). Total cost $2.336/mi.
- Note: this edition covers 2025 costs. Earlier notes called it "ATRI 2025", which is the
  previous edition (2024 costs, fuel $0.481/mi).

### fleetowner2026 · checked
FleetOwner. (2026). Trucking by the numbers 2026: The price of operating a fleet.
https://www.fleetowner.com/emissions-efficiency/article/55417694/trucking-by-the-numbers-2026-the-price-of-operating-a-fleet
- Used for: high fuel-price case (diesel up nearly 60% since 2025), so f_high = 1.6 × 0.482.
- Trade press. For the proposal, pair it with an EIA diesel price series if you have time.

### nacfe2016 · checked
North American Council for Freight Efficiency & Carbon War Room. (2016). *Confidence
report: Two-truck platooning*. https://nacfe.org/wp-content/uploads/2018/02/TE-Platooning-CR-FINAL-_0.pdf
- Used for: equipment cost range $1,050–2,800 per truck. Savings 4% lead, 10% follower,
  7% team. Fleets expect a 1–2 year payback. KONVOI saved no fuel in traffic.
- Re-check the exact page for the equipment cost range.

### lammert2014 · checked
Lammert, M. P., Duran, A., Diez, J., Burton, K., & Nicholson, A. (2014). Effect of platooning
on fuel consumption of Class 8 vehicles over a range of speeds, following distances, and
mass. *SAE International Journal of Commercial Vehicles, 7*(2).
https://www.nrel.gov/docs/fy15osti/62348.pdf
- Used for: savings up to 5.3% lead, up to 9.7% follower, 3.7–6.4% team
  (`ENERGY.target_team_savings`). The system disengaged on braking. The drafting-vs-gap
  curve for `energy.py` (Block E) is fitted to this paper.

### sujan2022 · checked
Sujan, V., Jones, P. T., & Siekmann, A. (2022). Characterizing the payback and profitability
for automated heavy duty vehicle platooning. *Sustainability, 14*(4), 2333.
https://www.mdpi.com/2071-1050/14/4/2333
- Used for: payback target ≤ 1.5 yr. Payback ≤ 1.5 yr needs a partner probability above
  63.1% at $500, or above 88.6% at $2,500 (diesel, extrapolated case). The lower bound of
  0.8 yr comes from a mean expected payback of about 10 months. Find that figure in the
  paper and note the page.

### epa_hub2025 · checked
US Environmental Protection Agency, Center for Corporate Climate Leadership. (2025,
January). *GHG Emission Factors Hub*. https://www.epa.gov/climateleadership/ghg-emission-factors-hub
- Used for: diesel 10.21 kg CO₂/gal, motor gasoline 8.78 kg CO₂/gal (Table 2, mobile
  combustion).
- Note: draft 1 used about 10.3 kg/gal. That figure is implied by EPA (2024) totals
  (375.6 Mt / 36.5 B gal), not a published factor. Use 10.21 from now on.

### greet · to check
Argonne National Laboratory. *GREET model, fuel specifications*.
- Used for: diesel lower heating value ≈ 128,488 Btu/gal ≈ 135.6 MJ/gal
  (`ENERGY.diesel_mj_per_gal`). Confirm before citing.

---

## Data

### wavex2025 · checked
Ji, J., et al. (2025). *WaveX: A dataset for freeway stop-and-go wave super-resolution
reconstruction* (Version 1.0) [Data set]. Zenodo. https://zenodo.org/records/17122740
- I-24 MOTION and I-24 SMART Corridor (RDS), May 17–July 17, 2024.
- The dataset asks you to cite its article: Ji, J., et al. Stop-and-go wave
  super-resolution reconstruction via iterative refinement. Get the full author list and
  venue from the Zenodo page.
- Used for: lane-1 speed field (Figure 1, virtual leaders). RDS lane check.

### ji2024vt · checked
Ji, J., Wang, Y., Gloudemans, D., Zachár, G., Barbour, W., & Work, D. B. (2024). Virtual
trajectories for I-24 MOTION: Data and tools. *2024 Forum for Innovative Sustainable
Transportation Systems (FISTS)*. https://par.nsf.gov/servlets/purl/10561816
- Used for: the virtual-trajectory method (integrate a virtual vehicle's speed through the
  speed field). Cite this in `derivations` §Data.

### nice_i24trajectory · to check
Nice, M., et al. *The I-24 Trajectory Dataset* [Data set]. Zenodo.
https://zenodo.org/record/6419937
- CAN/GPS/radar from one vehicle, May 2021. Not used in the sprint. Future Directions only.
- Confirm the year and author list on the Zenodo page.

---

## Cited in the proposal and slides (not in config)

### epa2024 · checked
US Environmental Protection Agency. (2024). *Fast facts: U.S. transportation sector
greenhouse gas emissions, 1990–2022* (EPA-420-F-24-022).
https://www.epa.gov/system/files/documents/2024-05/420f24022.pdf
- Transportation 28% of US GHG (2022). Medium- and heavy-duty trucks 23% of transport,
  413 MtCO₂e, up 76% since 1990.

### commercialmotor2019 · checked
Shiers, W. (2019, January 21). Daimler to pull plug on truck platooning. *Commercial Motor*.
https://www.commercialmotor.com/product-news/article/daimler-pull-plug-truck-platooning
- Ideal conditions about 20% of the time. Savings fell from about 4% to about 1%.

### stern2018 · checked
Stern, R. E., Cui, S., Delle Monache, M. L., et al. (2018). Dissipation of stop-and-go waves
via control of autonomous vehicles: Field experiments. *Transportation Research Part C, 89*,
205–221. https://arxiv.org/pdf/1705.01693
- One controlled vehicle dissolves ring-road waves. Fuel use down up to 42%. Slide 2.

### ameli2024 · checked
Ameli, M., McQuade, S., Lee, J. W., et al. (2024). Designing, simulating, and performing the
100-AV field test for the CIRCLES consortium. arXiv:2404.15533.
https://arxiv.org/html/2404.15533
- 100 smoothing vehicles on I-24 in 2022.

### gu_han2025 · checked
Gu, Y., & Han, L. D. (2025). *Evaluating the impacts of I-24 Smart Corridor strategies*
(Report RES 2023-18). University of Tennessee, Knoxville, for TDOT.
https://rosap.ntl.bts.gov/view/dot/89753/dot_89753_DS1.pdf
- 67 VSL signs over 17 mi, active since June 2023. Rear-end crashes down 14%. Compliance
  lowest in the fast lanes.

### cicic2019 · checked
Čičić, M., Jin, L., & Johansson, K. H. (2019). Coordinating vehicle platoons for highway
bottleneck decongestion and throughput improvement. arXiv:1907.13049.
https://arxiv.org/pdf/1907.13049
- Closest prior work: platoons as moving bottlenecks. The proposal must distinguish itself
  from it.

### choobchian2024 · checked
Choobchian, P., Zou, B., & Spearing, L. (2024). Truck platooning technology diffusion:
System dynamics with matching platform consideration. *Transportation Research
Interdisciplinary Perspectives, 28*, 101277.
https://www.sciencedirect.com/science/article/pii/S259019822400263X
- Partner-matching adoption loop. Time to 50% adoption 159 → 75 months with a platform.
- The Table 2 cost values ($15,000 conversion, $0.005/mi, 5.5%, 120 months, 8,000 mi/mo)
  are **unverified**. Don't use them until you've checked Table 2 yourself.

### tn_truck_lanes · checked
Tenn. Code Ann. § 55-8-195 (rules directing truck tractors and semitrailers to specific
lanes). Tenn. Comp. R. & Regs. 1680-10-02-.03 (truck lane restrictions).
https://law.justia.com/codes/tennessee/2021/title-55/chapter-8/part-1/section-55-8-195/
- Trucks restricted to the two right lanes on highways with three or more lanes, except
  when passing. This is why the lane-1 mismatch matters (Strategic Approach, assumptions).

### atri_bottlenecks2026 · to check
American Transportation Research Institute. (2026). *Top truck bottlenecks*.
- From earlier notes: I-24/I-40 at I-440 ranked #7, and I-24 appears 4 times in the top 100.
  Add the URL and confirm the ranks before citing.

### ipcc_ar6_syr · to check
IPCC. (2023). Summary for policymakers. In *Climate Change 2023: Synthesis Report*.
- Headline statements A.4, B.4, D.1 (used in draft 1). Confirm the statement numbers.
