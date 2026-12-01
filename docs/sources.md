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

### wilson2011 · checked
Wilson, R. E., & Ward, J. A. (2011). Car-following models: fifty years of linear stability
analysis – a mathematical perspective. *Transportation Planning and Technology, 34*(1), 3–18.
- Used for: the string-stability criterion m ≥ 0 (paper §Linear string stability).

### sugiyama2008 · checked
Sugiyama, Y., et al. (2008). Traffic jams without bottlenecks – experimental evidence for the
physical mechanism of the formation of a jam. *New Journal of Physics, 10*(3), 033001.
- Used for: the original ring-road experiment with real drivers (paper §Ring-road validation).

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
- **Savings on a closed track (p. 39, §3.1.2):** about 4% lead, 10% follower, 7.0% pair average,
  at 40–50 ft and about 60 mph. Used as the high end of `savings_coupled` (7%).
- **Real-world adjustment (p. 45, §3.1.8):** a reduction of about a quarter, giving about
  3% lead and 7.5% follower. Applying a 75% platooning share to the result gives "on the order
  of 4%". **That 4% already contains an uptime assumption. Do not use it as a per-coupled-mile
  saving.** Per coupled mile, the quarter-reduced pair average is 7.0% × 0.75 = 5.25%
  (`savings_coupled`).
- **Payback calculator (p. 59), the source of several constants:**
  - 110,000 mi/yr per tractor (`annual_miles`), 7 mpg, $3.00/gal
  - savings while following 7.5%, while leading 3%, 50/50 split
  - installed cost $1,050 (platooning-specific, `equipment_cost`) or $2,800 for fleets without the
    enabling technology (adds $1,500 collision avoidance and $250 adaptive cruise control)
  - recurring costs per truck: $200 subscription (`coordination_cost_per_yr`), $50 maintenance and
    $50 training (`hassle_cost_per_yr`), driver incentive $0.0075 per platooned mile
    (`coupled_mile_cost`), and $500/yr repair and insurance savings in scenario 1 only
  - results: payback of 23.4, 13.4 and 24.0 months for scenarios 1–3 (75%, 75% and 50% of miles
    platooned). `tests/test_economics.py` reproduces all three.
- The report does not state a separate fleet payback expectation. The "1–2 years" in earlier
  notes was this calculator's output, not a stated requirement. Use Sujan et al. for P_req.
- Other: KONVOI saved no fuel on public highways in traffic. Peloton's on-highway test at 64 mph
  and 36 ft found 4.5% lead and 10.0% follower (p. 31). Page numbers are as the PDF prints them.

### lammert2014 · checked
Lammert, M. P., Duran, A., Diez, J., Burton, K., & Nicholson, A. (2014). Effect of platooning
on fuel consumption of Class 8 vehicles over a range of speeds, following distances, and
mass. *SAE International Journal of Commercial Vehicles, 7*(2).
https://www.nrel.gov/docs/fy15osti/62348.pdf
- Track tests at 55–70 mph, following distances 20–75 ft, gross weights 65,000 and 80,000 lb.
  Lead truck 2.7–5.3%, trailing truck 2.8–9.7%, team 3.7–6.4%. The best team result was at
  55 mph, 30 ft, 65,000 lb. Used for the low end of `savings_coupled` (3.7%), the check target
  `ENERGY.target_team_savings`, and `V_REF` (65 mph is inside the tested range).
- **Variable-speed test:** no statistically significant difference from baseline for either
  truck or the team. This supports the project's premise that savings disappear in
  non-steady traffic.
- The system disengaged on braking. The drafting-vs-gap curve for `energy.py` (Block E) is
  fitted to this paper.

### sujan2022 · checked
Sujan, V., Jones, P. T., & Siekmann, A. (2022). Characterizing the payback and profitability
for automated heavy duty vehicle platooning. *Sustainability, 14*(4), 2333.
https://www.mdpi.com/2071-1050/14/4/2333
- **Where P_req comes from.** Section 1 reports, from the ATRI survey for the FHWA Driver
  Assistive Truck Platooning (DATP) study, that fleet respondents expected a mean payback of
  18 months and owner-operators a mean of 10 months. These give `payback_required_yr` = 1.5 yr
  (base) and 0.8 yr (low case). They are survey means, not hard requirements, and they come
  through Sujan et al. as a secondary source. The primary ATRI/FHWA report (Sujan refs. 25–27) has not
  been opened. Find it before the final proposal.
- Sujan et al. use "payback of 1.5 years or less" as their own benchmark (Sections 4.1 and 7) and
  call it "NA market expectations", but give no source for it there. The match with the 18-month
  fleet mean in Section 1 is likely but is not stated in the paper.
- Their results: payback of 1.5 years or less needs a platooning-partner probability above 63.1%
  at a $500 technology price, or above 88.6% at $2,500, in the diesel case extrapolated beyond
  their modeled range.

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

## peloton2019
Peloton Technology (2019), "Driver-Assistive Truck Platooning", Mobility21 UTC Mobility Summit slides.
https://mobility21.cmu.edu/wp-content/uploads/2019/05/boyd.pdf
- Platoons "dissolve automatically below 40 MPH"; operational domain: multi-lane, divided, limited-access highways in moderate or low traffic.
- Used for: PLATOON.v_off = 40 mph (base).

## peloton_tops
Peloton Technology, "Teamwork for Freight Safety & Efficiency", slides hosted by UW-Madison TOPS Lab (uploaded 2019).
https://topslab.wisc.edu/wp-content/uploads/2019/10/Truck-Platooning_Peloton-Technology.pdf
- Earlier statement of the same rule with "below 35 MPH".
- Used for: v_off sensitivity case (35 mph).

## fdot_datp
Florida DOT (n.d.), "Driver Assistive Truck Platooning: Considerations for Florida State Agencies".
https://fdot.gov/docs/default-source/legislative/documents/datp.pdf
- Peloton sets the target inter-vehicle distance between 36 and 80 feet depending on its operational design domain.
- Used for: PLATOON.h_aero = 0.84 s (80 ft at 65 mph); cross-check of h = 0.6 s (~0.4-0.8 s at 65 mph).

## fhwa_datp
Noblis Inc. (2022), "Truck Platooning Early Deployment Assessment - Independent Evaluation: Expanded Analysis Plan", FHWA-JPO-22-962.
https://rosap.ntl.bts.gov/view/dot/64246
- Time gaps of 1.1-1.9 s in ACC mode and 0.6-1.8 s in CACC mode.
- Used for: ABSORBER.t_min = 1.1 s; PLATOON.h = 0.6 s.

## path_cacc_conops
Nowakowski, Shladover, Lu, Thompson, Kailas (2015), "CACC for Truck Platooning: Operational Concept Alternatives", California PATH.
https://path.berkeley.edu/wp-content/uploads/2024/11/cacc_truck_platooning_conops_v10.pdf
- Cut-ins by unequipped vehicles "nearly unavoidable, even at following time gaps of 0.6 s"; KONVOI cut-ins negated most expected fuel gains.
- Used for: qualitative support for the cut-in model (Section 7); no quantitative rate.

## path_cacc_final
Shladover et al. (2018), "CACC for Partially Automated Truck Platooning: Final Report", California PATH.
https://path.berkeley.edu/wp-content/uploads/2024/11/cacc_truck_platooning_finalreport.pdf
- The longest time-gap settings "tended to encourage cut-ins by other vehicles".
- Used for: direction of the cut-in rate (increasing with gap).

## zhang2025vsldata
Zhang, Zhang, Quinones-Grueiro, Barbour, Biswas, Work (2025), I-24 VSL operation data set, Zenodo, doi:10.5281/zenodo.16376854.
- 67 VSL controllers, both directions, 9 Mar 2024 - 9 Sep 2025, ~30 s updates; posted limits 30-70 mph in 10 mph steps.
- Gotcha: write_time carries a spurious -05:51 offset (LMT); use wall-clock time, never convert to UTC.
- Used for: Section 7 VSL finding; Block J comparison of posted vs detector speeds.

## doe_idle
U.S. DOE, AFDC heavy-duty idling fact sheets (2012-2015) and VTO "Fuel Consumption at Idle" (Argonne worksheet).
https://afdc.energy.gov/files/u/publication/hdv_idling_2015.pdf ; https://www.energy.gov/node/1017831
- Heavy-duty truck idling: about 0.8 gal/h.
- Compact 2.0 L sedans: 0.16-0.17 gal/h at idle; a 4.6 L large sedan about twice that.
- Used for: ENERGY.idle_gal_per_h = 0.8 (truck); 0.2 gal/h for the midsize car (between the compact and large-sedan values).
---

## Added for Sections 11-14 (December 2026)

Keys match `paper/refs.bib`. "checked" = the cited value was seen on the source page; "to check" = the source is right but the exact value or page was not seen this round.

### tdot_ramps · checked
Tennessee Department of Transportation (2014). *I-24 Multimodal Corridor Study: Final Report Executive Summary*.
https://www.tdot.tn.gov/PublicDocuments/I-24CorridorStudy/I-24FinalReportExecutiveSummary-031814.pdf
- The corridor runs from the Kentucky border to I-75, about 185 miles. With I-24 meeting I-40 at Exits 52 B/A (AARoads), Nashville to Chattanooga is 185 - 52 = 133 mi (`corridor_mi`).
- Key name kept from config.py; the entry is the corridor study, not TDOT's ramp diagrams.

### aaroads_i24 · to check
AARoads. *Interstate 24 (Tennessee) highway guides*, citing TDOT 2017 counts. https://www.aaroads.com/guides/i-024-tn
- Used for: two-way AADT 35,740 at Exits 143-152 (2017). The exit 52 junction with I-40 was confirmed on the Smyrna-to-Nashville page; the 35,740 figure was not re-found this round. Confirm the page before final submission.

### fhwa_tc3 · checked
FHWA, *Highway Statistics 2007*, Table TC-3: Percentage Distribution of Traffic Volumes and Loadings on the Interstate System.
https://www.fhwa.dot.gov/policyinformation/statistics/2007/tc3.cfm
- Rural Interstates: all combination trucks 18% of volume in 1990 (the series runs 18-22% in the early 1990s). Low end of `truck_share`.

### mafc_i24 · checked
Mid-America Freight Coalition. *Interstate 24 corridor profile*. https://midamericafreight.org/?p=2353
- I-24 in Illinois and Kentucky (131 mi): truck VMT 28.74% of VMT in 2007. High end of `truck_share`.

### lammert2018 · checked
Lammert, M. P., Bugbee, B., Hou, Y., Mack, A., et al. (2018). Exploring telematics big data for truck platooning opportunities. *SAE Technical Paper 2018-01-1083*. https://doi.org/10.4271/2018-01-1083
- 57,000 Volvo trucks, 210 million miles: 63% of miles at platoon-amenable speeds; 55.7% of classifiable miles platoonable once nearby partners are required (`platoonable_share`).

### fhwa_fff2013 · checked
FHWA, *Freight Facts and Figures 2013*, Table 3-16: Maximum Posted Speed Limits on Rural Interstates.
https://ops.fhwa.dot.gov/freight/freight_analysis/nat_freight_stats/docs/13factsfigures/table3_16.htm
- Tennessee: 70 mph for trucks and cars (follower headroom above 65 mph is at most 5).

### ccj2022 · checked
Commercial Carrier Journal (2022, updated May 4). Majority of fleets use speed limiters, capped upwards of 70 mph.
https://www.ccjdigital.com/regulations/article/15291428/most-fleets-using-speed-limiters
- Poll: nearly 23% limited to 65 mph or less, 26.4% to 66-70, 23.4% above 70, 27.5% no limiter (`headroom_probs` 0.23 / 0.26 / 0.51). A reader poll, not a random sample.

### ttnews2025 · to check
Transport Topics (2025). *Top 100 For-Hire Carriers*. https://www.ttnews.com/for-hire/rankings/2025
- Tractor counts of the largest carriers, used for "the largest fleets are about 0.6% of the national tractor fleet" behind `large_share_range`. Recompute the 0.6% from the table before citing it as a number.

### tdot_bottleneck2022 · to check
Tennessee Department of Transportation (2022). *2022 Tennessee Statewide Freight Bottleneck Study*.
https://tn.gov/content/dam/tn/tdot/freight-and-logistics/Final%20Bottleneck%20Analysis%2011-8-22.pdf
- Used for: the 7.4-mi Chattanooga bottleneck in `congested_mi`. Confirm the segment length in Table 1.

### ooida_facts · checked
OOIDA Foundation. *Owner-operator and professional employee driver facts*.
https://www.ooida.com/foundation/research/owner-operator-and-professional-employee-driver-facts/
- About 350,000 owner-operators registered in the US (numerator of `owner_operator_share`).

### oliverwyman2025 · checked
Oliver Wyman (2025, September). *The future of US trucking: why owner-operators are key*.
https://www.oliverwyman.com/our-expertise/insights/2025/sep/future-us-trucking-why-owner-operators-are-key.html
- 2.1 million active freight tractors (FMCSA census; excludes zero-tractor, non-freight and government carriers). Denominator of `owner_operator_share`.

### ooida2022 · to check
OOIDA Foundation (2022). *2022 Owner-Operator Member Profile Survey*. https://www.ooida.com/wp-content/uploads/2022/05/2022-Owner-Operator-Survey.pdf
- Used for: trucks 12 years old on average; AEB about 10%, adaptive cruise about 20% (pp. 28, 49) -> `oo_older_share`. The PDF was found; the page numbers were not re-read this round.

### ensemble · checked
ENSEMBLE consortium (2022). *Multi-brand truck platooning: together a reality* (brochure).
https://clepa.eu/wp-content/uploads/2022/03/Ertico-ENSEMBLE-digital-brochure-final-HQ_compressed-1.pdf
- Horizon 2020 project, total budget EUR 25 million, June 2018 to March 2022, 19 partners.

### fhwa_tod · checked
FHWA (1998). *Understanding traffic variations by vehicle classifications*. TechBrief FHWA-RD-98-117. https://highways.dot.gov/media/8271
- "Through-trucks": flat time-of-day pattern for long-haul traffic; "business-day trucking": single daytime peak for locally destined traffic. Basis for the flat (base) and business-day profiles.

### epa_car · checked
US EPA. *Greenhouse gas emissions from a typical passenger vehicle*. https://www.epa.gov/greenvehicles/greenhouse-gas-emissions-typical-passenger-vehicle
- 4.6 t CO2 per year (car equivalents in Sec. 12).

### epa_scc2023 · checked
US EPA (2023). *Report on the social cost of greenhouse gases*. https://www.epa.gov/environmental-economics/scghg
- $190/t CO2 for 2020 emissions, 2% near-term discount rate, 2020 dollars.

### epa_learning2016 · checked
US EPA (2016). *Cost reduction through learning in manufacturing industries and in the manufacture of mobile sources* (EPA-420-R-16-018).
- Mobile-source progress ratio 84.3% (95% CI 83.9-84.8%); range across studies 70-98%; no separate heavy-duty estimate.

### fhwa_vm1_2024 · checked
FHWA. *Highway Statistics 2024*, Table VM-1. https://highways.dot.gov/sites/fhwa.dot.gov/files/highway_statistics_2024_vm1.pdf
- Combination trucks 2024: 3,482,896 registered; 192,520 M miles; 27,066 M gallons; Interstate 59,367 M rural + 49,968 M urban miles.

### epa_dera2025 · checked
US EPA (2026). *2025-2026 DERA State Program Guide* (EPA-420-B-26-038). https://www.epa.gov/system/files/documents/2026-09/420b26038.pdf
- About $27 million anticipated for the state program, subject to appropriations.

### mde_dera · checked
Maryland Department of the Environment. *Diesel emissions reduction grants*. https://mde.maryland.gov/programs/Air/MobileSources/Pages/DieselRetrofitProjects.aspx
- Idle-reduction grants up to 50% of cost, at most $3,000 per truck.

### circles_doe · checked
ITS Berkeley. *CIRCLES project kicks off multi-campus traffic smoothing study*. https://its.berkeley.edu/node/912
- $3.5 million DOE cooperative research agreement (Vehicle Technologies Office, EEMS).

### boretti2013 · checked
Boretti, A. (2013). Analysis of the regenerative braking efficiency of a latest electric vehicle. *SAE Technical Paper 2013-01-2872*.
- Propulsion efficiency approaches 90%; round-trip regenerative braking efficiency reaches 70% (r = 0.7).

### armenta2023 · checked
Armenta-Deu, C., & Cortes, H. (2023). Analysis of kinetic energy recovery systems in electric vehicles. *Vehicles, 5*(2), 387-403. https://doi.org/10.3390/vehicles5020022
- BMW i3 regenerative braking system efficiency averaged 60.1% (x ~0.88 battery-to-wheels -> r = 0.5).

### ev_review2025 · checked (preprint)
*Battery electric vehicle energy efficiency: systematic review and meta-analysis of enabling technologies* (2025). Research Square preprint, not peer reviewed. https://doi.org/10.21203/rs.3.rs-7756753/v1
- Real-world regeneration recovers 15-60% of braking energy (x ~0.88 -> r = 0.15). Authors not retrieved; replace with a peer-reviewed source if one turns up.

### caltrans_vtts · checked
Caltrans (2026). *Cal-B/C and federal comparison of value matrix*, citing USDOT value-of-travel-time guidance.
- Federal value for local personal travel: $21.80 per person-hour (2024 dollars).