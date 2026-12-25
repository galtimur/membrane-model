# Lit search: lipid tail ends (terminal methyls) near pore rims / edges / stalks / micelles
Started 2026-11-28 18:31 CET

## Notes (incremental)

### Hu, Sinha, Patel, Langmuir 31, 6615 (2015), doi:10.1021/la504049q (PMC4934177)
- MARTINI, 18 lipids, umbrella sampling with Tolpekina density OP. Shows 2D r-z number density maps rho(r,z) of whole lipid per window (Fig. 2) but NOT resolved by terminal bead in main text. Text: rim decorated with headgroups, tails shielded. Not useful for tail-end question specifically.

### Jiang, Bouret, Kindt, Biophys J 87, 182 (2004), doi:10.1529/biophysj.103.031054 — DMPC/POPE ribbon edge (atomistic)
- Line tension DMPC ~10-30 pN, POPE 57+-10 pN. Area per headgroup at edge +50%; headgroup mobility ~10x; only a small increase in gauche defects in tails at edge. (full text blocked by PMC captcha; tail-end details still to check)
- (full text read) Ribbon edge of DMPC (Berger UA, PME): area per headgroup ribbon edge 95-109 A^2 vs ribbon centre 61-70 and intact bilayer 59-60 A^2 (Table). Authors note hemicylinder with radius = half thickness at constant lipid volume would need x2 the area; observed x1.6. With PME, the edge BULGES (is thicker than the ribbon middle), which lowers area/headgroup by raising the rim radius. Ribbon midsection is thinner than an intact bilayer. Tail conformation: order parameter not used at the rim; gauche fraction at edge only +3-10% (DMPC), +30% POPE (possibly unequilibrated). Flip-flop across edge ~18 ns. No terminal-methyl maps reported.

### Wang, de Joannis, Jiang, ..., Kindt, Biophys J 95, 2647 (2008), doi:10.1529/biophysj.108.131409 (PMC2527244) — mixed DMPC/DDPC/HMPC ribbons + buckled bilayers, atomistic MCMD
- Short-tail lipid enriched at ribbon edge; asymmetric-tail HMPC more edge-active. Line tension 15-40 pN.
- "Tail alignment factor" (cos of angle between carbonyl->terminal-methyl vectors of the two chains): HIGHER (less splay) on convex (positively curved, micelle-like) surfaces, substantially LOWER (more splay) on concave surfaces. -> On a convex rim, the two chains of one lipid stay parallel; chain-end spread is achieved by whole-molecule tilt/length, not by intramolecular splay.

### Leontiadou, Mark, Marrink, Biophys J 86, 2156 (2004), doi:10.1016/S0006-3495(04)74275-7 (PMC1304067) — DPPC GROMOS/Berger, tension-stabilized pores
- Hourglass/toroidal pore; pore "region I" = +-0.85 nm from centre. Only water/lipid densities along z, no tail-end analysis. Lipids in small pores "quite disordered". Line tension ~3e-11 N. No terminal-methyl information.

### Bennett, Sapay, Tieleman, Biophys J 106, 210 (2014), doi:10.1016/j.bpj.2013.11.4486 (PMC3907245)
- DLPC/DMPC/DPPC (Berger) pore free energies 17/45/78 kJ/mol; "disordered toroidal shape". Only z-density profiles of water and phosphorus; no tail-end/rim data.

### Rivel, Biriukov, ... (Martinez-Seara group?), J Chem Inf Model 65, 908 (2025), doi:10.1021/acs.jcim.4c01960 (PMC11776052)
- Observed: avg density of DISTAL tail carbons (flat bilayer) positively correlates with pore lifetime (SI Fig. S6); motivated a CV based on local depletion of tail density. Pore radius measured to closest tail heavy atom. Indirect.

### Starke, Allolio, Hub, PNAS Nexus 4, pgaf033 (2025), doi:10.1093/pnasnexus/pgaf033 (PMC11879431)
- Toroidal pore "characterized by tilted lipid arrangements along the pore rim"; cholesterol depleted from rim; line tension set by intrinsic curvature. No tail-end maps found in main text.

### Mirjanian, Dickey, Hoh, Woolf, Stevens, J Phys Chem B 114, 11061 (2010), doi:10.1021/jp1055182 (PMC2929012) — CG vesicle fusion
- Radial density of DOPC small vesicle: tail-end density narrow, peaked in bilayer middle, BUT nonzero within the OUTER headgroup region. Fraction of tail ends in contact with water: planar DPPC 0.031, planar DOPC 0.061, higher in tiny vesicles (outer leaflet). Splayed lipids: 18% of tail-end pairs (within a lipid) separated by >20 A; max 39.6 A.

### Marrink & Tieleman, Biophys J 83, 2386 (2002), doi:10.1016/S0006-3495(02)75252-1 — monoolein cubic->hexagonal, atomistic
- "In the fusion intermediates, no voids were observed where the fusing monolayers meet." Stalk more disordered than idealized continuum shapes.

### Jiang, Wang, Kindt, Biophys J 98, 2895 (2010), doi:10.1016/j.bpj.2010.03.042 (PMC2884235) — atomistic (Berger) DMPC/DHPC ribbons and PERFORATED bilayers (pores)
- DHPC enriched at ribbon and pore edges, excess ~3 nm^-1.
- KEY: C-H order parameters lower in pore-containing bilayers (lipids aligned perpendicular to bilayer normal contribute negatively). "The effect of the pore on DMPC order parameter is more pronounced for carbons nearer the headgroup; the ends of the tails apparently extend far enough away from the pore rim that they adopt orientational distributions similar to tail ends in the intact bilayer." => chain ends near pore rim behave bulk-like; perturbation localized near head end (consistent with fan-like toroidal packing where the tail end region is less affected).

### Akimov, Volynsky, Galimzyanov, Kuzmin, Pavlov, Batishchev, Sci Rep 7, 12152 (2017), doi:10.1038/s41598-017-12127-7 (Part I) — Slipids, DOPC/POPC/DMPC pore closure
- MD: as pore shrinks, polar-atom density at pore edge decreases; at r ~0.1 nm a water cylinder lined exclusively by hydrophobic chains (hydrophobic defect). Edge hydrophobicity S_phob(r) increases with decreasing r with strong noise at r_L~0.5 nm. Theory assumes locally incompressible hydrophobic part; no tail-end maps.

### Bubnis & Grubmueller, Biophys J 119, 2418 (2020), doi:10.1016/j.bpj.2020.10.037 (PMC7822740) — atomistic poration, committor analysis
- Used CVs on terminal tail carbons (CT): radial (in-plane) depletion of 20 CT atoms around pore axis. CT-based CVs have weaker committor predictive power (R^2~0.35) than headgroup N/P axial merger (R^2=0.67); phi_CT "primarily captures in-plane radial depletion of lipid tails" and is better for pore expansion than nucleation. Implication: tail-end (CT) lateral depletion around pore precedes/accompanies pore but does not mark the transition state.

### Boeckmann, de Groot, Kakorin, Neumann, Grubmueller, Biophys J 95, 1837 (2008), doi:10.1529/biophysj.108.129437 (PMC2483751) — electroporation POPC; no hydrophobic pore seen; tail-end data not reported.

### Ting, Awasthi, Mueller, Hub, Phys Rev Lett 120, 128103 (2018), doi:10.1103/PhysRevLett.120.128103 (OSTI green OA 1429498) — CHARMM36 (+Slipids check) and SCFT CG; chain-coordinate PMFs
- Prepores metastable for DLPC, DMPC (short saturated / large head volume fraction); unstable for DPPC, POPC, DOPC. Barrier to reseal prepore 1-5 kT; forward 10-20 kT.
- SI Fig. S4 (viewed myself, rendered from PDF): r-z mass density maps (kg/m^3) of head groups, ALL tail atoms, and water for thinned / transition (hydrophilic stalk) / prepore states (DMPC atomistic). Tail density in the core is fairly uniform ~700-850 kg/m^3; a faint lower-density horizontal band at z~0 (the usual bilayer-centre methyl trough) is visible in the flat part and appears to persist toward the rim; at the rim the tail region terminates as a rounded semicircular front (radius ~1.3-1.5 nm, front at r~0.7-0.8 nm) with a smooth decay over ~0.3-0.5 nm into the headgroup shell. No conspicuous void/hole in tail density at the rim (my visual reading; the maps are for all tail atoms, not terminal CH3). Headgroup density at the rim (prepore) has an elevated spot near z=0 (dense headgroup lining at the pore waist).
- Membrane-thinning stage: headgroups accumulate and core thins before the water needle and hydrophilic stalk form.

### Kasson & Pande, Biophys J 86, 3744 (2004), doi:10.1529/biophysj.103.029652 (PMC1304275) — atomistic DMPC "gapped" bilayer -> edges micellize within ~2 ns
- Carbon density profiles at different distances from the gap: NO increase in density near the gap ("tail packing does not become more dense").
- Tail-group vector length (end-to-end of hydrocarbon tail): gapped 11.80 A vs ungapped 11.79 A — no difference; no correlation of tail length with distance from edge (Fig. 4). => chains are NOT systematically stretched or compressed at the rim (on ns timescale).
- Edge bulging: bilayer width (P-P) near edge 32.3 A vs control 29.7 +- 3.9 A; "bulging of bilayer ends may help solve the packing problem created by micellization". Faster C-C relaxation near edges (more flexible tails). S_CD hard to define at curved edge.

### Daoulas & Mueller, Soft Matter 9, 4097 (2013), doi:10.1039/c3sm00098b — 3D SCFT of stalk, solvent-free compressible CG model (agrees with particle simulations)
- "at the interstitial positions in the hydrophobic bilayer, above and below the stalk, the density drops slightly. The amphiphiles must significantly stretch to fill the volume at these positions and in a compressible model the drop of the density relieves some conformational frustration."
- Fig. 2 (viewed): conditional distribution of the hydrophobic chain END for a molecule whose A-B junction sits next to the stalk: a large, elongated cloud extending deep into the stalk (strong tilt + stretching, broad fluctuations), vs a compact cloud for a molecule in the unperturbed bilayer. Fig. 1: total density map; slight density deficit at the interstices (colour map 0-1.2 normalized).
- => Interstices are filled by stretched/tilted chains with a small density deficit, not by an empty void; tail ends from one monolayer reach far across the mid-surface of the unperturbed geometry.

### Kozlovsky & Kozlov, Biophys J 82, 882 (2002), doi:10.1016/S0006-3495(02)75450-7 (theory)
- Hydrophobic interstices (Turner & Gruner) where differently curved monolayers meet; tilt + accompanying chain stretch fill the voids; no vacuum. (theory only)

### Smirnova, Risselada, Mueller, PNAS 116, 2571 (2019), doi:10.1073/pnas.1818200116 (PMC6377489) — string method, MARTINI, density of hydrophobic beads as collective OP
- Transition state: ~66% configurations are a single splayed lipid with one tail in each bilayer; rest are solvent-exposed tails of few lipids. Membrane thinning around the base of stalk and stalk-barrier state = region of "large packing frustration"; TMDs partition there.

### Smirnova, Marrink, Lipowsky, Knecht, JACS 132, 6710 (2010), doi:10.1021/ja910050x — MARTINI POPC low hydration: prestalk transition state with solvent-exposed tails (full text not accessed).

### Flat-bilayer reference for tail-end spread
- Wiener & White, Biophys J 61, 428 (1992), doi:10.1016/S0006-3495(92)81848-9 (PMC1260258), X-ray+neutron joint refinement, DOPC 66% RH: terminal methyl distribution = Gaussian with 1/e half-width 2.95 +- 0.28 A at the bilayer centre; "substantial mixing of the methyls and methylenes in the bilayer center"; methyl volume 57.2 +- 3.6 A^3, methylene 27 +- 1 A^3 at bilayer centre — packing same as bulk liquid alkane (i.e., no density deficit at the methyl plane in volumetric terms: CH3 ~ 2 CH2). Note simulations of that era predicted broader distributions.
- Dill & Flory, PNAS 78, 676 (1981), doi:10.1073/pnas.78.2.676 (PMC319862), lattice theory of micelles: chain ends nonuniformly distributed, maximal incidence ~midway between centre and surface; crowding near core centre imposes order; disorder gradients in inner/outer half-bilayers of small vesicles differ.
- Xiang, Biophys J 65, 1108 (1993), doi:10.1016/S0006-3495(93)81156-1 (PMC1225828): free-volume probability rises toward the mid-plane (pre-exponential factors 0.012/0.00039 A^-3 in ordered region -> 0.049/0.0067 A^-3 at mid-plane) — bilayer centre has more free volume (flat bilayer).

### West, Ma, Chung, Kindt, J Phys Chem A 117, 7114 (2013), doi:10.1021/jp400371k (PMID 23556409) — ribbons, several force fields (abstract only)
- DOPC edge tension 45 +- 2 pN with three force fields (>50% above experiment). Saturated-tail lipids (C12-C16) show LOCAL THICKENING near the edge "producing denser packing that correlated with lower line tensions"; monounsaturated (C14-C18) show little/no thickening. Gel DPPC ribbon: headgroups tilt toward nearer edge (herringbone).

### Risselada & Marrink, PCCP 11, 2056 (2009), doi:10.1039/b818782g — MARTINI liposomes 15-20 nm diameter (abstract via cgmartini.nl)
- Curvature induces membrane thinning. Inner (concave) leaflet: tight, dehydrated headgroups, fairly disordered tails. Outer (convex, micelle-like) leaflet: opposite; tails MORE LIKELY TO FOLD BACK toward the interface (tail ends reach head region). Outer-leaflet tails relax more slowly. DLiPC (polyunsaturated) backfolds -> favours outer leaflet.

### Micelles (tail ends reach the surface)
- Cabane, Duplessix, Zemb, J Physique 46, 2161 (1985), doi:10.1051/jphys:0198500460120216100: SANS with omega-CD3-labelled SDS: N=74, core radius 18.4 A, <1 water/SDS in core; "the chain ends (omega) are not concentrated near a centre of the micelle, and the gamma methylene groups do not remain in a spherical shell" (abstract).
- Bruce, Berkowitz, Perera, Forbes, J Phys Chem B 106, 3788 (2002), doi:10.1021/jp013616z: all-atom SDS 60-mer, 5 ns: some terminal methyls reach the micelle surface (exact fraction not retrieved). Companion JPCB 106, 10902 (2002): water penetration restricted to headgroup region; ~12 A water-free core.
- MacKerell, J Phys Chem 99, 1846 (1995), doi:10.1021/j100007a011 (? DOI unverified): SDS micelle interior void of water, chain dynamics slower than dodecane.
- Dill & Flory 1981 (above): chain ends maximal ~midway between centre and surface.
- Triton X micelles MD (PMC10146536, 2023): tail C atoms widely distributed from COM to surface, multimodal.

### Leads not pursued
- Peptide-stabilized pores (out of scope: lipid-only pores were the target).
- Not accessed (paywalled or bot-protected): Wohlert et al. JCP 2006, Awasthi & Hub JCTC 2016, Hub JCTC 2021, Smirnova 2010 full text, Risselada 2009 full text, Tieleman DPC micelle 2000, Bogusz OG micelle 2000, Siuda & Tieleman 2015 nanodisc details, Tahir et al. BBA 2016 (tail protrusions vs curvature).

## Synthesis (2026-11-28)
1. No MD paper found that reports a dedicated r-z density map of TERMINAL CH3 around a lipid-only toroidal pore. The closest: Ting 2018 SI Fig S4 (all-tail-atom density, atomistic DMPC prepore: rounded tail front, no visible hole, faint bilayer-centre trough continuing toward rim); Jiang 2010 (S_CH near pore: perturbation strongest near the carbonyl, tail ends bulk-like); Bubnis 2020 (CT radial depletion is a pore-expansion descriptor).
2. Chains at rims/edges: not measurably stretched in atomistic DMPC edges (Kasson 2004: 11.80 vs 11.79 A); gauche fraction up only 3-10% (Jiang 2004); the edge bulges (thicker) by ~1-3 A instead (Jiang 2004, Kasson 2004; saturated lipids, West 2013); area per headgroup x1.6 at edge. On convex surfaces the two chains of one lipid stay more parallel (Wang 2008), and tails backfold toward the interface (Risselada 2009).
3. Stalks: no empty voids in atomistic/CG MD (Marrink & Tieleman 2002); SCFT shows a slight density drop at the interstices plus strong chain stretch/tilt, with chain-end clouds reaching deep into the stalk (Daoulas & Mueller 2013).
4. Micelles: chain ends are spread over the whole core, not concentrated at the centre; some reach the surface (SANS Cabane 1985; MD Bruce 2002; theory Dill & Flory 1981).
5. Local incompressibility: flat bilayer methyl packing equals bulk alkane (Wiener & White 1992); free volume is higher at the mid-plane (Xiang 1993); near edges there is no density increase (Kasson), a slight deficit at stalk interstices (Daoulas), and denser packing at saturated ribbon edges (West). Deviations are at the few-percent level; no evidence of real voids.
