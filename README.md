# GPCR agonist simulation (Streamlit)

Simulates how an agonist redistributes a GPCR over states S0–S3.
Box 1 sets the APO state distribution and S2 activity, box 2 the agonist's
efficacies and potencies. Charts (log concentration axis) update live,
including a Hill fit through the simulated concentration–response points.
The model is a thermodynamic equilibrium (linked-equilibria / ternary-complex) model;
all concentrations are in nM. See the docstring at the top of `model.py`.

## Changing settings and presets (no code needed)
Edit the tables in the `config/` folder directly on GitHub (open the file → pencil icon → edit → **Commit changes**).
The app picks up the change within a minute or two.
- `config/settings.csv`: concentration axis range, slider ranges, and the start value of GPCR expression
- `config/assumptions.csv`: cAMP-cascade assumptions (G protein activation, Gαs and AC copy numbers, AC kinetics (kcat, Km for ATP, Ki for cAMP), cellular ATP, cell volume), with sources
- `config/camp_sliders.csv`: label, unit, min, max and step of each cAMP-cascade slider on the cAMP cascade tab (start values come from `assumptions.csv`)
- `config/pdes.csv`: one row per cAMP-hydrolysing PDE detected in HEK293T: copy number, kcat, Km, sources
- `config/gpcrs.csv`: GPCR presets (S0 % of all, S1 and S2 % of remaining (max 99), S2 activity % of S3). Add a row for a new receptor.
- `config/ligands.csv`: ligand presets (efficacy 1–3 = ε1–ε3 in %: at saturating agonist ε_i is the share of receptors in S_(i-1) or beyond that move on to S_i, so 50/50/50 % gives S0 50, S1 25, S2 12.5, S3 12.5 %; potency 1–3 in nM, potency 1 < 2 < 3). Add a row for a new ligand.
Keep the header row and the column order unchanged; names must be unique.

## Files
- `app.py`: the web page (sidebar, chart, data table). Usually no need to edit.
- `model.py`: **the simulation**: equations, assumptions, defaults and `PRESETS`.
- `requirements.txt`: Python packages Streamlit Cloud installs.
- `.streamlit/config.toml`: colours (optional).

## Run on your computer (optional)
    pip install -r requirements.txt
    streamlit run app.py

## Put it online (Streamlit Community Cloud)

### 1. Put the files on GitHub
1. Go to https://github.com/new
2. Repository name: e.g. `gpcr-simulation`. Choose **Public** (simplest; private also works but needs one extra permission step).
3. Click **Create repository**.
4. On the next page click **uploading an existing file**.
5. Drag in `app.py`, `model.py`, `requirements.txt`, `README.md`.
   (The `.streamlit` folder is optional; hidden folders are hard to drag on a Mac, so skip it if needed.)
6. Click **Commit changes**.

### 2. Deploy on Streamlit
1. Go to https://share.streamlit.io and sign in (use "Continue with GitHub" if you can).
2. If asked, allow Streamlit to access your GitHub repositories.
3. Click **Create app** → **Deploy a public app from GitHub** (or "Yup, I have an app").
4. Repository: `<your-username>/simulation-app`, Branch: `main`, Main file path: `app.py`.
5. Optional: pick a nicer App URL, e.g. `my-simulation.streamlit.app`.
6. Click **Deploy**. The first build takes 1–3 minutes.

### 3. Updating later
Edit a file on GitHub (pencil icon) and commit. The app redeploys automatically within a minute.

## Notes
- Free apps go to sleep after some days without visitors; the first visitor then clicks "wake up" and waits ~30 s.
- Streamlit Community Cloud does not support adding Google Analytics / Google Ads tags cleanly.
  If tracking matters, the same app can be rebuilt as a static HTML + Plotly page that you host yourself.

## References
- **Protein copy numbers (Gαs, adenylyl cyclase, PDE):** OpenCell protein abundance dataset, HEK293T copy numbers, nM and RNA TPM.
  Cho NH et al., *OpenCell: Endogenous tagging for the cartography of human cellular organization*, Science 375, eabi6983 (2022).
  PRIDE PXD029191. Values used: Gαs (GNAS) 351,301 → 350,000; AC3 + AC9 + AC6 = 14,947 → 15,000;
  cAMP-hydrolysing PDEs (PDE8A, 3B, 4A, 4D, 7A, 1B, 10A, 11A) 42,100 per cell.
- **PDE kinetics (kcat, Km for cAMP):** Wang H et al., J Biol Chem 2005 (PDE4D2, PDE7A1); Wang H et al., PNAS 2007 (PDE10A2);
  Wang H et al., Biochemistry 2008 (PDE8A1); Bender AT & Beavo JA, Pharmacol Rev 2006 (PDE3B, PDE1B, PDE11A Km and Vmax).
  Details per enzyme in `config/pdes.csv`.
- **Gαs–AC binding:** mass action with Kd 200 nM (`gas_ac_kd_nM`), the Gαs EC50 for AC5/6 in Iancu RV et al., Biophys J (2007).
- **AC kinetics:** turnover of Gαs-activated full-length AC5/6 ≈ 10 s⁻¹ (max. specific activity 4.52 µmol/min/mg, 130 kDa),
  Km for MgATP 315 µM and cellular ATP 5 mM: Iancu RV et al., Biophys J 92:3317 (2007), doi:10.1529/biophysj.106.095356;
  Yang et al., PLoS Comput Biol (2016), doi:10.1371/journal.pcbi.1005005. The isolated C1/C2 catalytic core turns over at 59 s⁻¹
  (Dessauer CW & Gilman AG, J Biol Chem 272:27787 (1997), doi:10.1074/jbc.272.44.27787), an upper bound.
  cAMP product inhibition of mammalian AC is mixed and weak (Johnson RA & Shoshani I, J Biol Chem 265:11595 (1990)); no Ki was found,
  so `ac_ki_camp_uM` (1 mM) is a placeholder.
- **Cell volume:** HEK293 intracellular water space 1.21 µL per 10^6 cells; Chien et al., Drug Metab Dispos (2016).
- All values are in `config/assumptions.csv`, with a source column, and can be edited there.

- GloSensor-22F cAMP biosensor: EC50 9.0 µM cAMP (pGloSensor-20F 0.3 µM), cell-free expression; Promega, *GloSensor™ Technology* overview slides (Nov 2011). Up to 500-fold change in light output: Promega Technical Manual TM076, *GloSensor™ cAMP Assay*. Sensor development: Binkowski et al., ACS Chem Biol 2011, doi:10.1021/cb200248h. Hill slope 1 is a model assumption.
