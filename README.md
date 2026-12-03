# Eat Safe Near Campus — DS 4200 final project

Interactive website built from the City of Boston's Food Establishment Inspections data (Analyze Boston, PDDL).

## Files
- `site/index.html` — the website (open it in a browser; no server needed). Two tabs:
  - **Find a spot**: filters (walk time, grade, craving), map + paged list, and "Drag to compare": two linked, brushable scatter plots plus a picks-vs-everywhere comparison
  - **How this works**: the idea, audience, grade, how to use, data, method, limits
- `site/data.js` — compact data built by `build_data.py` (4.6 MB)
- `site/neighborhoods.js` — simplified Boston neighborhood outlines (BPDA)
- `site/vendor/` — Leaflet 1.9.4 (map) and D3 7.9.0 (charts, brushing)
- `build_data.py` — rebuilds `site/data.js` from the raw CSVs
- `data/` — raw CSVs. The 371 MB inspections CSV is git-ignored (over GitHub's 100 MB limit); download it with the command below.

## Rebuild with fresh data
```bash
curl -L -o data/food_establishment_inspections.csv "https://data.boston.gov/dataset/03693648-2c62-4a2c-a4ec-48de2ee14e18/resource/4582bec6-2b4f-4f9e-bc55-cbaa73117f4c/download/tmpxm848w69.csv"
curl -L -o data/active_food_establishment_licenses.csv "https://data.boston.gov/dataset/5e4182e3-ba1e-4511-88f8-08a70383e1b6/resource/f1e13724-284d-478c-b8bc-ef042aa5b70b/download/tmp4p1d36a5.csv"
python3 build_data.py      # needs pandas, numpy; ~1 minute
```

## Host it (GitHub Pages)
Push the contents of `site/` to a repo, then Settings → Pages → deploy from branch. All headlines and figures are computed from `data.js` on load, so a rebuild updates the whole page.

## Key data decisions
- One raw row = one violation. Inspection = unique (license number, inspection time).
- `viol_status == "Pass"` rows are earlier violations found corrected at re-inspection, so they are **not** counted as new violations. Only `Fail` rows count.
- Severity: `***` = Priority (foodborne-illness risk), `**` = Priority Foundation (critical), `*` = Core (minor).
- Window: past 3 years (all under the 2019 Massachusetts food code). Long-run fail-rate trend from 2010.
- "Near campus" = within 1 mile (straight line) of Northeastern's Centennial Common.
- Record tiers: foodborne-illness-risk violations cited on 0, 1, or 2+ inspections in the window.
