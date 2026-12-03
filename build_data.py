"""
Build site/data.js (window.DATA = {...}) from the raw Analyze Boston CSVs.

Inputs:  data/food_establishment_inspections.csv
         data/active_food_establishment_licenses.csv
Output:  site/data.js

Data decisions (also explained on the site's "How this works" tab):
  * One raw row = one violation. An inspection = unique (licenseno, resultdttm).
  * viol_status == "Pass" rows are old violations found corrected at a re-inspection,
    so only viol_status == "Fail" rows count as citations.
  * Severity: *** = Priority (foodborne-illness risk), ** = Priority Foundation, * = Core.
  * Window: the past 3 years, all under the 2019 Massachusetts food code.
  * Only places with an active license, inspected in the window, within RADIUS_MI of campus.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
INSP = ROOT / "data/food_establishment_inspections.csv"
LIC = ROOT / "data/active_food_establishment_licenses.csv"
OUT = ROOT / "site/data.js"

NU = (42.3398, -71.0892)  # Northeastern University, Centennial Common
RADIUS_MI = 1.5           # establishments shipped to the site (30-min walk)
NEAR_MI = 1.0             # "near campus" for the long-run trend line
TREND_START = 2010

THEMES = [  # (theme, regex on cleaned description); first match wins
    ("Pests", r"pest|insect|rodent|animal|outer openings"),
    ("Temperature control", r"temperat|holding|cooling|cooking|reheat|thaw|thermometer|date marking|time as a public"),
    ("Handwashing & staff hygiene", r"hand|when to wash|glove|hygien|hair|employee health|eating, drinking|tobacco|vomit|bare|fingernail|jewelry|outer clothing|\bill"),
    ("Cross-contamination & storage", r"contamin|separat|segregat|storage|stored|label|packag|container|raw|undercook|common name|consumer advisory|wrapped|shell stock|food law|food preparation|approved source|unsafe|adulterat"),
    ("Cleaning & sanitizing", r"clean|saniti|wiping|warewash|dish|test kit|detergent|rinse|sponge|mops|maintenance tools"),
    ("Management & certification", r"person in charge|person-in-charge|pic |pic$|knowledge|certif|demonstrat|permit|allergen|posting|chok|procedure|variance|haccp|assignment|ceasing operations|reporting"),
    ("Building, plumbing & equipment", r"floor|wall|ceiling|repair|premis|ventilat|light|plumb|backflow|water|sewage|toilet|garbage|refuse|receptacle|equipment|design|construct|install|utensil|surface|sink|drain|insulat|door|litter|grease|prohibition"),
]


def outcome(r):
    if r in ("HE_Pass", "Pass", "PassViol", "NoViol"): return "Pass"
    if r in ("HE_Fail", "HE_FailExt", "HE_FAILNOR", "Fail", "Failed"): return "Fail"
    if r in ("HE_Closure", "HE_VolClos", "HE_TSOP", "Closed"): return "Closure"
    return "Other"


def clean_desc(s):
    s = re.sub(r"\((P|Pf|C)\)\s*$", "", str(s).strip())
    s = re.sub(r"^(\([A-Za-z0-9\-\s,]+\)\s*(and|,)?\s*)+", "", s)  # leading "(A)(2) and (B)" clauses
    s = re.sub(r"\s{2,}", ", ", s.strip())
    return s.strip(" ,-") or "Other"


def theme_of(desc):
    d = desc.lower()
    return next((t for t, pat in THEMES if re.search(pat, d)), "Other")


def title(s):
    s = str(s).strip()
    if s.isupper() or s.islower():
        s = re.sub(r"'S\b", "'s", s.title())
    return re.sub(r"\s+", " ", s)


def short_comment(c):
    if pd.isna(c): return ""
    c = str(c)
    return c[:150] + "…" if len(c) > 150 else c


def load():
    df = pd.read_csv(INSP, dtype=str, low_memory=False)
    df["dt"] = pd.to_datetime(df["resultdttm"], errors="coerce", utc=True)
    df = df.dropna(subset=["dt", "licenseno"])

    # Coordinates from the "location" column; fill gaps from the license file by property_id.
    ll = df["location"].str.extract(r"\(([-\d.]+),\s*([-\d.]+)\)").astype(float)
    df["lat"], df["lon"] = ll[0], ll[1]
    lic = pd.read_csv(LIC, dtype=str).dropna(subset=["property_id"])
    lic_ll = lic.assign(la=lic.latitude.astype(float), lo=lic.longitude.astype(float)).groupby("property_id")[["la", "lo"]].first()
    miss = df["lat"].isna() | ~df["lat"].between(42.2, 42.45)
    df.loc[miss, "lat"] = df.loc[miss, "property_id"].map(lic_ll["la"])
    df.loc[miss, "lon"] = df.loc[miss, "property_id"].map(lic_ll["lo"])
    bad = ~df["lat"].between(42.2, 42.45) | ~df["lon"].between(-71.25, -70.9)
    df.loc[bad, ["lat", "lon"]] = np.nan

    df["mi"] = np.hypot((df["lat"] - NU[0]) * 69.0, (df["lon"] - NU[1]) * 69.0 * np.cos(np.radians(NU[0])))
    df["outcome"] = df["result"].map(outcome)
    df["sev"] = df["viol_level"].map({"***": 3, "**": 2, "*": 1})
    df["cited"] = df["viol_status"].eq("Fail") & df["sev"].notna()
    return df


def inspections(df):
    """One row per inspection with counts of cited violations by severity (s1..s3)."""
    insp = df.groupby(["licenseno", "dt"]).agg(outcome=("outcome", "first"), mi=("mi", "first")).reset_index()
    sev = (df[df["cited"]].groupby(["licenseno", "dt", "sev"]).size()
           .unstack(fill_value=0).rename(columns={1: "s1", 2: "s2", 3: "s3"}))
    insp = insp.merge(sev, on=["licenseno", "dt"], how="left")
    for k in ("s1", "s2", "s3"):
        insp[k] = insp[k].fillna(0).astype(int)
    return insp


def trend(insp):
    """Yearly share of pass/fail decisions that failed: near campus vs. all of Boston."""
    t = insp[insp["outcome"].isin(["Pass", "Fail", "Closure"]) & (insp["dt"].dt.year >= TREND_START)]
    bad, near, year = t["outcome"].ne("Pass"), t["mi"] <= NEAR_MI, t["dt"].dt.year
    return [{"year": int(y), "boston": round(bad[g.index].mean(), 4), "campus": round(bad[g.index][near[g.index]].mean(), 4)}
            for y, g in t.groupby(year)]


def main():
    df = load()
    now = df["dt"].max()
    win_start = now - pd.DateOffset(years=3)
    print("data through", now.date(), "| window from", win_start.date())

    insp = inspections(df)
    w = insp[insp["dt"] >= win_start]

    # Violation types cited in the window, deduplicated to a short key (e.g. "590.003(A)/3-501.16-P" -> "3-501.16").
    cw = df[df["cited"] & (df["dt"] >= win_start)].copy()
    cw["key"] = (cw["violation"].str.replace(r"^590\.\d+(\([A-Z]\))?/", "", regex=True)
                                .str.replace(r"(-P|-PF|-C)\d*$", "", regex=True))
    cw["desc"] = cw["violdesc"].map(clean_desc)
    keymeta = (cw.groupby("key").agg(desc=("desc", lambda s: s.mode().iat[0]), sev=("sev", lambda s: int(s.mode().iat[0])), n=("sev", "size"))
                 .sort_values("n", ascending=False))
    keymeta["theme"] = keymeta["desc"].map(theme_of)
    kidx = {k: i for i, k in enumerate(keymeta.index)}
    cw["k"] = cw["key"].map(kidx)

    # Establishments: active license, inspected in the window, within RADIUS_MI.
    last = df.sort_values("dt").groupby("licenseno").last()
    keep = last.index[(last["licstatus"] == "Active") & (last["mi"].round(2) <= RADIUS_MI)]
    w = w[w["licenseno"].isin(keep)]
    viol_by = dict(list(cw[cw["licenseno"].isin(keep)].groupby("licenseno")))

    est = []
    for lid, g in w.sort_values("dt").groupby("licenseno"):
        L, vg = last.loc[lid], viol_by.get(lid)
        visits = []
        for r in g.itertuples():
            v = {"d": r.dt.strftime("%Y-%m-%d"), "o": r.outcome[0], "s": [r.s1, r.s2, r.s3]}
            if vg is not None:
                rows = vg[vg["dt"] == r.dt].sort_values("sev", ascending=False).drop_duplicates("k")
                if len(rows):
                    v["v"] = [[int(x.k), short_comment(x.comments)] for x in rows.itertuples()]
            visits.append(v)
        f3 = int((g["s3"] > 0).sum())  # inspections with a foodborne-illness-risk violation
        est.append({
            "id": lid, "n": title(L["businessname"]), "a": title(L["address"]) if pd.notna(L["address"]) else "",
            "c": L["licensecat"] if pd.notna(L["licensecat"]) else "",
            "la": round(float(L["lat"]), 5), "lo": round(float(L["lon"]), 5), "mi": round(float(L["mi"]), 2),
            "nv": len(visits), "nf": int((g["outcome"] == "Fail").sum()), "nc": int((g["outcome"] == "Closure").sum()),
            "f3": f3, "t": min(f3, 2),  # grade tier: 0 = A, 1 = B, 2+ = C
            "h": visits,
        })
    print("violation types:", len(keymeta), "| establishments:", len(est))

    data = {
        "meta": {"through": now.strftime("%Y-%m-%d"), "from": win_start.strftime("%Y-%m-%d"), "nu": NU,
                 "rawRows": int(len(df)), "themes": [t for t, _ in THEMES] + ["Other"]},
        "keys": [{"k": k, "d": m.desc, "s": int(m.sev), "t": m.theme} for k, m in keymeta.iterrows()],
        "trend": trend(insp),
        "est": est,
    }
    s = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    OUT.write_text("window.DATA=" + s + ";", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(s) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
