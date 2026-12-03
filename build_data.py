"""
Build the compact data file (site/data.js) for the interactive website.

Inputs  (download from Analyze Boston, PDDL license):
  data/food_establishment_inspections.csv
  data/active_food_establishment_licenses.csv
Output:
  site/data.js   ->  window.DATA = {...}

Key data decisions (explained on the site's "Method" section):
  * One raw row = one violation line. An inspection (visit) = unique (licenseno, resultdttm).
  * Rows with viol_status == "Pass" are previously-cited violations re-checked and found
    CORRECTED at a re-inspection. They are NOT new violations, so we only count viol_status == "Fail".
  * Severity: *** = Priority (P) foodborne-illness risk factor, ** = Priority Foundation (Pf) critical,
    * = Core (C) non-critical. Rows with no level (permit postings, L1/L2) are excluded from severity counts.
  * Window: the past 3 years, all under the 2019 Massachusetts food code (590.xxx), so codes are comparable.
  * "Open now" = licstatus Active in the (daily-updated) inspections file.
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
INSP = ROOT / "data/food_establishment_inspections.csv"
LIC = ROOT / "data/active_food_establishment_licenses.csv"
OUT = ROOT / "site/data.js"

NU = (42.3398, -71.0892)          # Northeastern University, Centennial Common
DETAIL_RADIUS_MI = 1.5            # inspector comments shipped for establishments this close
TREND_START = 2010

ZIP_NAMES = {
    "02108": "Beacon Hill / Downtown", "02109": "Waterfront / North End", "02110": "Financial District",
    "02111": "Chinatown / Leather District", "02113": "North End", "02114": "West End / Beacon Hill",
    "02115": "Fenway / Longwood", "02116": "Back Bay / Bay Village", "02118": "South End",
    "02119": "Roxbury", "02120": "Mission Hill", "02121": "Dorchester (Grove Hall)",
    "02122": "Dorchester (Fields Corner)", "02124": "Dorchester (Codman Sq)", "02125": "Dorchester (Uphams Corner)",
    "02126": "Mattapan", "02127": "South Boston", "02128": "East Boston", "02129": "Charlestown",
    "02130": "Jamaica Plain", "02131": "Roslindale", "02132": "West Roxbury", "02134": "Allston",
    "02135": "Brighton", "02136": "Hyde Park", "02199": "Prudential Center", "02210": "Seaport",
    "02215": "Fenway / Kenmore",
}

CAT_NAMES = {"FS": "Restaurant (sit-down)", "FT": "Restaurant with take-out",
             "RF": "Retail food (grocery, convenience)", "MFW": "Mobile food / food truck"}


def outcome(r):
    r = str(r)
    if r in ("HE_Pass", "Pass", "PassViol", "NoViol"): return "Pass"
    if r in ("HE_Fail", "HE_FailExt", "HE_FAILNOR", "Fail", "Failed"): return "Fail"
    if r in ("HE_Closure", "HE_VolClos", "HE_TSOP", "Closed"): return "Closure"
    return "Other"


THEMES = [  # (theme, regex on cleaned description) - first match wins
    ("Pests", r"pest|insect|rodent|animal|outer openings"),
    ("Temperature control", r"temperat|holding|cooling|cooking|reheat|thaw|thermometer|date marking|time as a public"),
    ("Handwashing & staff hygiene", r"hand|when to wash|glove|hygien|hair|employee health|eating, drinking|tobacco|vomit|bare|fingernail|jewelry|outer clothing|\bill"),
    ("Cross-contamination & storage", r"contamin|separat|segregat|storage|stored|label|packag|container|raw|undercook|common name|consumer advisory|wrapped|shell stock|food law|food preparation|approved source|unsafe|adulterat"),
    ("Cleaning & sanitizing", r"clean|saniti|wiping|warewash|dish|test kit|detergent|rinse|sponge|mops|maintenance tools"),
    ("Management & certification", r"person in charge|person-in-charge|pic |pic$|knowledge|certif|demonstrat|permit|allergen|posting|chok|procedure|variance|haccp|assignment|ceasing operations|reporting"),
    ("Building, plumbing & equipment", r"floor|wall|ceiling|repair|premis|ventilat|light|plumb|backflow|water|sewage|toilet|garbage|refuse|receptacle|equipment|design|construct|install|utensil|surface|sink|drain|insulat|door|litter|grease|prohibition"),
]


def clean_desc(s):
    s = str(s)
    s = re.sub(r"\((P|Pf|C)\)\s*$", "", s.strip())
    s = re.sub(r"^(\([A-Za-z0-9\-\s,]+\)\s*(and|,)?\s*)+", "", s)  # leading "(A)(2) and (B)" clauses
    s = re.sub(r"\s{2,}", ", ", s.strip())
    return s.strip(" ,-") or "Other"


def theme_of(desc):
    d = desc.lower()
    for t, pat in THEMES:
        if re.search(pat, d): return t
    return "Other"


def title(s):
    s = str(s).strip()
    if s.isupper() or s.islower():
        s = s.title()
        s = re.sub(r"'S\b", "'s", s)
    return re.sub(r"\s+", " ", s)


def main():
    df = pd.read_csv(INSP, dtype=str, low_memory=False)
    df["dt"] = pd.to_datetime(df["resultdttm"], errors="coerce", utc=True)
    df = df.dropna(subset=["dt", "licenseno"])
    now = df["dt"].max()
    win_start = now - pd.DateOffset(years=3)
    print("data through", now, "window from", win_start)

    # ---- coordinates (fill gaps from the active-license file by property_id)
    ll = df["location"].str.extract(r"\(([-\d.]+),\s*([-\d.]+)\)").astype(float)
    df["lat"], df["lon"] = ll[0], ll[1]
    lic = pd.read_csv(LIC, dtype=str)
    lic_ll = (lic.dropna(subset=["property_id"]).assign(la=lambda d: d.latitude.astype(float), lo=lambda d: d.longitude.astype(float))
                 .groupby("property_id")[["la", "lo"]].first())
    miss = df["lat"].isna() | (df["lat"] < 42.2) | (df["lat"] > 42.45)
    fill = df.loc[miss, "property_id"].map(lic_ll["la"]), df.loc[miss, "property_id"].map(lic_ll["lo"])
    df.loc[miss, "lat"], df.loc[miss, "lon"] = fill
    bad = (df["lat"] < 42.2) | (df["lat"] > 42.45) | (df["lon"] > -70.9) | (df["lon"] < -71.25)
    df.loc[bad, ["lat", "lon"]] = np.nan
    df["mi"] = np.hypot((df["lat"] - NU[0]) * 69.0, (df["lon"] - NU[1]) * 69.0 * np.cos(np.radians(NU[0])))
    df["zip"] = df["zip"].fillna("").str.extract(r"(\d+)")[0].fillna("").str.zfill(5)
    df["outcome"] = df["result"].map(outcome)
    df["sev"] = df["viol_level"].map({"***": 3, "**": 2, "*": 1})
    df["cited"] = df["viol_status"].eq("Fail") & df["sev"].notna()

    # ---- inspection-level table
    insp = (df.groupby(["licenseno", "dt"])
              .agg(outcome=("outcome", "first"), zip=("zip", "first"), mi=("mi", "first"))
              .reset_index())
    c = df[df["cited"]]
    sev_counts = c.groupby(["licenseno", "dt", "sev"]).size().unstack(fill_value=0).rename(columns={1: "s1", 2: "s2", 3: "s3"})
    insp = insp.merge(sev_counts, on=["licenseno", "dt"], how="left").fillna({"s1": 0, "s2": 0, "s3": 0})
    for k in ("s1", "s2", "s3"): insp[k] = insp[k].astype(int)
    insp["year"] = insp["dt"].dt.year
    insp["near"] = insp["mi"] <= 1.0

    # ---- T3 trend: yearly fail rate among pass/fail decisions, campus (<=1 mi) vs Boston
    t = insp[insp["outcome"].isin(["Pass", "Fail", "Closure"]) & (insp["year"] >= TREND_START)].copy()
    t["bad"] = t["outcome"].isin(["Fail", "Closure"])
    trend = []
    for y, g in t.groupby("year"):
        gn = g[g["near"]]
        trend.append({"year": int(y), "boston": round(g["bad"].mean(), 4), "campus": round(gn["bad"].mean(), 4),
                      "nBoston": int(len(g)), "nCampus": int(len(gn))})
    # FBI share (new code only)
    t2 = insp[insp["year"] >= 2021]
    fbi_trend = [{"year": int(y), "boston": round((g["s3"] > 0).mean(), 4), "campus": round((g.loc[g.near, "s3"] > 0).mean(), 4)}
                 for y, g in t2.groupby("year")]

    # ---- window data
    w = insp[insp["dt"] >= win_start].copy()
    cw = c[c["dt"] >= win_start].copy()
    cw["key"] = cw["violation"].str.replace(r"^590\.\d+(\([A-Z]\))?/", "", regex=True).str.replace(r"(-P|-PF|-C)\d*$", "", regex=True)
    cw["desc"] = cw["violdesc"].map(clean_desc)
    keymeta = (cw.groupby("key").agg(desc=("desc", lambda s: s.mode().iat[0]), sev=("sev", lambda s: int(s.mode().iat[0])), n=("sev", "size"))
                 .sort_values("n", ascending=False))
    keymeta["theme"] = keymeta["desc"].map(theme_of)
    keys = list(keymeta.index)
    kidx = {k: i for i, k in enumerate(keys)}
    cw["k"] = cw["key"].map(kidx)
    print("violation keys:", len(keys))
    print(keymeta.groupby("theme")["n"].sum().sort_values(ascending=False))
    print(keymeta[keymeta.theme == "Other"].head(15))

    # ---- areas: per-area inspection counts and inspections-citing-key counts (T2)
    vi = cw.drop_duplicates(["licenseno", "dt", "k"])[["licenseno", "dt", "k", "zip", "mi", "sev"]].copy()
    vi["theme"] = vi["k"].map(lambda i: keymeta.iloc[i]["theme"])
    areas = {}
    def area_block(insp_mask, v_mask, label):
        n = int(insp_mask.sum())
        sub = vi[v_mask]
        cnt = sub.groupby("k").size()
        th = {}
        for ms in (1, 2, 3):  # inspections citing >=1 violation of the theme at severity >= ms
            s = sub[sub["sev"] >= ms].drop_duplicates(["licenseno", "dt", "theme"]).groupby("theme").size()
            th[ms] = {t: int(v) for t, v in s.items()}
        return {"label": label, "n": n, "c": {int(k): int(v) for k, v in cnt.items()}, "t": th}
    areas["campus"] = area_block(w["mi"] <= 1.0, vi["mi"] <= 1.0, "Within 1 mile of Northeastern")
    areas["boston"] = area_block(pd.Series(True, index=w.index), pd.Series(True, index=vi.index), "All of Boston")
    for z, name in ZIP_NAMES.items():
        m = w["zip"] == z
        if m.sum() >= 150:
            areas[z] = area_block(m, vi["zip"] == z, f"{name} ({z})")

    # ---- establishments: open now, inspected in window
    last = df.sort_values("dt").groupby("licenseno").last()
    active_ids = set(last.index[last["licstatus"] == "Active"])
    w = w[w["licenseno"].isin(active_ids)]
    est = []
    insp_by = {k: g.sort_values("dt") for k, g in w.groupby("licenseno")}
    viol_by = {k: g for k, g in cw[cw["licenseno"].isin(active_ids)].groupby("licenseno")}
    for lid, g in insp_by.items():
        L = last.loc[lid]
        visits = []
        vg = viol_by.get(lid)
        near_detail = pd.notna(L["mi"]) and L["mi"] <= DETAIL_RADIUS_MI
        for _, r in g.iterrows():
            v = {"d": r["dt"].strftime("%Y-%m-%d"), "o": r["outcome"][0], "s": [int(r.s1), int(r.s2), int(r.s3)]}
            if vg is not None:
                rows = vg[vg["dt"] == r["dt"]].sort_values("sev", ascending=False).drop_duplicates("k")
                if near_detail:
                    v["v"] = [[int(x.k), (str(x.comments)[:150] + ("…" if len(str(x.comments)) > 150 else "")) if pd.notna(x.comments) else ""]
                              for x in rows.itertuples()]
                else:
                    v["v"] = [[int(x.k)] for x in rows.itertuples()]
            visits.append(v)
        fbi_visits = int((g["s3"] > 0).sum())
        pest_keys = {kidx[k] for k in keys if keymeta.loc[k, "theme"] == "Pests"}
        pests = int(sum(1 for v in visits if any(x[0] in pest_keys for x in v.get("v", []))))
        est.append({
            "id": lid, "n": title(L["businessname"]), "a": title(L["address"]) if pd.notna(L["address"]) else "",
            "z": L["zip"], "c": L["licensecat"] if pd.notna(L["licensecat"]) else "",
            "la": round(float(L["lat"]), 5) if pd.notna(L["lat"]) else None,
            "lo": round(float(L["lon"]), 5) if pd.notna(L["lon"]) else None,
            "mi": round(float(L["mi"]), 2) if pd.notna(L["mi"]) else None,
            "nv": len(visits), "nf": int((g["outcome"] == "Fail").sum()), "nc": int((g["outcome"] == "Closure").sum()),
            "f3": fbi_visits, "f2": int((g["s2"] > 0).sum()), "p": pests,
            "t": 2 if fbi_visits >= 2 else (1 if fbi_visits == 1 else 0),
            "h": visits,
        })
    print("establishments:", len(est), " near(<=1mi):", sum(1 for e in est if e["mi"] is not None and e["mi"] <= 1))

    data = {
        "meta": {"through": now.strftime("%Y-%m-%d"), "from": win_start.strftime("%Y-%m-%d"), "nu": NU,
                 "detailRadius": DETAIL_RADIUS_MI, "rawRows": int(len(df)), "cats": CAT_NAMES,
                 "themes": [t for t, _ in THEMES] + ["Other"]},
        "keys": [{"k": k, "d": keymeta.loc[k, "desc"], "s": int(keymeta.loc[k, "sev"]), "t": keymeta.loc[k, "theme"]} for k in keys],
        "areas": areas, "trend": trend, "fbiTrend": fbi_trend, "est": est,
    }
    OUT.parent.mkdir(exist_ok=True)
    s = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    OUT.write_text("window.DATA=" + s + ";", encoding="utf-8")
    print("wrote", OUT, f"{len(s)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
