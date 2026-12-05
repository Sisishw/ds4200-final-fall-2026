"""
Build site/data.js (window.DATA = {...}) from the raw Analyze Boston CSVs.

Inputs:  data/food_establishment_inspections.csv
         data/active_food_establishment_licenses.csv
         data/osm_food_places.json      (OpenStreetMap: cuisine, diet tags, opening hours; see README)
         data/husky_card_vendors.csv    (Northeastern Husky Card off-campus vendors)
Output:  site/data.js

Data decisions (also explained on the site's "How this works" tab):
  * One raw row = one violation. An inspection = unique (licenseno, resultdttm).
  * viol_status == "Pass" rows are old violations found corrected at a re-inspection,
    so only viol_status == "Fail" rows count as citations.
  * Severity: *** = Priority (foodborne-illness risk), ** = Priority Foundation, * = Core.
  * Window: the past 3 years, all under the 2019 Massachusetts food code.
  * Only places with an active license, inspected in the window, within RADIUS_MI of campus.
  * Grade (see grade()): A needs a passed latest inspection, no closures or court hearings,
    no food-poisoning-risk violation, and at most half of routine inspections failed.
"""
import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
INSP = ROOT / "data/food_establishment_inspections.csv"
LIC = ROOT / "data/active_food_establishment_licenses.csv"
OSM = ROOT / "data/osm_food_places.json"
HUSKY = ROOT / "data/husky_card_vendors.csv"
REVIEW = ROOT / "data/place_review.csv"  # hand review: real names for institutional licenses, non-restaurants removed
# Whole addresses that are never a walk-in restaurant.
NOT_RESTAURANT_ADDR = {
    "4 Jersey St": "Fenway Park stands",
    "2 Lansdowne St": "MGM Music Hall bars",
    "94 Shirley St": "delivery-only commissary kitchens",
}
FOLLOWUP_DAYS = 60        # a visit within this many days of a failed one is a follow-up, not routine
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
    if r == "HE_Hearing": return "Hearing"   # referred to a city court hearing
    return "Other"                            # filed, not required, out of business, misc


def grade(cur, nr, rf, nc, nh, f3):
    """0 = A, 1 = B, 2 = C, plus the reason shown on the site."""
    if not nr and not nc and not nh: return 1, "no routine inspection on record yet"
    if nc: return 2, "closed by the city" if nc == 1 else f"closed by the city {nc} times"
    if nh: return 2, "sent to a city hearing"
    if f3 >= 2: return 2, f"food-poisoning risk found on {f3} inspections"
    if nr >= 3 and rf / nr >= .75: return 2, f"failed {rf} of {nr} routine inspections"
    if cur == "Fail": return 1, "failed its latest inspection"
    if f3 == 1: return 1, "food-poisoning risk found once"
    if nr and rf / nr > .5: return 1, f"failed {rf} of {nr} routine inspections"
    return 0, ("passed every routine inspection" if not rf else f"failed {rf} of {nr} routine inspections, minor issues, fixed")


def norm(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower().replace("&", " and ").replace("'", ""))
    s = re.sub(r"\b(the|inc|llc|corp|restaurant|cafe|boston|co)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def street_key(a):
    m = re.match(r"\s*(\d+)[A-Za-z\-]*\s+(\w+)", str(a))
    return f"{m.group(1)} {m.group(2).lower()[:6]}" if m else None


def husky_match(husky, name, addr):
    """Same street, house number within 4 (vendor lists round to the storefront), similar name."""
    k, n = street_key(addr), norm(name)
    if not k: return False
    num, st = k.split()
    for hk, hn in zip(husky["key"], husky["nm"]):
        hnum, hst = hk.split()
        if hst == st and abs(int(hnum) - int(num)) <= 4 and (
                difflib.SequenceMatcher(None, n, hn).ratio() > .5 or hn.split()[0] in n.split()):
            return True
    return False


def load_osm():
    els = json.loads(OSM.read_text())["elements"]
    out = []
    for e in els:
        t = e.get("tags", {})
        la, lo = (e["lat"], e["lon"]) if "lat" in e else (e["center"]["lat"], e["center"]["lon"])
        if not t.get("name"): continue
        out.append({"nm": norm(t["name"]), "la": la, "lo": lo,
                    "cu": [c.strip() for c in t.get("cuisine", "").split(";") if c.strip()],
                    "veg": t.get("diet:vegetarian") in ("yes", "only") or t.get("diet:vegan") in ("yes", "only"),
                    "vgo": t.get("diet:vegan") == "only" or t.get("diet:vegetarian") == "only",
                    "hal": t.get("diet:halal") in ("yes", "only"),
                    "hrs": t.get("opening_hours", ""), "web": t.get("website") or t.get("contact:website") or ""})
    return out


def match_osm(osm, name, la, lo):
    """Best OSM place within 80 m whose name is similar enough; None if no confident match."""
    best, bs = None, 0
    n = norm(name)
    for o in osm:
        d = np.hypot((o["la"] - la) * 111000, (o["lo"] - lo) * 111000 * np.cos(np.radians(la)))
        if d > 80: continue
        r = difflib.SequenceMatcher(None, n, o["nm"]).ratio()
        if n and o["nm"] and (n in o["nm"] or o["nm"] in n): r = max(r, .85)
        sc = r - d / 400
        if r >= (.6 if d > 30 else .5) and sc > bs: best, bs = o, sc
    return best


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
    t = insp[insp["outcome"].isin(["Pass", "Fail", "Closure", "Hearing"]) & (insp["dt"].dt.year >= TREND_START)]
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

    osm = load_osm()
    husky = pd.read_csv(HUSKY)
    husky["key"], husky["nm"] = husky["address"].map(street_key), husky["name"].map(norm)
    n_osm = n_husky = 0
    review = pd.read_csv(REVIEW, dtype=str, comment="#").fillna("").set_index("id")
    dropped = {}

    est = []
    for lid, g in w.sort_values("dt").groupby("licenseno"):
        L, vg = last.loc[lid], viol_by.get(lid)
        addr0 = title(L["address"]) if pd.notna(L["address"]) else ""
        rv = review.loc[lid] if lid in review.index else None
        why_out = NOT_RESTAURANT_ADDR.get(re.sub(r"\s+Av$", " Ave", addr0)) or NOT_RESTAURANT_ADDR.get(addr0)
        if rv is not None and rv["action"] == "exclude": why_out = rv["note"]
        if why_out:
            dropped[why_out] = dropped.get(why_out, 0) + 1
            continue
        visits = []
        for r in g.itertuples():
            v = {"d": r.dt.strftime("%Y-%m-%d"), "o": r.outcome[0], "s": [r.s1, r.s2, r.s3]}  # o: P F C H O
            if vg is not None:
                rows = vg[vg["dt"] == r.dt].sort_values("sev", ascending=False).drop_duplicates("k")
                if len(rows):
                    v["v"] = [[int(x.k), short_comment(x.comments)] for x in rows.itertuples()]
            visits.append(v)
        # Routine vs follow-up: a visit within FOLLOWUP_DAYS of a failed/closed one is the re-check.
        prev, nr, rf, vr = None, 0, 0, []
        for r, v in zip(g.itertuples(), visits):
            if r.outcome not in ("Pass", "Fail", "Closure", "Hearing"): continue
            fu = prev is not None and prev[0] != "Pass" and (r.dt - prev[1]).days <= FOLLOWUP_DAYS
            if not fu and r.outcome != "Hearing":
                nr += 1; rf += r.outcome != "Pass"; vr.append(r.s1 + r.s2 + r.s3); v["r"] = 1
            prev = (r.outcome, r.dt)
        decided = g[g["outcome"].isin(["Pass", "Fail", "Closure"])]
        cur = decided["outcome"].iloc[-1] if len(decided) else "Other"
        f3 = int((g["s3"] > 0).sum())  # inspections with a foodborne-illness-risk violation
        nc, nh = int((g["outcome"] == "Closure").sum()), int((g["outcome"] == "Hearing").sum())
        tier, why = grade(cur, nr, rf, nc, nh, f3)
        la, lo = float(L["lat"]), float(L["lon"])
        o = match_osm(osm, L["businessname"], la, lo)
        addr = title(L["address"]) if pd.notna(L["address"]) else ""
        hus = husky_match(husky, L["businessname"], addr)
        n_osm += o is not None; n_husky += hus
        e = {
            "id": lid, "n": title(L["businessname"]), "a": addr,
            "c": L["licensecat"] if pd.notna(L["licensecat"]) else "",
            "la": round(la, 5), "lo": round(lo, 5), "mi": round(float(L["mi"]), 2),
            "nv": len(visits), "nf": int((g["outcome"] == "Fail").sum()), "nc": nc, "nh": nh,
            "nr": nr, "rf": rf, "vr": round(float(np.mean(vr)), 2) if vr else 0, "cur": cur[0],
            "f3": f3, "t": tier, "why": why,
            "h": visits,
        }
        if o:
            e["cu"] = o["cu"]
            if o["veg"]: e["veg"] = 2 if o["vgo"] else 1
            if o["hal"]: e["hal"] = 1
            if o["hrs"]: e["hrs"] = o["hrs"]
        if hus: e["hk"] = 1
        if rv is not None and rv["action"] == "rename":
            e["ln"], e["n"], e["sub"] = e["n"], rv["name"], rv["note"]  # ln = name on the city license
        est.append(e)
    print("violation types:", len(keymeta), "| establishments:", len(est), "| OSM matches:", n_osm, "| Husky Card:", n_husky)
    print("left out as not a restaurant:", sum(dropped.values()), dict(sorted(dropped.items(), key=lambda x: -x[1])[:8]))
    unused = set(review.index) - set(w["licenseno"])
    if unused: print("review ids not in the window:", sorted(unused))
    print("grades:", pd.Series([e["t"] for e in est]).value_counts().sort_index().to_dict())

    data = {
        "meta": {"through": now.strftime("%Y-%m-%d"), "from": win_start.strftime("%Y-%m-%d"), "nu": NU,
                 "rawRows": int(len(df)), "osmDate": json.loads(OSM.read_text())["osm3s"]["timestamp_osm_base"][:10], "themes": [t for t, _ in THEMES] + ["Other"]},
        "keys": [{"k": k, "d": m.desc, "s": int(m.sev), "t": m.theme} for k, m in keymeta.iterrows()],
        "trend": trend(insp),
        "est": est,
    }
    s = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    OUT.write_text("window.DATA=" + s + ";", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(s) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
