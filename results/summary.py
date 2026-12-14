"""Checker-agreement table from results/raw/*.json (markdown)."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
print("| run | solver | players | decision nodes | hands | worst gain % pot | mean % pot | max diff vs the solver's own number (% pot) |")
print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(HERE, "raw", "*.json"))):
    r = json.load(open(f))
    ours = r["gain_pct_pot"]
    if r.get("claimed_gain_pct_pot"):
        d = max(abs(x - y) for x, y in zip(ours, r["claimed_gain_pct_pot"]))
    elif "claimed_mean_pct_pot" in r:
        d = abs(r["mean_pct_pot"] - r["claimed_mean_pct_pot"])
    else:
        continue
    print(f"| {os.path.basename(f)[:-5]} | {r['solver']['name']} | {r['players']} | {r['decision_nodes']} | {r['hands']} | "
          f"{max(ours):.5f} | {r['mean_pct_pot']:.5f} | {d:.1e} |")
