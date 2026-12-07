"""Count valid deliveries in the conditional occlusion-clearance case series."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def main():
    mapped = {}
    for who in ("a","b"):
        votes = {r["id"]:r for r in load(HERE/"judgments"/(who+".json"))}
        mapping = load(HERE/("mapping_"+who+".json"))
        assert set(votes)==set(mapping)
        mapped[who] = {internal:votes[opaque]["label"] for opaque,internal in mapping.items()}
    data = load(HERE/"endpoint_ledger.json")
    cases = defaultdict(dict)
    items = Counter()
    for r in data:
        key = r["key"]
        a,b = mapped["a"][key],mapped["b"][key]
        label = a if a==b else "DISPUTED"
        cases[r["case"]][r["dt"]] = (label,r)
        items[a,b] += 1
    records = []
    for key, times in sorted(cases.items()):
        at_start, row = times[0]
        first = row["first_clear_s"]
        records.append({"case":key,"video":row["video"],"model_cleared":first is not None,
                        "clear_seconds":first,"initial":at_start,"end":times[first or 3][0],
                        "fixed3":times[3][0]})
    groups = defaultdict(list)
    for r in records:
        groups[r["video"]].append(r)
    selected = [r for r in records if r["model_cleared"]]
    assert len(selected)==21 and len(records)==25
    names = sorted(groups)
    counts = [sum(r["model_cleared"] for r in groups[k]) for k in names]
    positives = [sum(r["model_cleared"] and r["end"]=="VALID" for r in groups[k]) for k in names]
    weights = np.random.default_rng(20261202).multinomial(len(names), np.full(len(names),1/len(names)),size=10000)
    den = weights @ counts
    prop = (weights @ positives)[den>0]/den[den>0]
    out = {"cases":len(cases),"videos":len(names),"unique_rated_times":len(data),
           "vote_matrix":{a+"|"+b:n for (a,b),n in items.items()},
           "eligible":len(selected),"valid_at_first_clear":dict(Counter(r["end"] for r in selected)),
           "valid_at_first_clear_fraction_ci":np.quantile(prop,[.025,.975]).tolist(),
           "first_clear_vs_initial":dict(Counter(r["initial"]+"|"+r["end"] for r in selected)),
           "initial_vs_fixed3_all25":dict(Counter(r["initial"]+"|"+r["fixed3"] for r in records)),
           "first_clear_vs_fixed3":dict(Counter(r["end"]+"|"+r["fixed3"] for r in selected))}
    (HERE/"results.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    with (HERE/"cases.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
