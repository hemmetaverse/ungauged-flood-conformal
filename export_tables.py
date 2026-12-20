"""Write every results table of the article, and the main numbers, as plain files.

    python3 export_tables.py            # -> results/summary/tables/*.md, *.csv and headline.json

The tables are built by stats.py from the per-basin metrics files, so they change only when the
metrics change. A table whose inputs are missing (for example the stress test) is skipped.
"""
import csv
import json
import os
import re

import numpy as np

import stats as S

OUT = os.path.join(S.ROOT, "summary", "tables")

TABLES = [
    ("table04_point_accuracy", "Point accuracy of the predicted median in the evaluation period (1989-1999)", S.table_point, ""),
    ("table05_intervals_90_random_holdout", "Interval performance at the 90% nominal level, random basin holdout",
     lambda: S.table_main("pub"), lambda: S.unbounded_note("pub")),
    ("table06_intervals_90_regional_holdout", "Interval performance at the 90% nominal level, regional holdout",
     lambda: S.table_main("region"), lambda: S.unbounded_note("region")),
    ("table07_flood_events", "Reliability for flood events at the 90% nominal level", S.table_events, ""),
    ("table08_paired_differences", "Paired differences between methods at the 90% nominal level, with 95% bootstrap confidence intervals",
     S.table_diffs_both, S.paired_note),
    ("table09_coverage_by_region", "Mean coverage by held-out region at the 90% nominal level (regional holdout)", S.table_regions, ""),
    ("table10_donor_proximity", "Effect of donor weighting by proximity of the nearest donors", S.table_proximity, ""),
    ("table11_intervals_98", "Interval performance at the 98% nominal level", S.table_98, ""),
    ("table12_second_base_model", "Interval performance at the 90% nominal level with gradient-boosted trees",
     S.table_gbt, lambda: S.unbounded_note(None, 0.1, "gbt")),
    ("table13_design_comparison", "Coverage under the simpler design and the nested design at the 90% nominal level", S.table_design, ""),
    ("table14_forcing_stress_test", "Forcing-error stress test at the 90% nominal level (one seed)", S.table_stress, ""),
    ("table16_selected_k", "Selected neighbourhood size k by target group, base model, seed and nominal level", S.table_k, ""),
    ("table17_by_seed", "Main metrics at the 90% nominal level for each training seed (LSTM)", S.table_seeds, lambda: S.unbounded_note()),
    ("table18_regime_sample_sizes", "Sample sizes by simulated-flow regime (LSTM)", S.table_regime_n, ""),
    ("table19_fixed_k", "Donor-weighted methods with fixed neighbourhood size k (LSTM)", S.table_ksens, ""),
]


def plain(cell):
    """Markdown cell -> text for CSV: no bold markers; the superscript marker becomes ' (a)'."""
    return cell.replace("**", "").replace("^{a}", " (a)").strip()


def headline():
    out = {"seeds": {a: list(S.seeds(a)) for a in ("lstm", "gbt")}, "nominal_level": 0.9, "n_basins": 558, "schemes": {}}
    cols = [("coverage", "cov", "mean"), ("coverage_q95", "cov_q95", "mean"), ("coverage_q99", "cov_q99", "mean"),
            ("event_peak_covered", "ev_peak_cov", "mean"), ("relative_width_median", "relwidth", "median"),
            ("winkler_mean", "winkler", "mean"), ("regime_gap", None, "gap")]
    for sc, name in S.SCHEME_NAMES:
        out["schemes"][name] = {
            m: {**{k: round(S.val(sc, m, c, agg), 4) for k, c, agg in cols},
                "basins_with_unbounded_interval_by_seed": (S.n_unbounded(sc, m) if m != "QR" else [0] * len(S.seeds()))}
            for m in S.METHODS}
    out["note"] = ("Means over seeds of across-basin statistics. winkler_mean is over the basins with bounded intervals; "
                   "basins_with_unbounded_interval_by_seed counts the others.")
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    index = ["# Tables of the article", "",
             f"Written by `export_tables.py` from the per-basin metrics (LSTM seeds: {', '.join(map(str, S.seeds()))}).", ""]
    for name, title, fn, note in TABLES:
        try:
            md = fn()
            note = note() if callable(note) else note
        except (FileNotFoundError, TypeError, KeyError) as e:
            print(f"skipped {name}: {type(e).__name__}")
            continue
        rows = [[plain(c) for c in line.strip().strip("|").split("|")] for line in md.split("\n")
                if line.strip() and not re.fullmatch(r"[|\-\s:]+", line.strip())]
        with open(os.path.join(OUT, name + ".csv"), "w", newline="", encoding="utf8") as fh:
            csv.writer(fh, lineterminator="\n").writerows(rows)
        body = md.replace("^{a}", " (a)")
        text = f"# {title}\n\n{body}\n"
        if note:
            text += "\n" + note.strip().replace("^{a}", "(a) ") + "\n"
        with open(os.path.join(OUT, name + ".md"), "w", encoding="utf8") as fh:
            fh.write(text)
        index.append(f"- [{title}]({name}.md) ([CSV]({name}.csv))")
        print("wrote", name)
    with open(os.path.join(OUT, "headline.json"), "w", encoding="utf8") as fh:
        json.dump(headline(), fh, indent=1)
    index += ["", "`headline.json` holds the main numbers for each scheme and method.", "",
              "Tables 1 to 3 and 15 of the article describe terms, methods and attributes and contain no results."]
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf8") as fh:
        fh.write("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
