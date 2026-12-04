"""Step 6: build approach_testing.pdf from the machine-readable results.

Every number in the tables is read from experiments/results/ and data/; the prose lives
in experiments/report_text.py and was written after reading those files.

Usage:  python -m experiments.make_report
"""

import csv
import json
from html import escape

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .common import DATA_DIR, RESULTS_DIR, ROOT
from .report_text import SECTIONS

OUT = ROOT / "approach_testing.pdf"
styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.5, leading=9.5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.3, leading=8.8)
H1, H2, H3 = styles["Heading1"], styles["Heading2"], styles["Heading3"]


def para(text, style=BODY):
    return Paragraph(text, style)


def table(rows, col_widths=None, header=True):
    data = [[Paragraph(escape(str(c)), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8") if header else colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def f(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def pm(row, key, nd=3):
    return f"{f(row[key + '_mean'], nd)} ± {f(row[key + '_std'], nd)}"


def read_csv(path):
    with path.open() as fh:
        return list(csv.DictReader(fh))


def nice(method: str) -> str:
    return (method.replace("current_app_scoring(era=True,genre=True)", "CURRENT app scoring (audio+era+genre, as deployed)")
            .replace("current_app_scoring(era=True,genre=False)", "CURRENT app scoring (audio+era)")
            .replace("current_app_scoring(era=False,genre=False)", "CURRENT app scoring (audio only)")
            .replace("current_app_pipeline", "CURRENT app pipeline (popularity gate + shortlist)"))


def bar_chart(labels, values, title):
    d = Drawing(7.2 * inch, 0.2 * inch * len(labels) + 52)
    c = HorizontalBarChart()
    c.x, c.y = 3.1 * inch, 36
    c.width, c.height = 3.9 * inch, 0.2 * inch * len(labels)
    c.data = [list(reversed(values))]
    c.categoryAxis.categoryNames = list(reversed(labels))
    c.categoryAxis.labels.fontSize = 6.3
    c.categoryAxis.labels.boxAnchor = "e"
    c.valueAxis.valueMin = 0
    c.valueAxis.valueMax = 1.0
    c.valueAxis.valueStep = 0.2
    c.valueAxis.labels.fontSize = 7
    c.bars[0].fillColor = colors.HexColor("#4a6fa5")
    d.add(c)
    d.add(String(3.1 * inch, 2, title, fontSize=7.5))
    return d


def experiment_section(exp, r, story):
    story.append(para(f"Experiment {exp}: {escape(r['description'])}", H2))
    story.append(para(SECTIONS[f"{exp}_results"]))
    story.append(para("Development folds (mean ± std over 5 folds; the setting shown was chosen by dev AP):", H3))
    rows = [["Method (selected setting)", "P@5", "P@10", "R@5", "R@10", "AP", "ms"]]
    for sel in sorted(r["selected"], key=lambda s: -s["dev"]["ap_mean"]):
        d = sel["dev"]
        rows.append([nice(sel["label"]), pm(d, "precision@5", 2), pm(d, "precision@10", 2), pm(d, "recall@5"),
                     pm(d, "recall@10"), pm(d, "ap"), f(d["runtime_ms_mean"], 1)])
    rd = r["random_dev"]
    mean = lambda k: sum(x[k] for x in rd) / len(rd)
    rows.append(["random (expected)", f(mean("precision@5"), 2), f(mean("precision@10"), 2), f(mean("recall@5")),
                 f(mean("recall@10")), f(mean("ap")), "0"])
    story.append(table(rows, [2.55 * inch, 0.8 * inch, 0.8 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 0.35 * inch]))
    sel_sorted = sorted(r["selected"], key=lambda s: -s["dev"]["ap_mean"])
    story.append(bar_chart([nice(s["label"])[:58] for s in sel_sorted], [s["dev"]["ap_mean"] for s in sel_sorted],
                           f"{exp}: mean dev average precision (higher is better)"))
    story.append(para("Final untouched test split (one run per selected setting; 95% bootstrap intervals):", H3))
    rows = [["Method", "P@5", "P@10 [95% CI]", "R@5", "R@10 [95% CI]", "AP [95% CI]", "ms"]]
    for t in sorted(r["test"], key=lambda t: -t["ap"]):
        ci = lambda k: f" [{f(t[k + '_ci95'][0], 2)}-{f(t[k + '_ci95'][1], 2)}]" if t.get(k + "_ci95") else ""
        rows.append([nice(t["method"]), f(t["precision@5"], 2), f(t["precision@10"], 2) + ci("precision@10"),
                     f(t["recall@5"]), f(t["recall@10"]) + ci("recall@10"), f(t["ap"]) + ci("ap"), f(t["runtime_ms"], 1)])
    story.append(table(rows, [2.4 * inch, 0.45 * inch, 1.05 * inch, 0.5 * inch, 1.1 * inch, 1.05 * inch, 0.4 * inch]))


def main() -> None:
    summary = json.loads((RESULTS_DIR / "summary.json").read_text())
    matches = read_csv(DATA_DIR / "reccobeats_matches.csv")
    live_rows = read_csv(RESULTS_DIR / "live_pool_results.csv")
    coverage = read_csv(RESULTS_DIR / "retrieval_coverage.csv")
    tops = read_csv(RESULTS_DIR / "top_recommendations_test.csv")
    exps = summary["experiments"]
    story = []

    story += [para("Approach testing: ranking songs for one playlist's vibe", H1), para(SECTIONS["intro"]),
              para("Key findings", H2), para(SECTIONS["findings"]),
              para("1. How the current app ranks (from reading the code)", H2), para(SECTIONS["current_app"])]

    # ---- data
    story += [PageBreak(), para("2. Data", H2), para(SECTIONS["data"])]
    counts, roles = {}, {}
    for r in matches:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        role = r["dataset_role"].split(" (")[0]
        roles[role] = roles.get(role, 0) + 1
    story.append(table([["Match status (197 unique Apple tracks)", "Count"]] + sorted(counts.items()), [3.3 * inch, 0.7 * inch]))
    story.append(Spacer(1, 4))
    story.append(table([["Dataset role", "Count"]] + sorted(roles.items()), [4.6 * inch, 0.7 * inch]))
    story.append(Spacer(1, 4))
    excluded = [r for r in matches if r["status"] in ("not_found", "version_mismatch", "duration_mismatch")]
    story.append(para("Playlist songs that could not be used (absent from ReccoBeats, or only present as another "
                      "version or length -- not resolved by guessing):", SMALL))
    story.append(table([["Pos.", "Title", "Artist", "Status", "Detail"]] +
                       [[r["positions"], r["title"], r["artist"], r["status"], r["note"]] for r in excluded],
                       [0.45 * inch, 1.8 * inch, 1.25 * inch, 0.95 * inch, 2.75 * inch]))
    story.append(Spacer(1, 4))
    amb = sorted([r for r in matches if r["status"] == "ambiguous_popular_copy"], key=lambda r: float(r["copies_max_unit_diff"]))
    story.append(para("Songs with several equally valid ReccoBeats copies whose audio analyses disagree (owner's decision: "
                      "use the most popular copy). Max diff = largest disagreement on any 0-1 feature between copies:", SMALL))
    story.append(table([["Pos.", "Title", "Max diff", "Tempo diff (BPM)", "Same key & mode"]] +
                       [[r["positions"], r["title"], r["copies_max_unit_diff"], r["copies_max_tempo_diff"],
                         r["copies_key_mode_agree"]] for r in amb],
                       [0.7 * inch, 3.0 * inch, 0.8 * inch, 1.1 * inch, 1.1 * inch]))

    dq = summary["data_quality"]
    story += [PageBreak(), para("Data-quality checks", H2), para(SECTIONS["data_quality"])]
    cols = [("playlist_dataset", "Playlist songs"), ("A1_distractors_all_splits", "A1 distractors"),
            ("A2_distractors_all_splits", "A2 distractors")]
    qrows = [["Check"] + [c[1] for c in cols]]
    for k in ("n", "key_undetected(-1)", "missing_release_year", "missing_genre_tags", "loudness_below_-60dB",
              "tempo_above_250_or_zero", "unit_features_outside_0_1", "duplicate_isrcs"):
        qrows.append([k] + [dq[c][k] for c, _ in cols])
    qrows.append(["missing audio values (all features)"] + [sum(dq[c]["missing_audio_values"].values()) for c, _ in cols])
    for k, lab in (("popularity_quartiles", "popularity p10/p25/p50/p75/p90"), ("tempo_quartiles", "tempo BPM p10/p25/p50/p75/p90"),
                   ("release_year_quartiles", "release year min/p25/p50/p75/max")):
        qrows.append([lab] + [" / ".join(str(int(x)) for x in dq[c].get(k, [])) for c, _ in cols])
    qrows.append(["distractors sharing an ISRC/id with a playlist song", dq["distractors_sharing_isrc_or_id_with_playlist"], "", ""])
    story.append(table(qrows, [2.6 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch]))

    # ---- setup
    story += [PageBreak(), para("3. Experimental setup", H2), para(SECTIONS["setup"])]
    srows = [["Split", "Inputs (profile)", "Held-out targets", "A1 pool", "A2 pool", "A1y pool (targets)",
              "A2y pool (targets)", "Live pool"]]
    for name, s in summary["splits"].items():
        srows.append([name, s["n_inputs"], s["n_targets"], s["A1_pool_size"], s["A2_pool_size"],
                      f"{s['A1y_pool_size']} ({s['A1y_targets']})", f"{s['A2y_pool_size']} ({s['A2y_targets']})",
                      s["live_pool_size"]])
    story.append(table(srows, [0.8 * inch, 0.9 * inch, 0.9 * inch, 0.65 * inch, 0.65 * inch, 1.05 * inch, 1.05 * inch, 0.7 * inch]))
    story += [Spacer(1, 6), para("Methods: what is fixed, tuned or learned", H2), para(SECTIONS["methods"])]

    # ---- results
    story += [PageBreak(), para("4. Results", H1)]
    for exp, r in exps.items():
        experiment_section(exp, r, story)
        story.append(PageBreak())

    story += [para("Experiment B: does live ReccoBeats retrieval return the held-out songs at all?", H2), para(SECTIONS["coverage"])]
    crows = [["Split", "Held-out", "Calls", "Tracks returned", "Unique", "Non-English dropped",
              "Held-out retrieved (same rec.)", "(any version)"]]
    for r in coverage:
        crows.append([r["split"], r["n_targets"], r["calls"], r["tracks_returned"], r["raw_unique_retrieved"],
                      r["dropped_non_english"], r["targets_retrieved_strict"], r["targets_retrieved_any_version"]])
    story.append(table(crows, [0.8 * inch, 0.6 * inch, 0.45 * inch, 0.9 * inch, 0.65 * inch, 1.0 * inch, 1.3 * inch, 0.9 * inch]))
    story += [Spacer(1, 6), para("End-to-end on the live pools (retrieval x ranking)", H3), para(SECTIONS["live_results"])]
    by_method = {}
    for r in live_rows:
        by_method.setdefault(r["method"], []).append(r)
    lrows = [["Method", "P@10 (mean, 5 dev folds)", "R@10 (mean, 5 dev folds)", "P@10 (test)", "R@10 (test)"]]
    for m, rs in by_method.items():
        dev = [r for r in rs if r["split"].startswith("dev")]
        tst = [r for r in rs if r["split"] == "test"]
        lrows.append([nice(m), f(sum(float(r["precision@10"]) for r in dev) / len(dev)),
                      f(sum(float(r["recall@10"]) for r in dev) / len(dev)),
                      f(tst[0]["precision@10"]) if tst else "-", f(tst[0]["recall@10"]) if tst else "-"])
    story.append(table(lrows, [3.2 * inch, 1.1 * inch, 1.1 * inch, 0.8 * inch, 0.8 * inch]))

    # ---- diagnostics
    story += [PageBreak(), para("Diagnostics: learned weights and GMM stability", H2), para(SECTIONS["diagnostics"])]
    for exp, r in exps.items():
        for fs, lw in r["learned_weights"].items():
            story.append(para(f"{exp} learned weights [{escape(fs)}]: chosen λ = {lw['chosen_lambda']} "
                              f"(nested dev AP by λ: {escape(json.dumps({k: round(v, 3) for k, v in lw['lambda_dev_ap'].items()}))})", SMALL))
            story.append(table([list(lw["weights"].keys()), [f(v, 2) for v in lw["weights"].values()]]))
            story.append(Spacer(1, 3))
        for name, per in r["gmm_stability"].items():
            rows = [["Split", "Mean pairwise Spearman (5 seeds)", "Min", "All converged", "P@10 across seeds"]]
            for sp, v in per.items():
                rows.append([sp, f(v["mean_pairwise_spearman"]), f(v["min_pairwise_spearman"]), v["all_converged"],
                             ", ".join(f(x, 2) for x in v["precision@10_across_seeds"])])
            story += [para(f"{exp} GMM stability: {escape(name)}", SMALL), table(rows), Spacer(1, 4)]

    # ---- examples
    story += [PageBreak(), para("5. Actual top recommendations (test split, live ReccoBeats pool)", H2), para(SECTIONS["examples"])]
    for m in SECTIONS["example_methods"]:
        rs = [r for r in tops if r["method"] == m]
        if not rs:
            continue
        rows = [["#", "Title", "Artist", "Year", "Pop.", "Spotify"]]
        for r in rs:
            rows.append([r["rank"], r["title"], r["artist"], (r["release_year"] or "-").split(".")[0], r["popularity"],
                         (r["spotify_url"] or "").replace("https://open.spotify.com/track/", "")])
        story.append(KeepTogether([para(f"<b>{escape(nice(m))}</b>", SMALL),
                                   table(rows, [0.25 * inch, 2.3 * inch, 1.9 * inch, 0.45 * inch, 0.4 * inch, 1.9 * inch]),
                                   Spacer(1, 5)]))

    story += [para("6. What our own ranking contributes beyond ReccoBeats", H2), para(SECTIONS["contribution"]),
              para("7. Limitations", H2), para(SECTIONS["limitations"]),
              para("8. Reproducing these results", H2), para(SECTIONS["reproduce"])]

    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.55 * inch, rightMargin=0.55 * inch,
                            topMargin=0.55 * inch, bottomMargin=0.55 * inch, title="Approach testing", author="Max Lane")
    doc.build(story)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
