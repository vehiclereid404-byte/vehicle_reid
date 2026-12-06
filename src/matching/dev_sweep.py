"""Development comparison on the val window: appearance only vs appearance + travel time, over the small fixed
threshold list params.yaml matching.dev_thresholds. These are DEVELOPMENT results (thresholds chosen on val),
not an independent evaluation.

    python -m src.matching.dev_sweep

Per setting writes outputs/matching/dev_val_<mode>_t<thr>/ (global_ids.csv, decisions.csv, errors.csv,
errors_explained.csv) and reports/metrics/match_dev_val_<mode>_t<thr>_val.json; the table goes to
reports/matching_dev_sweep_val.csv. errors_explained.csv joins each gt error with the matcher's decision on that
pair (similarity, gap, reason); it uses gt ids and is for analysis only.
"""
import pandas as pd

from src.common.config import ROOT, load_params
from src.common.io import load_embeddings
from src.matching.run import run
from src.evaluation.mtmc_eval import load_gt, score_matching

KEYS = ["IDF1", "IDP", "IDR", "link_precision", "link_recall", "pred_links", "correct_links", "gt_links",
        "pred_multicam_ids", "pred_ids", "gt_ids", "missing_tracks", "singletons_IDF1"]


def explain(errors: pd.DataFrame, decisions: pd.DataFrame, embedded: set) -> pd.DataFrame:
    d = decisions.dropna(subset=["cam_b"]).copy()
    d["track_b"] = d.track_b.astype(int)
    both = pd.concat([d, d.rename(columns={"cam_a": "cam_b", "track_a": "track_b", "cam_b": "cam_a", "track_b": "track_a"})])
    e = errors.merge(both[["cam_a", "track_a", "cam_b", "track_b", "similarity", "gap_s", "time_ok", "decision", "reason"]],
                     on=["cam_a", "track_a", "cam_b", "track_b"], how="left")
    no_emb = [(a not in embedded) or (b not in embedded) for a, b in zip(zip(e.cam_a, e.track_a), zip(e.cam_b, e.track_b))]
    e.loc[no_emb, "reason"] = "no_embedding"
    e["reason"] = e.reason.fillna("similarity_below_report_floor")
    return e


if __name__ == "__main__":
    p = load_params()["matching"]
    base = dict(p["model"]["args"])
    gt_tracks, gt_ids, f, l = load_gt("val")
    rows = []
    for use_time in (False, True):
        for thr in p["dev_thresholds"]:
            name = f"dev_val_{'appearance_time' if use_time else 'appearance'}_t{thr:.2f}"
            spec = {"class": p["model"]["class"], "args": {**base, "sim_threshold": thr, "use_time": use_time}}
            res, pred, decisions = run(name, spec, p["input"], p["reid"], "val")
            embedded = {(c, int(k)) for c in gt_tracks
                        for k in load_embeddings(ROOT / f"outputs/reid/{p['reid']}/{c}.npz")[0]}
            errors = pd.read_csv(ROOT / f"outputs/matching/{name}/errors.csv")
            ex = explain(errors, decisions, embedded)
            ex.to_csv(ROOT / f"outputs/matching/{name}/errors_explained.csv", index=False)
            # Same score on the 160 embedded tracks only (coverage view; the main score keeps all gt tracks).
            emb_tracks = {c: t[t.track_id.isin([k for cam, k in embedded if cam == c])] for c, t in gt_tracks.items()}
            sub = pred[[(c, k) in embedded for c, k in zip(pred.cam, pred.track_id)]]
            m_emb, _ = score_matching(sub, emb_tracks, gt_ids, f, l)
            row = {"mode": "appearance+time" if use_time else "appearance", "threshold": thr,
                   **{k: res[k] for k in KEYS}, "IDF1_embedded_only": m_emb["IDF1"],
                   "false_merges": int((errors.error == "false_merge").sum()),
                   "missed_links": int((errors.error == "missed_link").sum())}
            for r, n in ex[ex.error == "missed_link"].reason.value_counts().items():
                row[f"missed_because_{r}"] = int(n)
            rows.append(row)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    table = pd.DataFrame(rows).fillna(0)
    out = ROOT / "reports/matching_dev_sweep_val.csv"
    table.to_csv(out, index=False)
    print(out.relative_to(ROOT))
