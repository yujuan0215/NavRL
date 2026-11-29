"""Final RQ1 evaluation: all seeds, all peek weights, baselines, with encounter metrics."""
import glob, json, sys
from evaluate import evaluate
sets = {"mask_gru": "runs/mask_gru_s[0-9]/policy.pt",
        "peekroute_w003": "runs/peekroute_w003_s*/policy.pt", "peekroute_w005": "runs/peekroute_w005_s*/policy.pt",
        "peekroute_w01": "runs/peekroute_w01_s*/policy.pt", "peekroute_w02": "runs/peekroute_w02_s*/policy.pt",
        "peekroute_w03": "runs/peekroute_w03_s*/policy.pt",
        "null360_gru@fov90": "runs/null360_gru_s*/policy.pt", "oracle_gru_sort": "runs_oraclefix/oracle_gru_sort_s*/policy.pt",
        "mask_gru_fixyaw": "runs/mask_gru_fixyaw_s*/policy.pt", "mask_ff": "runs/mask_ff_s*/policy.pt",
        "mask_gru_peek": "runs/mask_gru_peek_s*/policy.pt"}
only = sys.argv[1].split(",") if len(sys.argv) > 1 else list(sets)
out = sys.argv[2] if len(sys.argv) > 2 else "results_v6.jsonl"
with open(out, "a") as f:
    for name in only:
        for ck in sorted(glob.glob(sets[name])):
            r = evaluate(ck, 2048, 0.0, fov=90.0); r["cond"] = name
            f.write(json.dumps(r) + "\n"); f.flush(); print(name, ck, round(r["success"], 3), flush=True)
