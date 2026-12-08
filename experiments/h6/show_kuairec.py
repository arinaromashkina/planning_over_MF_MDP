import json
import sys

d = json.load(open(sys.argv[1]))
s = d["summary"]
cfg = d["config"]
print("file:", sys.argv[1])
print("verdict:", s["verdict"], "| oracle_J:", round(s["oracle_J_mean"], 4),
      "| tau_pos:", cfg["tau_pos"], "| seeds:", cfg["seeds"])
print("data:", d["data"])
print()
print("--- decision replay, REAL clock (primary) ---")
for a, v in s["decision"].items():
    print("%-9s J=%.4f wr=%.4f d_vs_U0=%+.4f CI=[%+.4f, %+.4f] n=%d" % (
        a, v["J_mean"], v["wr_mean"], v["delta_vs_U0"],
        v["delta_ci95"][0], v["delta_ci95"][1], v["n_paired_users"]))
print()
print("--- decision replay, FROZEN clock (Amendment 2) ---")
for a, v in s["decision_frozenclock"].items():
    print("%-9s J=%.4f d_vs_U0=%+.4f CI=[%+.4f, %+.4f]" % (
        a, v["J_mean"], v["delta_vs_U0"], v["delta_ci95"][0], v["delta_ci95"][1]))
print()
print("--- per-seed deltas vs U0 (real clock) ---")
for a in ("U1", "U2", "U3", "U4", "Static"):
    ds = ["%+.4f" % p["delta"] for p in s["decision"][a]["per_seed"]]
    print("%-9s" % a, ds)
print()
print("--- ranking (next-positive, test window) ---")
for a, v in s["ranking"].items():
    print("%-9s R@10=%.4f MRR@10=%.4f medrank=%.0f d_r10=%+.5f CI=[%+.5f, %+.5f]" % (
        a, v["recall_at_10"], v["mrr_at_10"], v["median_rank"],
        v["delta_r10_vs_U0"], v["delta_r10_ci95"][0], v["delta_r10_ci95"][1]))
print()
print("--- diagnostic (predictive, 300-user subsample) ---")
for a, v in s["diagnostic"].items():
    print("%-9s logloss=%.4f auc=%.4f ece=%.4f" % (a, v["log_loss"], v["auc"], v["ece"]))
print()
print("--- U4 selections per seed ---")
for sel in s["u4_selections"]:
    print(sel)
