# Audit analysis: training logs + R5 cells. All numbers from on-disk artefacts only.
#   ../.venv/bin/python temp/audit_2026-12-07/final/scripts/analyze.py   (from repo root)
import collections
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path("/home/charles/Robotic-Arm-FB-CPR")
OUT = ROOT / "temp/audit_2026-12-07/final/results/analysis.json"
res = {}

# ---------- training logs ----------
pat = re.compile(r"'(\w+)':\s*(?:np\.float64\()?(-?[0-9.eE+-]+)\)?")
def metric_lines(path):
    out = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        if "'M1'" in line and "np.float64" in line:
            out.append({k: float(v) for k, v in pat.findall(line)})
    return out

def softplus_inv(y):  # y = softplus(x) -> x = log(exp(y)-1)  (approx; losses are means)
    return math.log(math.expm1(y)) if y > 0 else float("-inf")

for name, path in [("fb", "logs/fb_offline.log"), ("fbcpr", "logs/fb_cpr.log")]:
    rows = metric_lines(ROOT / path)
    if not rows:
        continue
    block = {"n_metric_lines_x1000_updates": len(rows)}
    for k in ["M1", "fb_offdiag", "orth_loss", "actor_loss"]:
        if k in rows[-1]:
            block[k + "_last"] = rows[-1][k]; block[k + "_line1"] = rows[1][k] if len(rows) > 1 else None
    if name == "fbcpr":
        last = rows[-1]
        block["disc_expert_loss_last"] = last.get("disc_expert_loss")
        block["disc_train_loss_last"] = last.get("disc_train_loss")
        block["implied_expert_logit_last_approx"] = round(-softplus_inv(last["disc_expert_loss"]), 3) if "disc_expert_loss" in last else None
        block["implied_train_logit_last_approx"] = round(softplus_inv(last["disc_train_loss"]), 3) if "disc_train_loss" in last else None  # softplus(logit)=loss -> logit negative
        block["mean_disc_reward_last"] = last.get("mean_disc_reward")
        block["Q_discriminator_last"] = last.get("Q_discriminator")
        block["Q_fb_last"] = last.get("Q_fb")
        block["actor_loss_last"] = last.get("actor_loss")
        # actor_loss = -Q_disc * E|Q_fb| - Q_fb (metamotivo fb_cpr/agent.py:357-358); means approx
        if all(k in last for k in ("Q_discriminator", "Q_fb", "actor_loss")):
            block["actor_loss_reconstructed_from_means_approx"] = round(
                -last["Q_discriminator"] * abs(last["Q_fb"]) - last["Q_fb"], 1)
        block["discounted_constant_reward_check"] = round(last.get("mean_disc_reward", 0) / (1 - 0.98), 1) if "mean_disc_reward" in last else None
        block["disc_losses_first1000updates"] = rows[1] if len(rows) > 1 else None
    res["train_log_" + name] = block

# eval reward lines per task in both logs (last eval + best-mean reconstruction)
eval_pat = re.compile(r"^(\w+): \{'reward': (?:np\.float64\()?([0-9.eE+-]+)\)?", re.M)
for name, path in [("fb", "logs/fb_offline.log"), ("fbcpr", "logs/fb_cpr.log")]:
    txt = (ROOT / path).read_text(errors="ignore")
    per_task = collections.defaultdict(list)
    for task, rew in eval_pat.findall(txt):
        if task[0].islower() and ("lift" in task or "reach" in task):
            per_task[task].append(float(rew))
    res["eval_" + name] = {t: {"n_evals": len(v), "last": v[-1], "best": max(v)} for t, v in sorted(per_task.items())}

# ---------- R5 cells ----------
def fnum(x):
    try: return float(x)
    except Exception: return None
def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None
def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0]*len(xs); i = 0
    while i < len(order):
        j = i
        while j+1 < len(order) and xs[order[j+1]] == xs[order[i]]: j += 1
        for k in range(i, j+1): r[order[k]] = (i+j)/2+1
        i = j+1
    return r
def pearson(xs, ys):
    p = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(p) < 3: return None
    mx = sum(a for a, _ in p)/len(p); my = sum(b for _, b in p)/len(p)
    den = math.sqrt(sum((a-mx)**2 for a, _ in p) * sum((b-my)**2 for _, b in p))
    return round(sum((a-mx)*(b-my) for a, b in p)/den, 4) if den else None
def spearman(xs, ys):
    p = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    return pearson(ranks([a for a, _ in p]), ranks([b for _, b in p])) if len(p) >= 3 else None
def corr(rows, xk, yk):
    return {"n": len(rows), "pearson": pearson([r[xk] for r in rows], [r[yk] for r in rows]),
            "spearman": spearman([r[xk] for r in rows], [r[yk] for r in rows])}

rows = []
with open(ROOT / "logs/latent_search/r5_cells.csv", newline="") as fh:
    for r in csv.DictReader(fh):
        for k in ["reward_mean", "success", "align", "reward_sd_seeds"]:
            r[k] = fnum(r.get(k))
        r["family"] = "fbcpr" if "fbcpr" in r["ckpt"] else "fb"
        r["stage"] = "best" if r["ckpt"].endswith("best") else "latest"
        r["ttype"] = "reach" if r["task"] == "reach" else "lift"
        rows.append(r)
res["r5_n"] = len(rows)

# reward vs success: pooled (Simpson-prone) / within-cell demeaned / between-cell
groups = collections.defaultdict(list)
for r in rows: groups[(r["ckpt"], r["task"], r["form"], r["cost"])].append(r)
resid = []
for v in groups.values():
    mr, ms = mean([x["reward_mean"] for x in v]), mean([x["success"] for x in v])
    for x in v: resid.append({"dr": x["reward_mean"]-mr, "ds": x["success"]-ms, "tt": x["ttype"]})
cell_means = [{"reward_mean": mean([x["reward_mean"] for x in v]), "success": mean([x["success"] for x in v])}
              for v in groups.values() if len(v) >= 4]
res["corr_reward_success"] = {
    "pooled_all": corr(rows, "reward_mean", "success"),
    "pooled_lift_only": corr([r for r in rows if r["ttype"] == "lift"], "reward_mean", "success"),
    "pooled_reach_only": corr([r for r in rows if r["ttype"] == "reach"], "reward_mean", "success"),
    "pooled_fb_family": corr([r for r in rows if r["family"] == "fb"], "reward_mean", "success"),
    "pooled_fbcpr_family": corr([r for r in rows if r["family"] == "fbcpr"], "reward_mean", "success"),
    "within_cell_demeaned_all": corr(resid, "dr", "ds"),
    "within_cell_demeaned_lift": corr([r for r in resid if r["tt"] == "lift"], "dr", "ds"),
    "within_cell_demeaned_reach": corr([r for r in resid if r["tt"] == "reach"], "dr", "ds"),
    "between_cell_means": corr(cell_means, "reward_mean", "success"),
}
for task in sorted({r["task"] for r in rows}):
    res["corr_reward_success"]["task_" + task] = corr([r for r in rows if r["task"] == task], "reward_mean", "success")

def bins(sub, edges, xk="reward_mean"):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [r for r in sub if r[xk] is not None and lo <= r[xk] < hi]
        out.append({"bin": f"{lo}..{hi}", "n": len(sel), "mean_success": mean([r["success"] for r in sel]),
                    "mean_reward": mean([r["reward_mean"] for r in sel])})
    return out
res["bins_lift_by_reward"] = bins([r for r in rows if r["ttype"] == "lift"], [-1e9, 50, 100, 200, 400, 800, 1e9])
res["bins_by_family_lift"] = {fam: bins([r for r in rows if r["ttype"] == "lift" and r["family"] == fam],
                                        [-1e9, 200, 400, 800, 1e9]) for fam in ("fb", "fbcpr")}
res["corr_align_reward_lift"] = corr([r for r in rows if r["ttype"] == "lift"], "align", "reward_mean")
res["corr_align_success_lift"] = corr([r for r in rows if r["ttype"] == "lift"], "align", "success")
res["top20_by_reward_mean_success"] = mean([r["success"] for r in sorted(rows, key=lambda r: r["reward_mean"], reverse=True)[:20]])
res["top20_by_success_mean_reward"] = mean([r["reward_mean"] for r in sorted(rows, key=lambda r: r["success"], reverse=True)[:20]])

# FB vs FB-CPR paired (same stage/task/form/cost/method); z_reward and SEARCHED separately
def paired_family(method, subset):
    idx = {(r["stage"], r["task"], r["form"], r["cost"]): r for r in subset if r["method"] == method}
    rd, sd = [], []
    for (stage, task, form, cost), a in list(idx.items()):
        if a["family"] == "fb":
            b = idx.get((stage, task, form, cost))
            # idx keyed without family -> rebuild properly below
    # proper rebuild:
    m = {}
    for r in subset:
        if r["method"] == method:
            m[(r["family"], r["stage"], r["task"], r["form"], r["cost"])] = r
    pairs = []
    for (fam, stage, task, form, cost), a in m.items():
        if fam == "fb":
            b = m.get(("fbcpr", stage, task, form, cost))
            if b: pairs.append((a, b))
    rd = [b["reward_mean"]-a["reward_mean"] for a, b in pairs]
    sd = [b["success"]-a["success"] for a, b in pairs]
    return {"method": method, "n_pairs": len(pairs), "mean_reward_delta_cpr_minus_fb": mean(rd),
            "mean_success_delta": mean(sd),
            "reward_wins_cpr": sum(1 for x in rd if x > 0), "success_wins_cpr": sum(1 for x in sd if x > 0),
            "success_ties": sum(1 for x in sd if x == 0)}
res["fb_vs_cpr_paired"] = {
    "all_tasks": [paired_family(m, rows) for m in ("z_reward", "SEARCHED")],
    "lift_only": [paired_family(m, [r for r in rows if r["ttype"] == "lift"]) for m in ("z_reward", "SEARCHED")],
    "lift_excl_far_right": [paired_family(m, [r for r in rows if r["ttype"] == "lift" and r["task"] != "lift_far_right"]) for m in ("z_reward", "SEARCHED")],
    "reach_only_FLAG_fixed_z_protocol": [paired_family(m, [r for r in rows if r["ttype"] == "reach"]) for m in ("z_reward", "SEARCHED")],
}
# far_right share of the reward delta (z_reward)
m = {(r["family"], r["stage"], r["task"]): r for r in rows if r["method"] == "z_reward"}
fr = [(m[("fbcpr", s, "lift_far_right")]["reward_mean"] - m[("fb", s, "lift_far_right")]["reward_mean"]) for s in ("best", "latest")
      if ("fbcpr", s, "lift_far_right") in m and ("fb", s, "lift_far_right") in m]
res["z_reward_far_right_deltas"] = fr

# cost paired comparisons (SEARCHED) per form; + seed SD scale
idx = {(r["form"], r["cost"], r["ckpt"], r["task"]): r for r in rows if r["method"] == "SEARCHED"}
costpairs = []
for form in ("single", "seq"):
    for ca, cb in [("reward", "align"), ("hold", "align"), ("hold", "reward")]:
        rd, sd = [], []
        for ck in sorted({r["ckpt"] for r in rows}):
            for task in sorted({r["task"] for r in rows}):
                a, b = idx.get((form, ca, ck, task)), idx.get((form, cb, ck, task))
                if a and b: rd.append(a["reward_mean"]-b["reward_mean"]); sd.append(a["success"]-b["success"])
        costpairs.append({"form": form, "a_better_minus_b": ca, "b": cb, "n": len(rd),
                          "reward_delta": mean(rd), "success_delta": mean(sd),
                          "reward_wins_a": sum(1 for x in rd if x > 0), "success_wins_a": sum(1 for x in sd if x > 0)})
res["cost_paired_searched"] = costpairs
seedagg = collections.defaultdict(list)
for r in rows:
    if r["method"] == "SEARCHED" and r["reward_sd_seeds"] is not None:
        seedagg[(r["form"], r["cost"])].append(r["reward_sd_seeds"])
res["searched_seed_sd_means"] = {str(k): mean(v) for k, v in sorted(seedagg.items(), key=lambda kv: str(kv[0]))}

# searches vs production z_reward (delta within same form/cost/cell run)
base = {(r["form"], r["cost"], r["ckpt"], r["task"]): r for r in rows if r["method"] == "z_reward"}
formcost = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    b = base.get((r["form"], r["cost"], r["ckpt"], r["task"]))
    if b and r["method"] != "z_reward":
        formcost[(r["form"], r["cost"], r["method"])]["rd"].append(r["reward_mean"]-b["reward_mean"])
        formcost[(r["form"], r["cost"], r["method"])]["sd"].append(r["success"]-b["success"])
res["delta_vs_z_reward_by_search"] = [
    {"form": k[0], "cost": k[1], "method": k[2], "n": len(v["rd"]),
     "mean_reward_delta": mean(v["rd"]), "mean_success_delta": mean(v["sd"]),
     "reward_wins": sum(1 for x in v["rd"] if x > 0)}
    for k, v in sorted(formcost.items(), key=lambda kv: str(kv[0]))]

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=2))
print("WROTE", OUT)
print(json.dumps(res["corr_reward_success"], indent=1))
print("bins_lift", res["bins_lift_by_reward"])
print("bins_family_lift", res["bins_by_family_lift"])
print("fb_vs_cpr", json.dumps(res["fb_vs_cpr_paired"], indent=1))
print("far_right_deltas", fr)
print("cost_paired", costpairs)
print("seed_sd", res["searched_seed_sd_means"])
print("train_fbcpr", res.get("train_log_fbcpr"))
print("train_fb", res.get("train_log_fb"))
for d in res["delta_vs_z_reward_by_search"]:
    if d["method"] in ("SEARCHED", "POP_MEAN", "HYBRID"):
        print(d)
