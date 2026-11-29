"""A1382 印刷してから製本する2つの工程を通る仕事を、どの順に流すかで、全部が終わる時刻はどれだけ違い、
1つ目の工程の短い順に並べるだけではどこまで縮むのか？

架空のC印刷所（印刷の機械1台→製本の機械1台。どの仕事も同じ順に通り、途中で止めない。
2つの工程は同じ並び順で流す）。朝にたまった仕事をすべて並べてから始める。seed 1382
"""
import json, math, time, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1382
SRC = "出典：架空のC印刷所の仕事の札（作成者が置いた印刷と製本の時間からの乱数、seed 1382）"
rng = np.random.default_rng(SEED)


def times(reps, n, mean, cv):
    s2 = math.log(1 + cv ** 2)
    return rng.lognormal(math.log(mean) - s2 / 2, math.sqrt(s2), (reps, n))


def makespan(a, b, order):
    A = np.take_along_axis(a, order, axis=1)
    B = np.take_along_axis(b, order, axis=1)
    c1 = np.cumsum(A, axis=1)
    c2 = np.zeros(a.shape[0])
    for k in range(a.shape[1]):
        c2 = np.maximum(c2, c1[:, k]) + B[:, k]
    return c2


def split_order(a, b):
    """前後に振り分ける並べ方：印刷のほうが短い（または同じ）仕事を印刷の短い順に前へ、
    製本のほうが短い仕事を製本の長い順に後ろへ"""
    first = a <= b
    key = np.where(first, a, 1e9 - b)   # 前の組は印刷の短い順、後ろの組は製本の長い順
    return np.argsort(key, axis=1, kind="stable")


def rules(a, b):
    n = a.shape[1]
    return {
        "来た順": np.tile(np.arange(n), (a.shape[0], 1)),
        "印刷の短い順": np.argsort(a, axis=1, kind="stable"),
        "製本の長い順": np.argsort(-b, axis=1, kind="stable"),
        "前後に振り分ける並べ方": split_order(a, b),
    }


def lower_bound(a, b):
    return np.maximum(a.sum(axis=1) + b.min(axis=1), b.sum(axis=1) + a.min(axis=1))


def evaluate(a, b):
    ms = {k: makespan(a, b, o) for k, o in rules(a, b).items()}
    best = ms["前後に振り分ける並べ方"]
    arrival = ms["来た順"]
    out = {}
    for k, v in ms.items():
        out[k] = {"mean_last_finish": float(v.mean()),
                  "vs_best_pct": float(100 * (v / best - 1).mean()),
                  "closed_pct": float(100 * (arrival - v).mean() / (arrival - best).mean()) if (arrival - best).mean() > 0 else float("nan"),
                  "p_equal_best": float(100 * np.mean(np.isclose(v, best)))}
    out["_lb_ratio"] = float((best / lower_bound(a, b)).mean())
    out["_lb_ratio_min"] = float((best / lower_bound(a, b)).min())
    out["_p_best_eq_lb"] = float(100 * np.mean(np.isclose(best, lower_bound(a, b))))
    return out


# ---- 総当たりで、前後に振り分ける並べ方がいちばん早いことを確かめる（8件・500日）
a8, b8 = times(500, 8, 30.0, 0.6), times(500, 8, 30.0, 0.6)
perms = np.array(list(itertools.permutations(range(8))))
brute_best = np.empty(500)
for i in range(500):
    A = a8[i][perms]; B = b8[i][perms]
    c1 = np.cumsum(A, axis=1); c2 = np.zeros(len(perms))
    for k in range(8):
        c2 = np.maximum(c2, c1[:, k]) + B[:, k]
    brute_best[i] = c2.min()
split8 = makespan(a8, b8, split_order(a8, b8))
brute = {"instances": 500, "jobs": 8, "orders_each": int(len(perms)),
         "p_split_equals_brute_best": float(100 * np.mean(np.isclose(split8, brute_best))),
         "max_abs_diff_min": round(float(np.abs(split8 - brute_best).max()), 6)}

# ---- 基本：10件・印刷と製本の平均30分・ばらつき0.6（標準偏差÷平均）・2万日
N, MEAN_A, MEAN_B, CV, REPS = 10, 30.0, 30.0, 0.6, 20000
a, b = times(REPS, N, MEAN_A, CV), times(REPS, N, MEAN_B, CV)
base = evaluate(a, b)
base_rows = [{"rule": k, **{kk: round(vv, 3) for kk, vv in v.items()}} for k, v in base.items() if not k.startswith("_")]
pd.DataFrame(base_rows).to_csv(RES / "by_rule.csv", index=False)

# 例の1日（基本の最初の日）
ex_rows = []
for k, o in rules(a[:1], b[:1]).items():
    order = o[0]
    t1 = t2 = 0.0
    for pos, j in enumerate(order):
        s1 = t1; t1 = s1 + a[0, j]
        s2 = max(t2, t1); t2 = s2 + b[0, j]
        ex_rows.append({"rule": k, "position": pos + 1, "job": int(j) + 1, "print_min": round(a[0, j], 3), "bind_min": round(b[0, j], 3),
                        "print_start": round(s1, 3), "print_end": round(t1, 3), "bind_start": round(s2, 3), "bind_end": round(t2, 3)})
ex = pd.DataFrame(ex_rows)
ex.to_csv(DATA / "example_day.csv", index=False)
recs = [(d + 1, i + 1, round(a[d, i], 3), round(b[d, i], 3)) for d in range(300) for i in range(N)]
pd.DataFrame(recs, columns=["day", "job", "print_min", "bind_min"]).to_csv(DATA / "jobs_300days.csv", index=False)

# ---- 製本と印刷の重さの比ごと（10件・ばらつき0.6、各1万日）
bal_rows = []
for ratio in [0.5, 0.8, 1.0, 1.25, 2.0]:
    aa, bb = times(10000, N, 30.0, CV), times(10000, N, 30.0 * ratio, CV)
    r = evaluate(aa, bb)
    for k, v in r.items():
        if k.startswith("_"):
            continue
        bal_rows.append({"bind_over_print": ratio, "rule": k, **{kk: round(vv, 3) for kk, vv in v.items()}})
by_balance = pd.DataFrame(bal_rows)
by_balance.to_csv(RES / "by_balance.csv", index=False)

# ---- 確かめ：件数4通り × 重さの比3通り × ばらつき3通り（各3,000日）
grows = []
for n in [5, 10, 20, 40]:
    for ratio in [0.5, 1.0, 2.0]:
        for cv in [0.3, 0.6, 1.0]:
            aa, bb = times(3000, n, 30.0, cv), times(3000, n, 30.0 * ratio, cv)
            r = evaluate(aa, bb)
            for k, v in r.items():
                if k.startswith("_"):
                    continue
                grows.append({"jobs": n, "bind_over_print": ratio, "cv": cv, "rule": k, **{kk: round(vv, 3) for kk, vv in v.items()}})
grid = pd.DataFrame(grows)
grid.to_csv(RES / "grid.csv", index=False)

gs = grid[grid.rule == "印刷の短い順"]
gf = grid[grid.rule == "来た順"]
main = {
    "seed": SEED,
    "base": {"jobs": N, "print_mean_min": MEAN_A, "bind_mean_min": MEAN_B, "cv": CV, "days": REPS,
             "best_over_lower_bound": round(base["_lb_ratio"], 4), "best_over_lower_bound_min": round(base["_lb_ratio_min"], 6), "p_best_equals_lower_bound": round(base["_p_best_eq_lb"], 3)},
    "brute_force_check": brute,
    "by_rule": base_rows,
    "by_balance": by_balance.to_dict("records"),
    "grid_summary": {
        "n_settings": int(len(grid) // 4),
        "print_short_closed_pct_range": [float(gs.closed_pct.min()), float(gs.closed_pct.max())],
        "print_short_closed_pct_by_ratio": gs.groupby("bind_over_print").closed_pct.agg(["min", "max"]).reset_index().to_dict("records"),
        "print_short_vs_best_pct_by_ratio": gs.groupby("bind_over_print").vs_best_pct.agg(["min", "max"]).reset_index().to_dict("records"),
        "arrival_vs_best_pct_range": [float(gf.vs_best_pct.min()), float(gf.vs_best_pct.max())],
        "arrival_vs_best_pct_by_jobs": gf.groupby("jobs").vs_best_pct.agg(["min", "max"]).reset_index().to_dict("records"),
    },
}
(RES / "a1382_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# ---- 図1：並べ方ごとの全部が終わる時刻（基本）
fig, ax = plt.subplots(figsize=(7.4, 4.2))
br = pd.DataFrame(base_rows)
cols = [GRAY, BLUE, LIGHT, GREEN]
ax.bar(br.rule, br.mean_last_finish, color=cols)
for i, (v, d) in enumerate(zip(br.mean_last_finish, br.vs_best_pct)):
    ax.text(i, v + 4, f"{v:.3f}分\n（+{d:.3f}%）", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, br.mean_last_finish.max() * 1.18)
ax.set_ylabel("全部が終わる時刻の平均（分）")
ax.set_title("並べ方ごとの、全部が終わる時刻（10件・2万日）\n括弧は前後に振り分ける並べ方より長い割合")
save(fig, "a1382_by_rule.png", SRC, y=-0.03)

# ---- 図2：製本と印刷の重さの比ごとの、縮んだ割合
fig, ax = plt.subplots(figsize=(7.6, 4.2))
ratios = [0.5, 0.8, 1.0, 1.25, 2.0]
w = 0.38
for i, (rule, col) in enumerate([("印刷の短い順", BLUE), ("製本の長い順", ORANGE)]):
    s_ = by_balance[by_balance.rule == rule]
    xs = np.arange(len(ratios)) + (i - 0.5) * w
    ax.bar(xs, s_.closed_pct, width=w, color=col, label=rule)
    for x, v in zip(xs, s_.closed_pct):
        ax.text(x, v + 1.5, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(np.arange(len(ratios))); ax.set_xticklabels([f"{r}倍" for r in ratios])
ax.set_ylim(0, 112)
ax.set_xlabel("製本の時間の平均 ÷ 印刷の時間の平均")
ax.set_ylabel("来た順からの縮みのうち、届いた割合（%）")
ax.set_title("1つの工程だけを見て並べたときに届く割合（10件・各1万日）\n100%は前後に振り分ける並べ方と同じ縮み")
ax.legend(fontsize=9, loc="upper center", ncol=2)
save(fig, "a1382_by_balance.png", SRC, y=-0.03)

# ---- 図3：確かめ（件数・重さの比・ばらつき）
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
colors = {0.3: GREEN, 0.6: BLUE, 1.0: ORANGE}
for ax, ratio in zip(axes, [0.5, 1.0, 2.0]):
    for cv in [0.3, 0.6, 1.0]:
        s_ = gs[(gs.bind_over_print == ratio) & (gs.cv == cv)]
        ax.plot(range(4), s_.closed_pct, marker="o", color=colors[cv], label=f"ばらつき{cv}")
    ax.set_xticks(range(4)); ax.set_xticklabels(["5", "10", "20", "40"])
    ax.set_title(f"製本÷印刷 {ratio}倍", fontsize=11)
    ax.set_xlabel("仕事の件数")
    ax.set_ylim(0, 105)
axes[0].set_ylabel("印刷の短い順で届いた割合（%）")
axes[0].legend(fontsize=8)
fig.suptitle("置き方を変えた36通り（各3,000日）。ばらつきは時間の標準偏差÷平均", y=1.03, fontsize=11)
save(fig, "a1382_grid.png", SRC, y=-0.07)

print(pd.DataFrame(base_rows).to_string()); print(by_balance.to_string())
print(json.dumps({k: main[k] for k in ["base", "brute_force_check", "grid_summary"]}, ensure_ascii=False, indent=1, default=float))
print("sec", round(time.time() - T0, 1))
