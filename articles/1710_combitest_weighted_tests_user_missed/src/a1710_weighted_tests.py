"""1710 よく使われる値に重みを付けてテストを選ぶと、使う人が出会う見逃した不具合の割合はどう変わるのか？
企画76の共通の場（種1701）を使い、場面の乱数は種1710。"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as C
from common import BLUE, ORANGE, GRAY, GREEN, INK, save

T0 = time.time()
SEED = 1710
REPS = 1000
N_GRID = [5, 10, 15, 20, 30, 40, 60, 80]
SRC = "出典：架空のプログラムの設定10項目と置いた不具合35件（作成者が乱数で作成、共通の場 seed 1701、場面 seed 1710）"

field = C.make_field()
check = C.field_check(field)
assert check["matches_expected"], check
base = field["base"]
allc = C.all_combos()
faults = field["singles"] + field["pairs"] + field["triples"]
kinds = ["1つの値"] * 10 + ["2項目"] * 20 + ["3項目"] * 5
FM = np.stack([C.fails(allc, x) for x in faults])        # 不具合×組み合わせ：その組み合わせで不具合が起きるか


def weights(p1):
    """使われ方の重み：各項目で値1が p1、残りを等分。項目どうしは関係なし"""
    w = np.ones(len(allc))
    for i, L in enumerate(C.LEVELS):
        pv = np.array([p1] + [(1 - p1) / (L - 1)] * (L - 1))
        w *= pv[allc[:, i]]
    return w / w.sum()


def measure(found, w, fm=FM):
    miss = fm[~found].any(0)
    return {"missed": int((~found).sum()), "user_missed_pct": 100 * float((w * miss).sum()),
            "equal_missed_pct": 100 * float(miss.mean())}


def sims(rng, n, w_pick, w_user, reps=REPS, fm=FM):
    rows = []
    for name, p in (("でたらめ（同じ割合）", None), ("重みで選ぶ", w_pick)):
        for r in range(reps):
            idx = rng.choice(len(allc), n, replace=False, p=p)
            found = fm[:, idx].any(1)
            rows.append({"method": name, "rep": r + 1, "n": n, **measure(found, w_user, fm),
                         **{f"found_{k}": int(found[np.array(kinds) == k].sum()) for k in ("1つの値", "2項目", "3項目")},
                         "_found": found})
    return rows


def summ(df):
    out = []
    for m, g in df.groupby("method", sort=False):
        out.append({"method": m, "n": int(g["n"].iloc[0]), "reps": len(g),
                    "missed_mean": round(g["missed"].mean(), 3),
                    "user_missed_pct_mean": round(g["user_missed_pct"].mean(), 2),
                    "user_missed_pct_p10": round(float(np.quantile(g["user_missed_pct"], 0.1)), 2),
                    "user_missed_pct_p50": round(float(np.quantile(g["user_missed_pct"], 0.5)), 2),
                    "user_missed_pct_p90": round(float(np.quantile(g["user_missed_pct"], 0.9)), 2),
                    "equal_missed_pct_mean": round(g["equal_missed_pct"].mean(), 2)})
    return out


rng = np.random.default_rng(SEED)
W = weights(0.6)
N = len(base)
fault_w = (W[None, :] * FM).sum(1)                       # その不具合に出会う使う人の割合

# ---- 1. 基本のテストと、同じ件数（20件）のでたらめ・重みで選ぶテスト（各1,000回）
base_found = np.array([C.fails(base, x).any() for x in faults])
base_m = measure(base_found, W)
main_rows = sims(rng, N, W, W)
main_df = pd.DataFrame([{k: v for k, v in r.items() if k != "_found"} for r in main_rows])
main_sum = summ(main_df)
win = (main_df[main_df.method == "重みで選ぶ"]["user_missed_pct"].values
       < main_df[main_df.method == "でたらめ（同じ割合）"]["user_missed_pct"].values)

# 不具合ごとの見逃した割合
fault_rows = []
found_arr = {m: np.array([r["_found"] for r in main_rows if r["method"] == m]) for m in ("でたらめ（同じ割合）", "重みで選ぶ")}
for k, x in enumerate(faults):
    fault_rows.append({"kind": kinds[k], "fault": C.fault_name(x), "user_share_pct": round(100 * fault_w[k], 2),
                       "found_by_base": int(base_found[k]),
                       "miss_pct_random": round(100 * (1 - found_arr["でたらめ（同じ割合）"][:, k].mean()), 1),
                       "miss_pct_weighted": round(100 * (1 - found_arr["重みで選ぶ"][:, k].mean()), 1)})
fault_df = pd.DataFrame(fault_rows)
# 使う人が出会う割合の大きさで束ねる
grp = fault_df.groupby("user_share_pct").agg(faults=("fault", "size"), miss_pct_random=("miss_pct_random", "mean"),
                                              miss_pct_weighted=("miss_pct_weighted", "mean")).reset_index()
grp["miss_pct_random"] = grp["miss_pct_random"].round(1)
grp["miss_pct_weighted"] = grp["miss_pct_weighted"].round(1)

# ---- 2. 件数 N を変える（各1,000回）
by_n = []
for n in N_GRID:
    if n == N:                       # 20件は 1. の1,000回をそのまま使う
        by_n.extend(main_sum)
        continue
    d = pd.DataFrame([{k: v for k, v in r.items() if k != "_found"} for r in sims(rng, n, W, W)])
    for s in summ(d):
        by_n.append(s)
by_n_df = pd.DataFrame(by_n)

# ---- 3. 値1の重みを変える（0.4・0.8。選ぶ重みと使う人の重みは同じ。20件、各1,000回）
rob_p = []
for p1 in (0.4, 0.6, 0.8):
    w = weights(p1)
    bm = measure(base_found, w)
    rob_p.append({"p1": p1, "method": "基本のテスト（組をそろえた20件）", "n": N, "reps": 1, "missed_mean": bm["missed"],
                  "user_missed_pct_mean": round(bm["user_missed_pct"], 2), "equal_missed_pct_mean": round(bm["equal_missed_pct"], 2)})
    if p1 == 0.6:
        for s in main_sum:
            rob_p.append({"p1": p1, **{k: s[k] for k in ("method", "n", "reps", "missed_mean", "user_missed_pct_mean", "equal_missed_pct_mean")}})
        continue
    d = pd.DataFrame([{k: v for k, v in r.items() if k != "_found"} for r in sims(rng, N, w, w)])
    for s in summ(d):
        rob_p.append({"p1": p1, **{k: s[k] for k in ("method", "n", "reps", "missed_mean", "user_missed_pct_mean", "equal_missed_pct_mean")}})
rob_p_df = pd.DataFrame(rob_p)

# ---- 4. 不具合の置き方を引き直す（200通り。場と同じ手順で不具合を引き、続けて組をそろえたテストを作る。各100回）
rob_f = []
for s in range(200):
    sg, pr, tr = C.make_faults(rng)
    bs = C.build_cover(rng)
    fl = sg + pr + tr
    fm = np.stack([C.fails(allc, x) for x in fl])
    bf = np.array([C.fails(bs, x).any() for x in fl])
    bm = measure(bf, W, fm)
    d = pd.DataFrame([{k: v for k, v in r.items() if k != "_found"} for r in sims(rng, len(bs), W, W, reps=100, fm=fm)])
    ss = {x["method"]: x for x in summ(d)}
    rob_f.append({"set": s + 1, "n": len(bs), "base_missed": bm["missed"], "base_user_missed_pct": round(bm["user_missed_pct"], 3),
                  "random_missed_mean": ss["でたらめ（同じ割合）"]["missed_mean"],
                  "random_user_missed_pct_mean": ss["でたらめ（同じ割合）"]["user_missed_pct_mean"],
                  "weighted_missed_mean": ss["重みで選ぶ"]["missed_mean"],
                  "weighted_user_missed_pct_mean": ss["重みで選ぶ"]["user_missed_pct_mean"]})
rob_f_df = pd.DataFrame(rob_f)
rf = rob_f_df
rob_f_sum = {
    "sets": len(rf),
    "tests_min_max": [int(rf.n.min()), int(rf.n.max())],
    "weighted_lower_user_missed_share_pct": round(100 * float((rf.weighted_user_missed_pct_mean < rf.random_user_missed_pct_mean).mean()), 1),
    "base_lowest_share_pct": round(100 * float(((rf.base_user_missed_pct <= rf.random_user_missed_pct_mean) &
                                                 (rf.base_user_missed_pct <= rf.weighted_user_missed_pct_mean)).mean()), 1),
    "mean_of_means": {"base": round(rf.base_user_missed_pct.mean(), 2), "random": round(rf.random_user_missed_pct_mean.mean(), 2),
                      "weighted": round(rf.weighted_user_missed_pct_mean.mean(), 2)},
    "missed_mean_of_means": {"base": round(rf.base_missed.mean(), 3), "random": round(rf.random_missed_mean.mean(), 3),
                             "weighted": round(rf.weighted_missed_mean.mean(), 3)},
    "weighted_minus_random_pt": {q: round(float(np.quantile(rf.weighted_user_missed_pct_mean - rf.random_user_missed_pct_mean, p)), 2)
                                 for q, p in (("p10", .1), ("p50", .5), ("p90", .9))},
}

# ---- 書き出し
main = {
    "field_check": check,
    "weights": {"value1": 0.6, "others_3levels": 0.2, "others_2levels": 0.4,
                "top_combo_user_pct": round(100 * float(W.max()), 4)},
    "faults_user_share_pct": {"no_tests_missed_all_user_pct": round(100 * float((W * FM.any(0)).sum()), 2),
                              "max": round(100 * float(fault_w.max()), 2), "min": round(100 * float(fault_w.min()), 2)},
    "base": {"n": N, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in base_m.items()},
             "missed_faults": [C.fault_name(x) for x, fd in zip(faults, base_found) if not fd]},
    "n20": main_sum,
    "n20_weighted_lower_than_random_pct": round(100 * float(win.mean()), 1),
    "n20_found_mean_by_kind": main_df.groupby("method", sort=False)[["found_1つの値", "found_2項目", "found_3項目"]].mean().round(3).to_dict("index"),
    "robust_faults": rob_f_sum,
}
main_df.to_csv(C.DATA / "sims_n20.csv", index=False, encoding="utf-8")
fault_df.to_csv(C.DATA / "faults.csv", index=False, encoding="utf-8")
pd.DataFrame(base + 1, columns=[f"item{i + 1}" for i in range(10)]).rename_axis("test").rename(index=lambda x: x + 1).to_csv(
    C.DATA / "base_tests.csv", encoding="utf-8")
grp.to_csv(C.RES / "by_fault_share.csv", index=False, encoding="utf-8")
by_n_df.to_csv(C.RES / "by_n.csv", index=False, encoding="utf-8")
rob_p_df.to_csv(C.RES / "robust_value1_weight.csv", index=False, encoding="utf-8")
rob_f_df.to_csv(C.RES / "robust_fault_sets.csv", index=False, encoding="utf-8")

# ---- 図1：20件での使う人が出会う見逃しの割合
ms = {s["method"]: s for s in main_sum}
labels = ["基本のテスト\n（組をそろえた20件）", "でたらめに20件\n（1,000回の平均）", "重みで20件\n（1,000回の平均）"]
vals_u = [base_m["user_missed_pct"], ms["でたらめ（同じ割合）"]["user_missed_pct_mean"], ms["重みで選ぶ"]["user_missed_pct_mean"]]
vals_c = [base_m["missed"], ms["でたらめ（同じ割合）"]["missed_mean"], ms["重みで選ぶ"]["missed_mean"]]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for a, vals, ttl, fmt in ((ax[0], vals_u, "使う人が見逃した不具合に出会う割合（%）", "{:.2f}%"),
                          (ax[1], vals_c, "見逃した不具合の数（35件のうち）", "{:g}件")):
    b = a.bar(range(3), vals, color=[GREEN, GRAY, ORANGE])
    for r, v in zip(b, vals):
        a.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=10)
    a.set_xticks(range(3)); a.set_xticklabels(labels, fontsize=9); a.set_ylim(0, max(vals) * 1.2); a.set_title(ttl, fontsize=11)
fig.suptitle("同じ20件でも、重みで選ぶと見逃しの数は増え、出会う割合は減らなかった", fontsize=12)
save(fig, "a1710_n20_compare.png", SRC)

# ---- 図2：不具合に出会う使う人の割合ごとの、見逃した割合
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(grp)); wd = 0.38
ax.bar(x - wd / 2, grp.miss_pct_random, wd, color=GRAY, label="でたらめに20件")
ax.bar(x + wd / 2, grp.miss_pct_weighted, wd, color=ORANGE, label="重みで20件")
ax.set_xticks(x); ax.set_xticklabels([f"{v:g}%\n({n}件)" for v, n in zip(grp.user_share_pct, grp.faults)], fontsize=8.5)
ax.set_xlabel("その不具合に出会う使う人の割合（かっこは不具合の数）"); ax.set_ylabel("見逃した割合（%、1,000回）")
ax.set_ylim(0, 100); ax.legend(frameon=False)
ax.set_title("重みで選ぶと、出会う人の多い不具合は見逃さず、少ない不具合を多く見逃した", fontsize=11.5)
save(fig, "a1710_by_fault_share.png", SRC, y=-0.07)

# ---- 図3：件数 N を変える
fig, ax = plt.subplots(figsize=(8, 4.2))
for m, col in (("でたらめ（同じ割合）", GRAY), ("重みで選ぶ", ORANGE)):
    g = by_n_df[by_n_df.method == m]
    ax.plot(g.n, g.user_missed_pct_mean, "o-", color=col, label=m.replace("（同じ割合）", "に選ぶ"))
ax.plot([N], [base_m["user_missed_pct"]], "s", color=GREEN, ms=9, label="基本のテスト（組をそろえた20件）")
ax.set_xlabel("テストの件数"); ax.set_ylabel("使う人が見逃した不具合に出会う割合（%、平均）")
ax.set_ylim(0, None); ax.legend(frameon=False)
ax.set_title("重みで選ぶほうが低かったのは5件・10件のときだけだった", fontsize=11.5)
save(fig, "a1710_by_n.png", SRC)

with open(C.RES / "a1710_main.json", "w", encoding="utf-8") as fp:
    json.dump(main, fp, ensure_ascii=False, indent=1)
print(json.dumps({k: main[k] for k in ("base", "n20", "n20_weighted_lower_than_random_pct", "robust_faults")}, ensure_ascii=False, indent=1))
print(by_n_df.to_string()); print(rob_p_df.to_string()); print(grp.to_string())
print(f"{time.time() - T0:.1f}秒")
