"""1548 よく探される鍵を先に入れるか後に入れるかで、探す回数の平均はどれだけ違うか（架空の表）

架空のプログラムの中の表。枠1,000。鍵ごとに乱数で場所（0〜999）を引く。
重なったら空きを隣へ順に探す方式（基本）。詰め具合5割・7割・9割。
鍵ごとの「探される回数」は、人気の順位 r（1が最も人気）に対して 1/r^a に比例すると置く（基本 a=1.0）。
入れる順番：人気の順（よく探される鍵を先に）・でたらめ・人気の逆順（よく探される鍵を後に）。
同じ回の3つの順番は、鍵と場所を共通にして比べる。各1,000回。seed 1548
"""
import json, time
import numpy as np
import pandas as pd
from numba import njit
from common import plt, save, DATA, RES, BLUE, ORANGE, GRAY, INK, GREEN

T0 = time.time()
SEED = 1548
REPS = 1000
M = 1000
LOADS = [0.5, 0.7, 0.9]
A_BASE = 1.0
A_LIST = [0.5, 0.8, 1.0, 1.2]
ORDERS = ["first", "random", "last"]
ORDER_JP = {"first": "よく探される鍵を先に", "random": "でたらめな順", "last": "よく探される鍵を後に"}
SRC = "出典：架空の表（作成者が置いた鍵の場所・探される回数の偏りからの乱数、seed 1548）"


@njit(cache=False)
def insert_neighbor(home, order, m):
    """空きを隣へ順に探す方式。order の順に入れ、鍵ごとの探す回数（見つけるまでに見た枠の数）を返す"""
    table = -np.ones(m, np.int64)
    probes = np.zeros(home.size, np.int64)
    for j in range(order.size):
        i = order[j]
        p = home[i]
        c = 1
        while table[p] != -1:
            p += 1
            if p == m:
                p = 0
            c += 1
        table[p] = i
        probes[i] = c
    return probes


@njit(cache=False)
def insert_step(home, step, order, m):
    """飛ばす幅を鍵ごとに変えて探す方式"""
    table = -np.ones(m, np.int64)
    probes = np.zeros(home.size, np.int64)
    for j in range(order.size):
        i = order[j]
        p = home[i]
        c = 1
        while table[p] != -1:
            p = (p + step[i]) % m
            c += 1
        table[p] = i
        probes[i] = c
    return probes


def weights(n, a):
    w = 1.0 / np.arange(1, n + 1) ** a
    return w / w.sum()


def orders_for(rng, n):
    return {"first": np.arange(n), "random": rng.permutation(n), "last": np.arange(n)[::-1].copy()}


def coprime_steps(m):
    s = np.arange(1, m)
    return s[np.gcd(s, m) == 1]


def run(m, loads, a_list, reps, seed, method="neighbor", keep_rank=False):
    """戻り値：行の list（load, a, order ごとの重み付き平均などを回ごとに）"""
    rng = np.random.default_rng(seed)
    steps_ok = coprime_steps(m)
    out = []
    rank_curve = {}
    for load in loads:
        n = int(round(load * m))
        W = {a: weights(n, a) for a in a_list}
        acc = {(a, o): [] for a in a_list for o in ORDERS}
        unw = {o: [] for o in ORDERS}
        top10 = {o: [] for o in ORDERS}
        sums = {o: [] for o in ORDERS}
        curve = {o: np.zeros(n) for o in ORDERS}
        for r in range(reps):
            home = rng.integers(0, m, n)
            step = steps_ok[rng.integers(0, steps_ok.size, n)] if method == "step" else None
            od = orders_for(rng, n)
            for o in ORDERS:
                pr = insert_neighbor(home, od[o], m) if method == "neighbor" else insert_step(home, step, od[o], m)
                for a in a_list:
                    acc[(a, o)].append(float(W[a] @ pr))
                unw[o].append(pr.mean())
                sums[o].append(int(pr.sum()))
                top10[o].append(pr[:10].mean())
                if keep_rank:
                    curve[o] += pr
        for a in a_list:
            for o in ORDERS:
                v = np.array(acc[(a, o)])
                out.append({"load": load, "a": a, "order": o, "weighted_mean": v.mean(),
                            "weighted_p5": np.percentile(v, 5), "weighted_p95": np.percentile(v, 95),
                            "unweighted_mean": float(np.mean(unw[o])), "top10_mean": float(np.mean(top10[o]))})
        same_sum = all(sums["first"][k] == sums["random"][k] == sums["last"][k] for k in range(reps))
        out.append({"load": load, "a": None, "order": "_check_same_total", "same_total_all_reps": bool(same_sum),
                    "total_diff_max": int(max(max(abs(sums["first"][k] - sums["random"][k]), abs(sums["last"][k] - sums["random"][k])) for k in range(reps)))})
        if keep_rank:
            rank_curve[load] = {o: curve[o] / reps for o in ORDERS}
    return out, rank_curve


def tidy(rows):
    df = pd.DataFrame([r for r in rows if r["order"] in ORDERS])
    chk = pd.DataFrame([r for r in rows if r["order"] == "_check_same_total"])
    return df, chk


r2 = lambda x: float(np.round(x, 2))
r3 = lambda x: float(np.round(x, 3))

# 基本：枠1,000・空きを隣へ順に探す方式・a は4通り（a=1.0 が基本）
rows, curves = run(M, LOADS, A_LIST, REPS, SEED, "neighbor", keep_rank=True)
df, chk = tidy(rows)
base = df[df.a == A_BASE].copy()

# 確かめ：枠1万（9割）・飛ばす幅を変える方式
rows10k, _ = run(10000, [0.9], A_LIST, REPS, SEED + 1, "neighbor")
df10k, chk10k = tidy(rows10k)
rows_st, _ = run(M, LOADS, A_LIST, REPS, SEED + 2, "step")
dfst, chkst = tidy(rows_st)


def summary_table(d, label):
    recs = []
    for (load, a), g in d.groupby(["load", "a"]):
        v = {o: g[g.order == o].iloc[0] for o in ORDERS}
        recs.append({"setting": label, "load": load, "a": a,
                     "first": r3(v["first"].weighted_mean), "random": r3(v["random"].weighted_mean), "last": r3(v["last"].weighted_mean),
                     "last_over_first": r3(v["last"].weighted_mean / v["first"].weighted_mean),
                     "unweighted_first": r3(v["first"].unweighted_mean), "unweighted_random": r3(v["random"].unweighted_mean), "unweighted_last": r3(v["last"].unweighted_mean)})
    return recs


robust = pd.DataFrame(summary_table(df, "枠1,000・空きを隣へ順に探す方式") + summary_table(df10k, "枠1万・空きを隣へ順に探す方式")
                      + summary_table(dfst, "枠1,000・飛ばす幅を鍵ごとに変える方式"))
robust.to_csv(RES / "robust.csv", index=False)

main_tbl = []
for _, r in base.iterrows():
    main_tbl.append({"load": r.load, "order": r.order, "order_jp": ORDER_JP[r.order], "weighted_mean": r3(r.weighted_mean),
                     "weighted_p5": r3(r.weighted_p5), "weighted_p95": r3(r.weighted_p95),
                     "unweighted_mean": r3(r.unweighted_mean), "top10_mean": r3(r.top10_mean)})
main_tbl = pd.DataFrame(main_tbl)
main_tbl.to_csv(RES / "by_load_order.csv", index=False)

# 人気の順位ごとの探す回数（9割、順位の区切りの平均）
bins = [(1, 1), (2, 10), (11, 100), (101, 300), (301, 600), (601, 900)]
rk = []
for load in LOADS:
    n = int(round(load * M))
    for lo, hi in bins:
        if lo > n:
            continue
        hi2 = min(hi, n)
        rec = {"load": load, "rank_from": lo, "rank_to": hi2,
               "share_of_searches_pct": r2(100 * weights(n, A_BASE)[lo - 1:hi2].sum())}
        for o in ORDERS:
            rec[o] = r3(curves[load][o][lo - 1:hi2].mean())
        rk.append(rec)
rk = pd.DataFrame(rk)
rk.to_csv(RES / "by_rank.csv", index=False)

# data：1回目（9割）の鍵
rng_d = np.random.default_rng(SEED + 100)
n9 = int(0.9 * M)
keys = rng_d.choice(1_000_000_000, n9, replace=False) + 1
home = rng_d.integers(0, M, n9)
w9 = weights(n9, A_BASE)
dd = pd.DataFrame({"rank": np.arange(1, n9 + 1), "key": keys, "home_slot": home, "search_share": np.round(w9, 6)})
for o, od in orders_for(rng_d, n9).items():
    dd["probes_" + o] = insert_neighbor(home, od, M)
dd.to_csv(DATA / "keys_load90_run1.csv", index=False)

def RB(l, col):
    d = base[base.load == l].set_index("order").weighted_mean
    v = {"last_over_first": d["last"] / d["first"], "random_over_first": d["random"] / d["first"], "last_minus_first": d["last"] - d["first"]}[col]
    return r3(v)


g = lambda load, o, col="weighted_mean": float(main_tbl[(main_tbl.load == load) & (main_tbl.order == o)][col].iloc[0])
top10_share = {str(l): r2(100 * weights(int(round(l * M)), A_BASE)[:10].sum()) for l in LOADS}
main = {
    "setting": {"slots": M, "loads": LOADS, "reps": REPS, "a_base": A_BASE, "a_list": A_LIST, "seed": SEED},
    "top10_share_of_searches_pct": top10_share,
    "base": {str(l): {o: {"weighted_mean": g(l, o), "unweighted_mean": g(l, o, "unweighted_mean"), "top10_mean": g(l, o, "top10_mean"),
                          "weighted_p5": g(l, o, "weighted_p5"), "weighted_p95": g(l, o, "weighted_p95")} for o in ORDERS}
             | {"last_over_first": RB(l, "last_over_first"), "random_over_first": RB(l, "random_over_first"),
                "last_minus_first": RB(l, "last_minus_first")} for l in LOADS},
    "same_total_probes_all_orders": {"m1000_neighbor": bool(chk.same_total_all_reps.all()), "m10000_neighbor": bool(chk10k.same_total_all_reps.all()),
                                     "m1000_step": bool(chkst.same_total_all_reps.all()),
                                     "m1000_step_total_diff_max": int(chkst.total_diff_max.max())},
    "robust_last_over_first_range": {"min": float(robust.last_over_first.min()), "max": float(robust.last_over_first.max())},
    "robust_last_over_first_neighbor_range": {"min": float(robust[robust.setting.str.contains("隣")].last_over_first.min()),
                                              "max": float(robust[robust.setting.str.contains("隣")].last_over_first.max())},
}

# 図1：詰め具合ごとの重み付き平均（棒、0から）
fig, ax = plt.subplots(figsize=(7.6, 4.4))
x = np.arange(len(LOADS)); wdt = 0.26
cols = {"first": GREEN, "random": GRAY, "last": ORANGE}
for k, o in enumerate(ORDERS):
    vals = [g(l, o) for l in LOADS]
    b = ax.bar(x + (k - 1) * wdt, vals, wdt, color=cols[o], label=ORDER_JP[o])
    for xi, v in zip(x + (k - 1) * wdt, vals):
        ax.text(xi, v + 0.15, f"{v:.3f}", ha="center", fontsize=8.5)
ax.set_xticks(x, [f"詰め具合{int(l*100)}%" for l in LOADS])
ax.set_ylim(0, max(g(l, "last") for l in LOADS) * 1.15)
ax.set_ylabel("探す回数の平均（探される回数で重み付け）")
ax.set_title("同じ鍵・同じ場所でも、入れる順番で重み付きの平均が違う（1,000回の平均）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1548_weighted_by_order.png", SRC)

# 図2：人気の順位ごとの探す回数（9割）
fig, ax = plt.subplots(figsize=(7.6, 4.4))
c9 = curves[0.9]
xs = np.arange(1, n9 + 1)
for o in ORDERS:
    # 10個ずつの平均で線を滑らかにする
    yy = np.convolve(c9[o], np.ones(10) / 10, mode="valid")
    ax.plot(xs[:yy.size] + 4.5, yy, color=cols[o], label=ORDER_JP[o], lw=1.6)
ax.set_xscale("log")
ax.set_xticks([10, 30, 100, 300, 900], ["10", "30", "100", "300", "900"]); ax.minorticks_off()
ax.set_ylim(0, None)
ax.set_xlabel("人気の順位（1がいちばんよく探される。対数の目盛り）")
ax.set_ylabel("その鍵を探す回数（1,000回の平均）")
ax.set_title("詰め具合90%：先に入れた鍵ほど自分の場所の近くに入る")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1548_by_rank.png", SRC)

# 図3：確かめ（後に÷先に）
fig, ax = plt.subplots(figsize=(8.6, 4.8))
mk = {"枠1,000・空きを隣へ順に探す方式": ("o", BLUE), "枠1,000・飛ばす幅を鍵ごとに変える方式": ("s", ORANGE)}
for st, (m_, c_) in mk.items():
    for l, ls in zip(LOADS, [":", "--", "-"]):
        d = robust[(robust.setting == st) & (robust.load == l)].sort_values("a")
        ax.plot(d.a, d.last_over_first, marker=m_, color=c_, ls=ls, label=f"{st}・{int(l*100)}%")
d = robust[robust.setting == "枠1万・空きを隣へ順に探す方式"].sort_values("a")
ax.plot(d.a, d.last_over_first, marker="^", color=INK, ls="-", label="枠1万・空きを隣へ順に探す方式・90%")
ax.axhline(1, color=GRAY, lw=0.8)
ax.set_ylim(0, None)
ax.set_xticks(A_LIST)
ax.set_xlabel("よく探される鍵への偏り a（大きいほど一部の鍵に集まる）")
ax.set_ylabel("後に入れたとき÷先に入れたとき")
ax.set_title("重み付きの平均の比：偏り・詰め具合・方式を変えた確かめ")
ax.legend(frameon=False, fontsize=7, ncol=2)
save(fig, "a1548_robust.png", SRC)

with open(RES / "a1548_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps(main, ensure_ascii=False, indent=1))
print("sec", round(time.time() - T0, 1))
