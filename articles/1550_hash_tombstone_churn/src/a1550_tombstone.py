"""1550 消した場所に「消した」の印を残す方式で、入れて消すのをくり返すと、探す回数はどれだけ増えるか（架空の表）

架空のプログラムの中の表。枠1,000。鍵ごとに乱数で場所（0〜999）を引く。重なったら空きを隣へ順に探す方式。
はじめに 詰め具合（5割・7割・9割）分の鍵を入れる。そのあと「入っている鍵を1つでたらめに選んで消す → 新しい鍵を1つ入れる」を
くり返す（入っている鍵の数はいつも同じ）。消した枠には「消した」の印を残す。探すときは印の枠を飛ばして先へ進む（見た1回に数える）。
新しい鍵は、自分の場所から順に見て、最初に見つかった空きの枠か印の枠に入れる。
「ない」と分かるのは空きの枠に着いたとき。空きの枠が1つもなければ、全部の枠（1,000）を見て止めると置く。
各1,000回。seed 1550
"""
import json, time
import numpy as np
import pandas as pd
from numba import njit
from common import plt, save, DATA, RES, BLUE, ORANGE, GRAY, INK, GREEN

T0 = time.time()
SEED = 1550
REPS = 1000
M = 1000
LOADS = [0.5, 0.7, 0.9]
CHECKS = [0, 500, 1000, 2000, 5000, 10000, 20000, 50000]
CLEAN_SHARE = 0.05  # 確かめ：消した印が枠の5%を超えたら、入っている鍵だけで表を作り直す
SRC = "出典：架空の表（作成者が置いた鍵の場所・消す鍵の選び方からの乱数、seed 1550）"


@njit(cache=False)
def stats(table, home, pos, m):
    n = home.size
    hit = 0
    hmax = 0
    for k in range(n):
        d = pos[k] - home[k]
        if d < 0:
            d += m
        hit += d + 1
        if d + 1 > hmax:
            hmax = d + 1
    tomb = 0
    empty = 0
    e = -1
    for q in range(m):
        if table[q] == -2:
            tomb += 1
        elif table[q] == -1:
            empty += 1
            if e < 0:
                e = q
    miss = 0.0
    mmax = 0
    if e < 0:
        miss = float(m) * m
        mmax = m
    else:
        run = 0
        for t in range(m):
            q = e - t
            if q < 0:
                q += m
            if table[q] == -1:
                run = 1
            else:
                run += 1
            miss += run
            if run > mmax:
                mmax = run
    return hit / n, miss / m, hmax, mmax, tomb, empty


@njit(cache=False)
def rebuild(table, home, pos, m):
    for q in range(m):
        table[q] = -1
    for k in range(home.size):
        p = home[k]
        while table[p] != -1:
            p += 1
            if p == m:
                p = 0
        table[p] = k
        pos[k] = p


@njit(cache=False)
def churn(home0, del_ids, new_homes, checks, m, clean_limit):
    """入れて消すのをくり返す。checks の回数のところで状態を数える。clean_limit>0 なら印がそれを超えたら作り直す"""
    n = home0.size
    table = -np.ones(m, np.int64)
    home = home0.copy()
    pos = np.zeros(n, np.int64)
    rebuild(table, home, pos, m)
    out = np.zeros((checks.size, 6))
    tomb = 0
    rebuilds = 0
    empties = m - n
    gone_at = -1
    ci = 0
    T = del_ids.size
    for t in range(T + 1):
        while ci < checks.size and checks[ci] == t:
            h, ms, hm, mm, tb, em = stats(table, home, pos, m)
            out[ci, 0] = h; out[ci, 1] = ms; out[ci, 2] = hm; out[ci, 3] = mm; out[ci, 4] = tb; out[ci, 5] = em
            ci += 1
        if t == T:
            break
        k = del_ids[t]
        table[pos[k]] = -2
        tomb += 1
        h = new_homes[t]
        p = h
        while table[p] >= 0:
            p += 1
            if p == m:
                p = 0
        if table[p] == -2:
            tomb -= 1
        else:
            empties -= 1
            if empties == 0 and gone_at < 0:
                gone_at = t + 1
        table[p] = k
        home[k] = h
        pos[k] = p
        if clean_limit > 0 and tomb > clean_limit:
            rebuild(table, home, pos, m)
            tomb = 0
            empties = m - n
            rebuilds += 1
    return out, rebuilds, gone_at


def run(m, loads, checks, reps, seed, clean_limit=0):
    rng = np.random.default_rng(seed)
    checks = np.array(checks, np.int64)
    T = int(checks.max())
    res = {}
    rb = {}
    for load in loads:
        n = int(round(load * m))
        acc = np.zeros((reps, checks.size, 6))
        rbs = np.zeros(reps)
        gone = np.zeros(reps)
        for r in range(reps):
            home0 = rng.integers(0, m, n)
            del_ids = rng.integers(0, n, T)
            new_homes = rng.integers(0, m, T)
            acc[r], rbs[r], gone[r] = churn(home0, del_ids, new_homes, checks, m, clean_limit)
        res[load] = acc
        rb[load] = (rbs, gone)
    return res, rb


r2 = lambda x: float(np.round(x, 2))
r3 = lambda x: float(np.round(x, 3))

base, base_rb = run(M, LOADS, CHECKS, REPS, SEED)
CHECKS_CLEAN = [c for c in CHECKS if c <= 10000]  # 作り直す決まりは1,000回ほどで落ち着くので1万回まで
clean, clean_rb = run(M, LOADS, CHECKS_CLEAN, REPS, SEED + 1, clean_limit=int(CLEAN_SHARE * M))
# 確かめ：枠1万（7割）。くり返しを枠の数に合わせて10倍（50万回）にし、回数は100回に減らす
CHECKS10K = [c * 10 for c in CHECKS]
big, big_rb = run(10000, [0.7], CHECKS10K, 100, SEED + 2)

rows = []
for tag, d, ck, mm in [("基本（枠1,000）", base, CHECKS, M), ("印が5%を超えたら作り直す（枠1,000）", clean, CHECKS_CLEAN, M), ("枠1万", big, CHECKS10K, 10000)]:
    for load, acc in d.items():
        mean = acc.mean(axis=0)
        for i, c in enumerate(ck):
            rows.append({"setting": tag, "slots": mm, "load": load, "cycles": c, "cycles_per_slot": c / mm,
                         "hit_mean": r3(mean[i, 0]), "miss_mean": r3(mean[i, 1]), "hit_max_mean": r2(mean[i, 2]), "miss_max_mean": r2(mean[i, 3]),
                         "tombstones_mean": r2(mean[i, 4]), "empty_mean": r2(mean[i, 5]),
                         "no_empty_share_pct": r2(100 * (acc[:, i, 5] == 0).mean())})
df = pd.DataFrame(rows)
df.to_csv(RES / "by_cycles.csv", index=False)

# 主な表：基本の0回・1万回・5万回
def pick(tag, load, c):
    return df[(df.setting == tag) & (df.load == load) & (df.cycles == c)].iloc[0]

B = "基本（枠1,000）"; C = "印が5%を超えたら作り直す（枠1,000）"
main_rows = []
for load in LOADS:
    p0, p1, p2 = pick(B, load, 0), pick(B, load, 10000), pick(B, load, 50000)
    q2 = pick(C, load, 10000)
    main_rows.append({"load": load,
                      "hit_0": p0.hit_mean, "hit_10000": p1.hit_mean, "hit_50000": p2.hit_mean, "hit_ratio_50000": r3(p2.hit_mean / p0.hit_mean),
                      "miss_0": p0.miss_mean, "miss_10000": p1.miss_mean, "miss_50000": p2.miss_mean, "miss_ratio_50000": r3(p2.miss_mean / p0.miss_mean),
                      "tomb_50000": p2.tombstones_mean, "empty_50000": p2.empty_mean, "no_empty_share_50000_pct": p2.no_empty_share_pct,
                      "clean_hit_10000": q2.hit_mean, "clean_miss_10000": q2.miss_mean,
                      "clean_rebuilds_mean_10000": r2(clean_rb[load][0].mean()),
                      "no_empty_from_mean": r2(base_rb[load][1].mean()), "no_empty_from_p5": r2(np.percentile(base_rb[load][1], 5)),
                      "no_empty_from_p95": r2(np.percentile(base_rb[load][1], 95)), "no_empty_reached_share_pct": r2(100 * (base_rb[load][1] > 0).mean())})
mt = pd.DataFrame(main_rows)
mt.to_csv(RES / "summary.csv", index=False)

big_row0, big_rowE = pick("枠1万", 0.7, 0), pick("枠1万", 0.7, CHECKS10K[-1])
main = {
    "setting": {"slots": M, "loads": LOADS, "checks": CHECKS, "reps": REPS, "clean_share": CLEAN_SHARE, "seed": SEED,
                "check_10k": {"slots": 10000, "load": 0.7, "checks": CHECKS10K, "reps": 100}},
    "summary": {str(r["load"]): {k: (float(v) if k != "load" else v) for k, v in r.items() if k != "load"} for r in main_rows},
    "check_10k_load70": {"hit_0": float(big_row0.hit_mean), "hit_end": float(big_rowE.hit_mean), "miss_0": float(big_row0.miss_mean),
                         "miss_end": float(big_rowE.miss_mean), "empty_end": float(big_rowE.empty_mean), "tomb_end": float(big_rowE.tombstones_mean),
                         "miss_ratio_end": r3(big_rowE.miss_mean / big_row0.miss_mean), "hit_ratio_end": r3(big_rowE.hit_mean / big_row0.hit_mean),
                         "no_empty_from_mean": r2(big_rb[0.7][1].mean()), "no_empty_from_per_slot": r3(big_rb[0.7][1].mean() / 10000)},
}
with open(RES / "a1550_main.json", "w", encoding="utf-8") as fo:
    json.dump(main, fo, ensure_ascii=False, indent=1)

# data：1回目（7割）の5万回のあとの表の様子は大きいので、1回目の0回・5万回の枠ごとの状態を置く
rng_d = np.random.default_rng(SEED + 100)
n7 = int(0.7 * M)
home0 = rng_d.integers(0, M, n7)
dids = rng_d.integers(0, n7, 50000)
nh = rng_d.integers(0, M, 50000)


@njit(cache=False)
def churn_state(home0, del_ids, new_homes, m):
    n = home0.size
    table = -np.ones(m, np.int64)
    home = home0.copy()
    pos = np.zeros(n, np.int64)
    rebuild(table, home, pos, m)
    t0 = table.copy()
    for t in range(del_ids.size):
        k = del_ids[t]
        table[pos[k]] = -2
        h = new_homes[t]
        p = h
        while table[p] >= 0:
            p += 1
            if p == m:
                p = 0
        table[p] = k
        home[k] = h
        pos[k] = p
    return t0, table


t0, t1 = churn_state(home0, dids, nh, M)
lab = lambda t: np.where(t >= 0, "key", np.where(t == -2, "deleted_mark", "empty"))
pd.DataFrame({"slot": np.arange(M), "state_new_table": lab(t0), "state_after_50000": lab(t1)}).to_csv(DATA / "slots_load70_run1.csv", index=False)

# 図1：くり返しの回数と「ない」と分かるまでの回数（対数の横軸、0回は左端に置く）
cols = {0.5: GREEN, 0.7: BLUE, 0.9: ORANGE}
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.2))
xpos = lambda c: np.where(np.array(c) == 0, 200, np.array(c))
for load in LOADS:
    d = df[(df.setting == B) & (df.load == load)].sort_values("cycles")
    axs[0].plot(xpos(d.cycles), d.miss_mean, marker="o", color=cols[load], label=f"詰め具合{int(load*100)}%")
    axs[1].plot(xpos(d.cycles), d.hit_mean, marker="o", color=cols[load], label=f"詰め具合{int(load*100)}%")
for ax in axs:
    ax.set_xscale("log")
    ax.set_xticks([200, 1000, 10000, 50000], ["0回\n（新しい表）", "1,000回", "1万回", "5万回"])
    ax.set_xlabel("消して入れるのをくり返した回数")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)
axs[0].set_ylabel("ない鍵を探して「ない」と分かるまでの回数")
axs[0].set_title("ない鍵：空きの枠がなくなると全部の枠を見る")
axs[1].set_ylabel("入っている鍵を探す回数")
axs[1].set_title("入っている鍵：詰め具合が高いほど大きく増える")
fig.suptitle("入っている鍵の数は同じまま（枠1,000、1,000回の平均）", y=1.02)
save(fig, "a1550_by_cycles.png", SRC, y=-0.1)

# 図2：空きの枠と印の枠の数（7割）
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for load in LOADS:
    d = df[(df.setting == B) & (df.load == load)].sort_values("cycles")
    ax.plot(xpos(d.cycles), d.empty_mean, marker="o", color=cols[load], label=f"空きの枠（{int(load*100)}%）")
    ax.plot(xpos(d.cycles), d.tombstones_mean, marker="s", ls="--", color=cols[load], label=f"消した印の枠（{int(load*100)}%）")
ax.set_xscale("log")
ax.set_xticks([200, 1000, 10000, 50000], ["0回\n（新しい表）", "1,000回", "1万回", "5万回"])
ax.set_ylim(0, None)
ax.set_xlabel("消して入れるのをくり返した回数")
ax.set_ylabel("枠の数（1,000のうち）")
ax.set_title("空きの枠が消した印に置きかわっていく（1,000回の平均）")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.25))
save(fig, "a1550_empty_vs_marks.png", SRC, y=-0.2)

# 図3：1万回のあと、そのまま・作り直す決まり・新しい表（棒、0から）
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0))
x = np.arange(len(LOADS)); w = 0.27
fmt = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")
sets = [("新しい表（0回）", "miss_0", "hit_0", GRAY), ("1万回・そのまま", "miss_10000", "hit_10000", ORANGE),
        ("1万回・印が5%を超えたら作り直す", "clean_miss_10000", "clean_hit_10000", BLUE)]
for k, (lab_, cm, ch, c_) in enumerate(sets):
    vm = mt[cm].values; vh = mt[ch].values
    axs[0].bar(x + (k - 1) * w, vm, w, color=c_, label=lab_)
    axs[1].bar(x + (k - 1) * w, vh, w, color=c_, label=lab_)
    for xi, a_, b_ in zip(x + (k - 1) * w, vm, vh):
        axs[0].text(xi, a_ * 1.02 + 3, fmt(a_), ha="center", fontsize=7.5, rotation=90, va="bottom")
        axs[1].text(xi, b_ * 1.02 + 0.05, fmt(b_), ha="center", fontsize=7.5, rotation=90, va="bottom")
for ax in axs:
    ax.set_xticks(x, [f"詰め具合{int(l*100)}%" for l in LOADS])
axs[0].set_ylim(0, mt.miss_10000.max() * 1.35)
axs[1].set_ylim(0, max(mt.hit_10000.max(), mt.clean_hit_10000.max()) * 1.45)
axs[0].set_title("ない鍵を探す回数", fontsize=11)
axs[1].set_title("入っている鍵を探す回数", fontsize=11)
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.1))
fig.suptitle("1万回くり返したあと（枠1,000、1,000回の平均）", y=1.03)
save(fig, "a1550_after_10000.png", SRC, y=-0.13)

print(json.dumps(main, ensure_ascii=False, indent=1))
print(mt.to_string())
print(df[df.setting != B].to_string())
print("sec", round(time.time() - T0, 1))
