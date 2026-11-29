"""1549 広げるときに2倍にするか1.5倍にするかで、移し替える鍵の合計と空いたまま使わない枠はどう引きかわるか（架空の表）

架空のプログラムの中の表。最初の枠1,000。鍵ごとに0以上1未満の乱数 u を引き、枠の数 S の表では floor(u×S) を場所とする
（鍵を混ぜる関数の値を枠の数に合わせて縮める、と見なす）。重なったら空きを隣へ順に探す方式。
1つ入れるたびに、詰め具合（入れた鍵÷枠）が線（基本7割）を超えたら、枠を2倍（または1.5倍、端数は切り捨て）にした新しい表を作り、
古い表の枠の順に全部の鍵を移し替える。1万個を入れ終わるまで。探す回数は各1,000回。seed 1549
"""
import json, time
import numpy as np
import pandas as pd
from numba import njit
from common import plt, save, DATA, RES, BLUE, ORANGE, GRAY, INK, GREEN

T0 = time.time()
SEED = 1549
REPS = 1000
S0 = 1000
N_BASE = 10_000
FACTORS = [2.0, 1.5]
F_JP = {2.0: "2倍", 1.5: "1.5倍"}
LINES = [0.5, 0.7, 0.9]
LINE_BASE = 0.7
SRC = "出典：架空の表（作成者が置いた鍵の場所からの乱数・広げる決まり、seed 1549）"


def schedule(n_total, s0, factor, line):
    """式どおりの部分：広げた回ごとの（そのときの鍵の数, 古い枠, 新しい枠）と、最後の枠"""
    S, steps = s0, []
    for c in range(1, n_total + 1):
        if c / S > line:
            newS = int(S * factor)
            steps.append((c, S, newS))
            S = newS
    return steps, S


def sweep(n_max, s0, factor, line):
    """鍵の数 N=1..n_max それぞれで、入れ終わったときの枠の数・それまでに移し替えた鍵の合計（式どおり）"""
    S, moved = s0, 0
    sizes = np.zeros(n_max + 1, np.int64)
    moves = np.zeros(n_max + 1, np.int64)
    for c in range(1, n_max + 1):
        if c / S > line:
            moved += c
            S = int(S * factor)
        sizes[c] = S
        moves[c] = moved
    return sizes, moves


@njit(cache=False)
def fill(u, s0, factor, line):
    """u の順に入れ、広げながら全部入れる。戻り値：最後の表（鍵の番号、空きは-1）、移し替えで見た枠の合計"""
    S = s0
    table = -np.ones(S, np.int64)
    count = 0
    move_probes = 0
    for i in range(u.size):
        p = int(u[i] * S)
        while table[p] != -1:
            p += 1
            if p == S:
                p = 0
        table[p] = i
        count += 1
        if count / S > line:
            newS = int(S * factor)
            nt = -np.ones(newS, np.int64)
            for q in range(S):
                k = table[q]
                if k >= 0:
                    p = int(u[k] * newS)
                    c = 1
                    while nt[p] != -1:
                        p += 1
                        if p == newS:
                            p = 0
                        c += 1
                    nt[p] = k
                    move_probes += c
            table = nt
            S = newS
    return table, move_probes


@njit(cache=False)
def probe_stats(table, u):
    """入っている鍵を探す回数の平均と、ない鍵（場所は一様）を探して「ない」と分かるまでの回数の平均"""
    S = table.size
    hit_sum = 0
    n = 0
    for q in range(S):
        k = table[q]
        if k >= 0:
            h = int(u[k] * S)
            d = q - h
            if d < 0:
                d += S
            hit_sum += d + 1
            n += 1
    # ない鍵：各枠から始めて空きの枠に着くまで
    miss_sum = 0
    # 最初の空きから逆向きにたどる
    e = -1
    for q in range(S):
        if table[q] == -1:
            e = q
            break
    run = 0
    for t in range(S):
        q = (e - t) % S
        if table[q] == -1:
            run = 1
        else:
            run += 1
        miss_sum += run
    return hit_sum / n, miss_sum / S


SIM_MATCH = []


def simulate(n_total, factor, line, reps, rng):
    hit, miss, mp = np.zeros(reps), np.zeros(reps), np.zeros(reps)
    Sfin = schedule(n_total, S0, factor, line)[1]
    for r in range(reps):
        u = rng.random(n_total)
        table, move_probes = fill(u, S0, factor, line)
        SIM_MATCH.append(table.size == Sfin and int((table >= 0).sum()) == n_total)
        hit[r], miss[r] = probe_stats(table, u)
        mp[r] = move_probes
    return hit, miss, mp


r2 = lambda x: float(np.round(x, 2))
r3 = lambda x: float(np.round(x, 3))
rng = np.random.default_rng(SEED)

# 1. 基本：線7割・1万個（式どおりの部分＋探す回数のシミュレーション）
rows = []
steps_tbl = []
for line in LINES:
    for f in FACTORS:
        steps, Sfin = schedule(N_BASE, S0, f, line)
        moved = sum(c for c, _, _ in steps)
        hit, miss, mp = simulate(N_BASE, f, line, REPS, rng)
        rows.append({"line": line, "factor": f, "grows": len(steps), "moved_keys": moved, "moved_per_key": r3(moved / N_BASE),
                     "final_slots": Sfin, "unused_slots": Sfin - N_BASE, "unused_share_pct": r2(100 * (Sfin - N_BASE) / Sfin),
                     "final_load_pct": r2(100 * N_BASE / Sfin), "hit_mean": r3(hit.mean()), "miss_mean": r3(miss.mean()),
                     "miss_p95": r3(np.percentile(miss, 95)), "move_probes_mean": r2(mp.mean())})
        if line == LINE_BASE:
            for j, (c, s_old, s_new) in enumerate(steps):
                steps_tbl.append({"factor": f, "grow_no": j + 1, "keys_when_grown": c, "slots_before": s_old, "slots_after": s_new})
base = pd.DataFrame(rows)
base.to_csv(RES / "by_line_factor_n10000.csv", index=False)
pd.DataFrame(steps_tbl).to_csv(RES / "grow_steps_line70.csv", index=False)

# 2. 入れ終わる数 N を変える（式どおり）。N=1万〜10万のすべての整数
N_MAX = 100_000
Ns = np.arange(10_000, N_MAX + 1)
sw = {}
sweep_rows = []
for line in LINES:
    for f in FACTORS:
        sizes, moves = sweep(N_MAX, S0, f, line)
        sw[(line, f)] = (sizes, moves)
        mpk = moves[Ns] / Ns
        uns = (sizes[Ns] - Ns) / sizes[Ns]
        sweep_rows.append({"line": line, "factor": f,
                           "moved_per_key_mean": r3(mpk.mean()), "moved_per_key_min": r3(mpk.min()), "moved_per_key_max": r3(mpk.max()),
                           "unused_share_mean_pct": r2(100 * uns.mean()), "unused_share_min_pct": r2(100 * uns.min()), "unused_share_max_pct": r2(100 * uns.max())})
swdf = pd.DataFrame(sweep_rows)
swdf.to_csv(RES / "sweep_n10000_100000.csv", index=False)

# 1.5倍のほうが空いた枠が多くなる N の割合（線ごと）
rev = []
for line in LINES:
    s2, m2 = sw[(line, 2.0)]
    s15, m15 = sw[(line, 1.5)]
    more_unused = (s15[Ns] > s2[Ns])
    both_worse = more_unused & (m15[Ns] > m2[Ns])
    rev.append({"line": line, "share_15_more_unused_pct": r2(100 * more_unused.mean()), "share_15_more_moves_pct": r2(100 * (m15[Ns] > m2[Ns]).mean()),
                "share_15_both_worse_pct": r2(100 * both_worse.mean())})
revdf = pd.DataFrame(rev)
revdf.to_csv(RES / "reversal_share.csv", index=False)

# 3. 確かめ：線7割で N=2万・5万の探す回数
chk = []
for n in [20_000, 50_000]:
    for f in FACTORS:
        steps, Sfin = schedule(n, S0, f, LINE_BASE)
        hit, miss, mp = simulate(n, f, LINE_BASE, REPS, rng)
        chk.append({"n": n, "factor": f, "moved_keys": sum(c for c, _, _ in steps), "final_slots": Sfin, "unused_slots": Sfin - n,
                    "final_load_pct": r2(100 * n / Sfin), "hit_mean": r3(hit.mean()), "miss_mean": r3(miss.mean())})
chkdf = pd.DataFrame(chk)
chkdf.to_csv(RES / "check_n20000_50000.csv", index=False)

# data：線7割・N=1万〜10万（1,000おき）の式どおりの値
dd = []
for n in range(10_000, N_MAX + 1, 1000):
    rec = {"n_keys": n}
    for f in FACTORS:
        s, m = sw[(LINE_BASE, f)]
        tag = "x2" if f == 2.0 else "x1_5"
        rec[f"slots_{tag}"] = int(s[n]); rec[f"moved_{tag}"] = int(m[n])
    dd.append(rec)
pd.DataFrame(dd).to_csv(DATA / "line70_by_n.csv", index=False)

b = lambda f, col, line=LINE_BASE: base[(base.line == line) & (base.factor == f)][col].iloc[0]
s_ = lambda f, col, line=LINE_BASE: swdf[(swdf.line == line) & (swdf.factor == f)][col].iloc[0]
main = {
    "setting": {"first_slots": S0, "n_keys": N_BASE, "line_base": LINE_BASE, "lines": LINES, "factors": FACTORS, "reps": REPS, "seed": SEED},
    "base_n10000_line70": {F_JP[f]: {k: (float(b(f, k)) if not isinstance(b(f, k), (np.integer,)) else int(b(f, k)))
                                     for k in ["grows", "moved_keys", "moved_per_key", "final_slots", "unused_slots", "unused_share_pct",
                                               "final_load_pct", "hit_mean", "miss_mean", "move_probes_mean"]} for f in FACTORS},
    "sweep_line70": {F_JP[f]: {k: float(s_(f, k)) for k in swdf.columns if k not in ("line", "factor")} for f in FACTORS},
    "sweep_line70_diff": {"moved_per_key_mean_15_minus_2": r3(s_(1.5, "moved_per_key_mean") - s_(2.0, "moved_per_key_mean")),
                          "moved_per_key_mean_15_over_2": r3(s_(1.5, "moved_per_key_mean") / s_(2.0, "moved_per_key_mean")),
                          "unused_share_mean_2_minus_15_pt": r2(s_(2.0, "unused_share_mean_pct") - s_(1.5, "unused_share_mean_pct"))},
    "n10000_line70_diff": {"moved_15_over_2": r3(b(1.5, "moved_keys") / b(2.0, "moved_keys")), "unused_15_minus_2": int(b(1.5, "unused_slots") - b(2.0, "unused_slots"))},
    "simulation_final_slots_match_formula_all_runs": bool(all(SIM_MATCH)),
    "reversal_line70": {k: float(v) for k, v in revdf[revdf.line == LINE_BASE].iloc[0].items() if k != "line"},
}
with open(RES / "a1549_main.json", "w", encoding="utf-8") as fo:
    json.dump(main, fo, ensure_ascii=False, indent=1)

# 図1：N を変えたときの移し替えの合計÷N と空いた枠の割合（線7割）
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
xs = np.arange(10_000, N_MAX + 1, 50)
cols = {2.0: BLUE, 1.5: ORANGE}
for f in FACTORS:
    s, m = sw[(LINE_BASE, f)]
    axs[0].plot(xs, m[xs] / xs, color=cols[f], label=F_JP[f], lw=1.3)
    axs[1].plot(xs, 100 * (s[xs] - xs) / s[xs], color=cols[f], label=F_JP[f], lw=1.3)
for ax in axs:
    ax.set_xscale("log")
    ax.set_xticks([10_000, 20_000, 50_000, 100_000], ["1万", "2万", "5万", "10万"]); ax.minorticks_off()
    ax.axvline(N_BASE, color=GRAY, lw=0.8, ls=":")
    ax.set_xlabel("入れ終わった鍵の数（対数の目盛り）")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)
axs[0].set_ylabel("移し替えた鍵の合計÷入れた鍵の数")
axs[0].set_title("移し替え：この範囲では1.5倍がいつも多い")
axs[1].set_ylabel("空いたまま使わない枠の割合（%）")
axs[1].set_title("空いた枠：どちらが多いかは入れ終わる数しだい")
fig.suptitle("広げる線7割・最初の枠1,000（式どおり）", y=1.02)
save(fig, "a1549_sweep.png", SRC)

# 図2：1万個のとき（線7割）の比べ（棒、0から）
fig, axs = plt.subplots(1, 3, figsize=(10, 3.8))
items = [("moved_keys", "移し替えた鍵の合計", "{:,.0f}"), ("unused_slots", "空いたまま使わない枠", "{:,.0f}"), ("hit_mean", "入っている鍵を探す回数の平均", "{:.3f}")]
for ax, (col, ttl, fmt) in zip(axs, items):
    vals = [float(b(f, col)) for f in FACTORS]
    ax.bar([F_JP[f] for f in FACTORS], vals, color=[cols[f] for f in FACTORS], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.02, fmt.format(v), ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title(ttl, fontsize=11)
fig.suptitle("1万個で止めたとき（線7割）：この区切りでは1.5倍が移し替えも空いた枠も多い（区切りの当たり方による）", y=1.03)
save(fig, "a1549_n10000.png", SRC)

# 図3：線を変えた確かめ（N=1万〜10万の平均）
fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
x = np.arange(len(LINES)); w = 0.36
for k, f in enumerate(FACTORS):
    d = swdf[swdf.factor == f].sort_values("line")
    v1 = d.moved_per_key_mean.values; v2 = d.unused_share_mean_pct.values
    axs[0].bar(x + (k - 0.5) * w, v1, w, color=cols[f], label=F_JP[f])
    axs[1].bar(x + (k - 0.5) * w, v2, w, color=cols[f], label=F_JP[f])
    for xi, a_, b_ in zip(x + (k - 0.5) * w, v1, v2):
        axs[0].text(xi, a_ + 0.03, f"{a_:.3f}", ha="center", fontsize=8.5)
        axs[1].text(xi, b_ + 0.8, f"{b_:.2f}", ha="center", fontsize=8.5)
for ax in axs:
    ax.set_xticks(x, [f"線{int(l*100)}%" for l in LINES])
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
axs[0].set_ylim(0, swdf.moved_per_key_mean.max() * 1.35)
axs[1].set_ylim(0, swdf.unused_share_mean_pct.max() * 1.35)
axs[0].set_title("移し替えた鍵÷入れた鍵（平均）", fontsize=11)
axs[1].set_title("空いたまま使わない枠の割合（%、平均）", fontsize=11)
fig.suptitle("入れ終わる数を1万〜10万の整数すべてで平均した値（式どおり）", y=1.03)
save(fig, "a1549_lines.png", SRC)

print(json.dumps(main, ensure_ascii=False, indent=1))
print(base.to_string()); print(swdf.to_string()); print(revdf.to_string()); print(chkdf.to_string())
print("sec", round(time.time() - T0, 1))
