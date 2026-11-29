"""1551 鍵が10おきに並ぶとき、割った余りで場所を決めると、枠の数1,000と997で何が違うか（ハッシュ表）
架空のプログラムの中の表。すべて作成者が置いた前提からのシミュレーション（実機の時間は測らない）。seed 1551
"""
import json, time
from math import gcd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN, LIGHT

T0 = time.time()
SEED = 1551
REPS = 1000
GRID_REPS = 100
N_ABSENT = 1000
LOADS = [0.5, 0.7, 0.9]
KEYMAX = 1_000_000_000
SRC = "出典：架空のプログラムの中の表（作成者が置いた鍵の並びと場所の決め方からのシミュレーション、seed 1551）"


def insert_neighbor(homes, m):
    """空きを隣へ順に探す方式で入れる。homes: (R, n) の最初の場所。
    返り値：各鍵の探す回数（入れたときに見た枠の数＝あとで見つけるときの比べた回数）と表の埋まり（R, m）"""
    R, n = homes.shape
    occ = np.zeros((R, m), dtype=bool)
    probes = np.zeros((R, n), dtype=np.int64)
    rows = np.arange(R)
    for i in range(n):
        pos = homes[:, i].copy()
        cnt = np.ones(R, dtype=np.int64)
        busy = occ[rows, pos]
        while busy.any():
            pos[busy] = (pos[busy] + 1) % m
            cnt[busy] += 1
            busy = occ[rows, pos]
        occ[rows, pos] = True
        probes[:, i] = cnt
    return probes, occ


def run_from(occ):
    """各枠から右へ続く埋まった枠の数（輪の形）。ない鍵の探す回数＝run+1"""
    R, m = occ.shape
    run = np.zeros((R, m), dtype=np.int64)
    nxt = np.zeros(R, dtype=np.int64)
    # 2周して輪のつながりを正しく数える（全部埋まることはない）
    for _ in range(2):
        for j in range(m - 1, -1, -1):
            nxt = np.where(occ[:, j], np.minimum(nxt + 1, m), 0)
            run[:, j] = nxt
    return run


def chain_stats(homes, m):
    """つないでおく方式：見つける回数＝つながりの中の何番目か、ない鍵＝つながりの長さ（空なら1）"""
    R, n = homes.shape
    succ = np.zeros(R)
    lens = np.zeros((R, m), dtype=np.int64)
    for r in range(R):
        c = np.bincount(homes[r], minlength=m)
        lens[r] = c
        succ[r] = (c * (c + 1) / 2).sum() / n
    return succ, lens


def seq_keys(rng, R, n, step):
    starts = rng.integers(1, (KEYMAX - step * n) // step, size=R) * step
    return starts[:, None] + step * np.arange(n)[None, :]


def rand_mult_keys(rng, R, n, step):
    out = np.empty((R, n), dtype=np.int64)
    for r in range(R):
        s = set()
        while len(s) < n:
            s.update((rng.integers(1, KEYMAX // step, size=n) * step).tolist())
        out[r] = np.array(sorted(s))[rng.permutation(len(s))[:n]]
    return out


def absent_keys(rng, R, keys, step, k=N_ABSENT):
    """表にない、同じ並び（stepの倍数）の鍵"""
    out = np.empty((R, k), dtype=np.int64)
    for r in range(R):
        cand = rng.integers(1, KEYMAX // step, size=k * 2) * step
        cand = cand[~np.isin(cand, keys[r])][:k]
        out[r] = cand
    return out


def measure(keys, absent, m, mode):
    """mode: 'mod'（割った余り）か 'mix'（混ぜる関数：鍵ごとに乱数で引いた場所と見なす）"""
    R, n = keys.shape
    if mode == "mod":
        homes = keys % m
        ahomes = absent % m
    else:
        homes = MIXRNG.integers(0, m, size=keys.shape)
        ahomes = MIXRNG.integers(0, m, size=absent.shape)
    used = np.array([len(np.unique(h)) for h in homes])
    probes, occ = insert_neighbor(homes, m)
    run = run_from(occ)
    rows = np.arange(R)[:, None]
    unsucc = run[rows, ahomes] + 1
    csucc, clens = chain_stats(homes, m)
    cun = np.maximum(clens[rows, ahomes], 1)
    return dict(used_places=used.mean(), keys_per_used_place=(n / used).mean(), used_places_min=int(used.min()), used_places_max=int(used.max()),
                found_probe_mean=probes.mean(), found_probe_max_mean=probes.max(axis=1).mean(),
                absent_probe_mean=unsucc.mean(),
                chain_found_probe_mean=csucc.mean(), chain_absent_probe_mean=cun.mean())


rng = np.random.default_rng(SEED)
MIXRNG = np.random.default_rng(SEED + 1)

# ---- 基本：10おきに並んだ鍵（つづいた並び、始まりは乱数）
rows_base = []
sample_keys = None
for load in LOADS:
    n = int(round(load * 1000))
    keys = seq_keys(rng, REPS, n, 10)
    absent = absent_keys(rng, REPS, keys, 10)
    if load == 0.7:
        sample_keys = keys[0]
    for m in [1000, 997]:
        for mode in ["mod", "mix"]:
            r = measure(keys, absent, m, mode)
            rows_base.append(dict(pattern="seq10", load_label=load, n_keys=n, slots=m, place_rule=mode,
                                  load=round(n / m, 4), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
base = pd.DataFrame(rows_base)
base.to_csv(RES / "base_seq10.csv", index=False)

# ---- 確かめ1：10の倍数だが並びはでたらめ（1〜10億の10の倍数から乱数で引く）
rows_r = []
for load in LOADS:
    n = int(round(load * 1000))
    keys = rand_mult_keys(rng, REPS, n, 10)
    absent = absent_keys(rng, REPS, keys, 10)
    for m in [1000, 997]:
        for mode in ["mod", "mix"]:
            r = measure(keys, absent, m, mode)
            rows_r.append(dict(pattern="random_mult10", load_label=load, n_keys=n, slots=m, place_rule=mode,
                               load=round(n / m, 4), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
randm = pd.DataFrame(rows_r)
randm.to_csv(RES / "random_mult10.csv", index=False)

# ---- 確かめ2：鍵の間隔×枠の数（つづいた並び、詰め具合7割＝700個、各100回）
rows_g = []
STEPS = [1, 2, 3, 5, 7, 10, 25, 100]
SLOTS = [1000, 997, 1024, 999, 1009]
for step in STEPS:
    keys = seq_keys(rng, GRID_REPS, 700, step)
    absent = absent_keys(rng, GRID_REPS, keys, step)
    for m in SLOTS:
        r = measure(keys, absent, m, "mod")
        g = gcd(step, m)
        rows_g.append(dict(step=step, slots=m, gcd=g, formula_used_places=min(700, m // g),
                           used_places=round(r["used_places"], 2), found_probe_mean=round(r["found_probe_mean"], 4),
                           absent_probe_mean=round(r["absent_probe_mean"], 4),
                           chain_found_probe_mean=round(r["chain_found_probe_mean"], 4)))
grid = pd.DataFrame(rows_g)
grid.to_csv(RES / "grid_step_slots.csv", index=False)

# ---- データ：基本の7割、1回目の鍵
pd.DataFrame({"key": sample_keys, "place_mod1000": sample_keys % 1000, "place_mod997": sample_keys % 997}).to_csv(
    DATA / "seq10_load70_rep1_keys.csv", index=False)


def pick(df, load, m, mode):
    return df[(df.load_label == load) & (df.slots == m) & (df.place_rule == mode)].iloc[0]


main = {"seed": SEED, "reps": REPS, "grid_reps": GRID_REPS, "n_absent_per_rep": N_ABSENT,
        "base": {}, "random_mult10": {}}
for load in LOADS:
    key = f"load{int(load*100)}"
    main["base"][key] = {f"{mode}_{m}": {k: (v.item() if hasattr(v, "item") else v) for k, v in pick(base, load, m, mode).items()
                                         if k not in ("pattern", "place_rule")} for m in [1000, 997] for mode in ["mod", "mix"]}
    main["random_mult10"][key] = {f"{mode}_{m}": {k: (v.item() if hasattr(v, "item") else v) for k, v in pick(randm, load, m, mode).items()
                                                  if k not in ("pattern", "place_rule")} for m in [1000, 997] for mode in ["mod", "mix"]}
main["grid_used_places_match_formula"] = bool((grid.used_places == grid.formula_used_places).all())
main["grid_found_probe_range"] = [float(grid.found_probe_mean.min()), float(grid.found_probe_mean.max())]
main["grid_found_probe_all_one_cases"] = int((grid.found_probe_mean == 1).sum())
main["grid_cases"] = int(len(grid))
main["grid_gcd1_cases"] = int((grid.gcd == 1).sum())
main["grid_gcd_gt1_cases"] = int((grid.gcd > 1).sum())
main["grid_gcd_gt1_found_probe_range"] = [float(grid[grid.gcd > 1].found_probe_mean.min()), float(grid[grid.gcd > 1].found_probe_mean.max())]
main["grid_absent_probe_range"] = [float(grid.absent_probe_mean.min()), float(grid.absent_probe_mean.max())]
main["grid_step1_absent_probe_range"] = [float(grid[grid.step == 1].absent_probe_mean.min()), float(grid[grid.step == 1].absent_probe_mean.max())]
with open(RES / "a1551_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図1：使われる場所の数
fig, ax = plt.subplots(figsize=(7.2, 4))
x = np.arange(len(LOADS)); w = 0.26
vals = [[pick(base, l, 1000, "mod").used_places for l in LOADS],
        [pick(base, l, 997, "mod").used_places for l in LOADS],
        [pick(base, l, 1000, "mix").used_places for l in LOADS]]
labs = ["割った余り・枠1,000", "割った余り・枠997", "（参考）混ぜる関数・枠1,000"]
cols = [ORANGE, BLUE, GRAY]
for j in range(3):
    b = ax.bar(x + (j - 1) * w, vals[j], w, color=cols[j], label=labs[j])
    for xi, v in zip(x + (j - 1) * w, vals[j]):
        ax.text(xi, v + 8, f"{round(v, 4):g}", ha="center", fontsize=8.5)
ax.set_xticks(x, [f"{int(l*100)}%（{int(l*1000)}個）" for l in LOADS])
ax.set_xlabel("詰め具合（入れた鍵の数）"); ax.set_ylabel("最初の場所として使われた枠の数")
ax.set_ylim(0, 1000)
ax.set_title("10おきの鍵：枠1,000では最初の場所が100か所だけ")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1551_used_places.png", SRC)

# ---- 図2：探す回数（入っている鍵・ない鍵）
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4))
for ax, col, ttl in [(axs[0], "found_probe_mean", "入っている鍵を見つける"), (axs[1], "absent_probe_mean", "ない鍵で「ない」と分かる")]:
    vals = [[pick(base, l, 1000, "mod")[col] for l in LOADS],
            [pick(base, l, 997, "mod")[col] for l in LOADS],
            [pick(base, l, 1000, "mix")[col] for l in LOADS]]
    for j in range(3):
        ax.bar(x + (j - 1) * w, vals[j], w, color=cols[j], label=labs[j])
        for xi, v in zip(x + (j - 1) * w, vals[j]):
            ax.text(xi, v + 0.05, f"{round(v, 4):g}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, [f"{int(l*100)}%" for l in LOADS])
    ax.set_xlabel("詰め具合"); ax.set_title(ttl, fontsize=11.5)
    ax.set_ylim(0, max(max(v) for v in vals) * 1.18)
axs[0].set_ylabel("1回に比べた回数（平均）")
axs[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("空きを隣へ順に探す方式の探す回数（10おきの鍵、各1,000回の平均）", fontsize=12.5, y=1.03)
save(fig, "a1551_probes.png", SRC)

# ---- 図3：鍵の間隔×枠の数（入っている鍵の探す回数）
fig, ax = plt.subplots(figsize=(8.4, 4.2))
w2 = 0.16
for j, (m, c) in enumerate(zip(SLOTS, [ORANGE, BLUE, GREEN, LIGHT, GRAY])):
    v = [grid[(grid.step == s) & (grid.slots == m)].found_probe_mean.iloc[0] for s in STEPS]
    ax.bar(np.arange(len(STEPS)) + (j - 2) * w2, v, w2, color=c, label=f"枠{m:,}")
    if m == 1000:
        for xi, vv in zip(np.arange(len(STEPS)) + (j - 2) * w2, v):
            ax.text(xi, vv + 0.5, f"{round(vv, 4):g}", ha="center", fontsize=7.5)
ax.set_xticks(np.arange(len(STEPS)), [f"{s}おき" for s in STEPS])
ax.set_xlabel("鍵の間隔（つづいた並び、700個＝詰め具合およそ7割）")
ax.set_ylabel("入っている鍵の探す回数（平均）")
ax.set_ylim(0, grid.found_probe_mean.max() * 1.1)
ax.set_title("間隔と枠の数が公約数を持つと探す回数が増える")
ax.legend(fontsize=8.5, frameon=False, ncol=5, loc="upper left")
save(fig, "a1551_grid.png", SRC)

print(base.to_string()); print(randm.to_string()); print(grid.to_string())
print("sec", round(time.time() - T0, 1))
