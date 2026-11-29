"""1552 空きを隣へ順に探す方式と、飛ばす幅を鍵ごとに変える方式とで、同じ詰め具合のとき、
埋まった場所の固まりの長さと探す回数はどれだけ違うか（ハッシュ表）
架空のプログラムの中の表。すべて作成者が置いた前提からのシミュレーション（実機の時間は測らない）。seed 1552
"""
import json, time
from math import gcd, log
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN, LIGHT, INK

T0 = time.time()
SEED = 1552
LOADS = [0.5, 0.7, 0.9]
N_ABSENT = 1000
SRC = "出典：架空のプログラムの中の表（作成者が置いた場所の決め方からのシミュレーション、seed 1552）"
rng = np.random.default_rng(SEED)


def coprimes(m):
    return np.array([s for s in range(1, m) if gcd(s, m) == 1])


def neighbor_fill(homes, m):
    """空きを隣へ順に探す方式。埋まる枠の組と、入っている鍵の探す回数の合計は入れる順に関係しないので、
    枠を順に掃いて求める（待っている鍵を先へ送る）。返り値：埋まり（bool, m）と探す回数の合計"""
    cnt = np.bincount(homes, minlength=m)
    occ = np.zeros(m, dtype=bool)
    carry = 0; disp = 0
    for j in range(m):
        carry += cnt[j]
        if carry > 0:
            occ[j] = True; carry -= 1
        disp += carry
    j = 0
    while carry > 0:
        if not occ[j]:
            occ[j] = True; carry -= 1
        disp += carry
        j += 1
    return occ, disp + len(homes)


def keystep_fill(homes, steps, m):
    """飛ばす幅を鍵ごとに変える方式。返り値：埋まり（bool, m）と入っている鍵の探す回数の合計"""
    occ = [False] * m
    total = 0
    for h, s in zip(homes.tolist(), steps.tolist()):
        p = h; c = 1
        while occ[p]:
            p = (p + s) % m; c += 1
        occ[p] = True
        total += c
    return np.array(occ, dtype=bool), total


def run_lengths(occ):
    """輪の形の表で、となり合って埋まった枠の固まりの長さの一覧"""
    m = len(occ)
    if occ.all():
        return np.array([m])
    k = int(np.argmin(occ))           # 空きの枠から始める
    o = np.roll(occ, -k).astype(np.int8)
    d = np.diff(np.concatenate([[0], o, [0]]))
    starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
    return ends - starts


def neighbor_absent_mean(occ):
    """ない鍵（場所はでたらめ）の探す回数の平均：着いた枠から空きまで比べる。全部の枠について正確に平均"""
    L = run_lengths(occ)
    m = len(occ)
    # 長さ L の固まりに着いた位置ごとに、残りの長さ＋1回。固まりの外（空き）なら1回
    return (m - L.sum() + (L * (L + 1) / 2 + L).sum()) / m


def keystep_absent_mean(occ, m, cop, k=N_ABSENT):
    h = rng.integers(0, m, size=k); s = cop[rng.integers(0, len(cop), size=k)]
    c = np.ones(k, dtype=np.int64)
    busy = occ[h]
    while busy.any():
        h[busy] = (h[busy] + s[busy]) % m; c[busy] += 1
        busy = occ[h]
    return c.mean()


def cluster_stats(occ):
    L = run_lengths(occ)
    return dict(n_clusters=len(L), cluster_mean=L.mean(), cluster_slot_weighted=(L ** 2).sum() / L.sum(),
                share_in_cluster_ge10=L[L >= 10].sum() / L.sum(), share_in_cluster_ge30=L[L >= 30].sum() / L.sum())


def one_rep(m, n, cop, steps_pool=None):
    homes = rng.integers(0, m, size=n)
    pool = cop if steps_pool is None else steps_pool
    steps = pool[rng.integers(0, len(pool), size=n)]
    occ_n, tot_n = neighbor_fill(homes, m)
    occ_k, tot_k = keystep_fill(homes, steps, m)
    out = {}
    for name, occ, tot in [("neighbor", occ_n, tot_n), ("keystep", occ_k, tot_k)]:
        r = cluster_stats(occ)
        r["found_probe"] = tot / n
        r["absent_probe"] = neighbor_absent_mean(occ) if name == "neighbor" else keystep_absent_mean(occ, m, pool)
        out[name] = r
    return out, occ_n, occ_k


def formulas(a):
    return dict(neighbor_found=0.5 * (1 + 1 / (1 - a)), neighbor_absent=0.5 * (1 + 1 / (1 - a) ** 2),
                keystep_found=(1 / a) * log(1 / (1 - a)), keystep_absent=1 / (1 - a),
                random_cluster_mean=1 / (1 - a))


rows = []
sample = None
SIZES = [(1000, 1000), (10000, 100), (100000, 10)]
for m, reps in SIZES:
    cop = coprimes(m)
    for load in LOADS:
        n = int(round(load * m))
        acc = {"neighbor": [], "keystep": []}
        for r in range(reps):
            out, on, ok = one_rep(m, n, cop)
            if m == 1000 and load == 0.7 and r == 0:
                sample = (on, ok)
            for k in acc:
                acc[k].append(out[k])
        f = formulas(load)
        for k in acc:
            d = pd.DataFrame(acc[k]).mean()
            rows.append(dict(slots=m, reps=reps, load=load, method=k, **{c: round(float(v), 4) for c, v in d.items()},
                             formula_found=round(f[f"{k}_found"], 4), formula_absent=round(f[f"{k}_absent"], 4),
                             formula_random_cluster_mean=round(f["random_cluster_mean"], 4)))
res = pd.DataFrame(rows)
res.to_csv(RES / "by_size_load.csv", index=False)

# ---- 確かめ：飛ばす幅の種類の数（1種類＝隣へ順に探す方式と同じ）、枠1,000、各200回
rows_k = []
cop = coprimes(1000)
others = rng.permutation(cop[cop != 1])
KS = [1, 2, 4, 10, 40, len(cop)]
for load in [0.7, 0.9]:
    n = int(round(load * 1000))
    for K in KS:
        pool = np.concatenate([[1], others[:K - 1]]) if K < len(cop) else cop
        acc = []
        for r in range(200):
            homes = rng.integers(0, 1000, size=n)
            steps = pool[rng.integers(0, len(pool), size=n)]
            occ, tot = keystep_fill(homes, steps, 1000)
            st = cluster_stats(occ); st["found_probe"] = tot / n
            st["absent_probe"] = keystep_absent_mean(occ, 1000, pool)
            acc.append(st)
        d = pd.DataFrame(acc).mean()
        rows_k.append(dict(load=load, step_kinds=K, **{c: round(float(v), 4) for c, v in d.items()}))
kres = pd.DataFrame(rows_k)
kres.to_csv(RES / "by_step_kinds.csv", index=False)

# ---- データ
pd.DataFrame({"slot": np.arange(1000), "neighbor_occupied": sample[0].astype(int), "keystep_occupied": sample[1].astype(int)}).to_csv(
    DATA / "load70_rep1_occupancy.csv", index=False)


def g(m, load, method, col):
    return float(res[(res.slots == m) & (res.load == load) & (res.method == method)][col].iloc[0])


main = {"seed": SEED, "sizes_reps": SIZES, "base_slots": 1000, "base": {}}
for load in LOADS:
    key = f"load{int(load*100)}"
    main["base"][key] = {}
    for meth in ["neighbor", "keystep"]:
        row = res[(res.slots == 1000) & (res.load == load) & (res.method == meth)].iloc[0]
        main["base"][key][meth] = {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in res.columns if c not in ("method",)}
    main["base"][key]["ratio_cluster_slot_weighted"] = round(g(1000, load, "neighbor", "cluster_slot_weighted") / g(1000, load, "keystep", "cluster_slot_weighted"), 3)
    main["base"][key]["ratio_found_probe"] = round(g(1000, load, "neighbor", "found_probe") / g(1000, load, "keystep", "found_probe"), 3)
    main["base"][key]["ratio_absent_probe"] = round(g(1000, load, "neighbor", "absent_probe") / g(1000, load, "keystep", "absent_probe"), 3)
main["sizes"] = {}
for m, _ in SIZES:
    main["sizes"][str(m)] = {f"load{int(l*100)}": {"ratio_cluster_slot_weighted": round(g(m, l, "neighbor", "cluster_slot_weighted") / g(m, l, "keystep", "cluster_slot_weighted"), 3),
                                                   "ratio_found_probe": round(g(m, l, "neighbor", "found_probe") / g(m, l, "keystep", "found_probe"), 3),
                                                   "ratio_absent_probe": round(g(m, l, "neighbor", "absent_probe") / g(m, l, "keystep", "absent_probe"), 3)} for l in LOADS}
allr = [main["sizes"][s][l][c] for s in main["sizes"] for l in main["sizes"][s] for c in ["ratio_found_probe"]]
main["sizes_ratio_found_range"] = [min(allr), max(allr)]
alla = [main["sizes"][s][l]["ratio_absent_probe"] for s in main["sizes"] for l in main["sizes"][s]]
main["sizes_ratio_absent_range"] = [min(alla), max(alla)]
allc = [main["sizes"][s][l]["ratio_cluster_slot_weighted"] for s in main["sizes"] for l in main["sizes"][s]]
main["sizes_ratio_cluster_range"] = [min(allc), max(allc)]
dev = (res.found_probe - res.formula_found).abs() / res.formula_found
dev2 = (res.absent_probe - res.formula_absent).abs() / res.formula_absent
main["max_rel_dev_from_formula_found_pct"] = round(float(dev.max() * 100), 2)
main["max_rel_dev_from_formula_absent_pct"] = round(float(dev2.max() * 100), 2)
main["max_rel_dev_from_formula_by_size_pct"] = {str(m): {"found": round(float(dev[res.slots == m].max() * 100), 2), "absent": round(float(dev2[res.slots == m].max() * 100), 2)} for m, _ in SIZES}
main["step_kinds_rows"] = kres.to_dict(orient="records")
with open(RES / "a1552_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図1：埋まり方の帯（枠1,000、7割、1回目、最初の200枠）
fig, axs = plt.subplots(2, 1, figsize=(9, 2.9))
cmap = ListedColormap(["#f2f1ec", ORANGE])
cmap2 = ListedColormap(["#f2f1ec", BLUE])
for ax, occ, cm, ttl in [(axs[0], sample[0], cmap, "空きを隣へ順に探す方式"), (axs[1], sample[1], cmap2, "飛ばす幅を鍵ごとに変える方式")]:
    ax.imshow(occ[:200][None, :].astype(int), aspect="auto", cmap=cm, vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks([]); ax.set_title(ttl, fontsize=10.5, loc="left")
    ax.set_xticks([0, 49, 99, 149, 199], ["1", "50", "100", "150", "200"])
    for s in ax.spines.values():
        s.set_visible(False)
axs[1].set_xlabel("枠の番号（表の最初の200枠。色の付いた枠に鍵が入っている）")
fig.suptitle("同じ詰め具合7割でも、埋まった枠のつながり方が違う（1回分の例）", fontsize=12, y=1.04)
fig.tight_layout()
save(fig, "a1552_strip.png", SRC, y=-0.04)

# ---- 図2：固まりの長さと探す回数（枠1,000、各1,000回の平均）
fig, axs = plt.subplots(1, 3, figsize=(11.5, 4))
x = np.arange(len(LOADS)); w = 0.38
for ax, col, ttl, fcol in [(axs[0], "cluster_slot_weighted", "鍵の入っている固まりの長さ", None),
                           (axs[1], "found_probe", "入っている鍵の探す回数", "formula_found"),
                           (axs[2], "absent_probe", "ない鍵の探す回数", "formula_absent")]:
    for j, (meth, c, lab) in enumerate([("neighbor", ORANGE, "空きを隣へ順に探す"), ("keystep", BLUE, "幅を鍵ごとに変える")]):
        v = [g(1000, l, meth, col) for l in LOADS]
        ax.bar(x + (j - 0.5) * w, v, w, color=c, label=lab)
        fv = [g(1000, l, meth, fcol) for l in LOADS] if fcol else v
        if fcol:
            ax.scatter(x + (j - 0.5) * w, fv, marker="_", s=260, color="black", zorder=3, label="式の値" if j == 0 else None)
        for xi, vv, ff in zip(x + (j - 0.5) * w, v, fv):
            ax.text(xi, vv * 0.97 if (fcol and ff > vv * 1.03) else max(vv, ff) * 1.03, f"{round(vv, 4):g}", ha="center", va="top" if (fcol and ff > vv * 1.03) else "bottom", fontsize=7, color="white" if (fcol and ff > vv * 1.03) else INK)
    ax.set_xticks(x, [f"{int(l*100)}%" for l in LOADS]); ax.set_xlabel("詰め具合")
    ax.set_title(ttl, fontsize=11)
    top = max(g(1000, l, mm, cc) for l in LOADS for mm in ["neighbor", "keystep"] for cc in ([col, fcol] if fcol else [col]))
    ax.set_ylim(0, top * 1.15)
axs[0].set_ylabel("枠の数（平均）"); axs[1].set_ylabel("1回に比べた回数（平均）")
axs[0].legend(fontsize=8.5, frameon=False, loc="upper left")
axs[1].legend(fontsize=8.5, frameon=False, loc="upper left")
fig.suptitle("同じ詰め具合で、方式だけを変えた（枠1,000、各1,000回の平均）", fontsize=12.5, y=1.02)
fig.tight_layout()
save(fig, "a1552_cluster_probes.png", SRC, y=-0.03)

# ---- 図3：飛ばす幅の種類の数
fig, ax = plt.subplots(figsize=(8, 4))
xs = np.arange(len(KS)); w = 0.38
for j, (load, c) in enumerate([(0.7, LIGHT), (0.9, BLUE)]):
    v = [float(kres[(kres.load == load) & (kres.step_kinds == K)].found_probe.iloc[0]) for K in KS]
    ax.bar(xs + (j - 0.5) * w, v, w, color=c, label=f"詰め具合{int(load*100)}%")
    for xi, vv in zip(xs + (j - 0.5) * w, v):
        ax.text(xi, vv, f"{round(vv, 4):g}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(xs, [f"{K}種類" + ("\n（隣へ順に）" if K == 1 else "\n（全部）" if K == len(cop) else "") for K in KS])
ax.set_xlabel("飛ばす幅の種類の数（枠1,000、各200回）"); ax.set_ylabel("入っている鍵の探す回数（平均）")
ax.set_ylim(0, kres.found_probe.max() * 1.15)
ax.set_title("幅の種類を増やすと、探す回数は全部の幅を使うときに近づく")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1552_step_kinds.png", SRC, y=-0.1)

print(res.to_string()); print(kres.to_string())
print(json.dumps({k: main[k] for k in main if k.startswith("sizes_") or k.startswith("max_")}, ensure_ascii=False))
print("sec", round(time.time() - T0, 1))
