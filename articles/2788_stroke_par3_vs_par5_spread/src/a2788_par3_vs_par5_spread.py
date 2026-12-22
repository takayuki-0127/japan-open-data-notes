"""2788 基準3の穴と基準5の穴とで、60人の打数の散らばりは何倍違い、上位と下位の差がつくのはどちらの穴なのか？（打数の数え方）

企画166の共通の場（場の種2781、上限なしの打数）をそのまま使い、基準の打数ごとに、打数の標準偏差と、
腕前の上位10人と下位10人の1穴の平均の差を比べる。場を作り直す確かめの種は 2788×100＋k（k＝1〜5）。
腕前の4つの値を1つずつだけ動かす確かめは、場と同じ穴・同じ打の乱数（種2781）で回す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

T0 = time.time()
R = lambda x, n=4: c.round_half_up(x, n)


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def check():
    got = c.field_check()
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - T0, 1))


SRC = "出典：作成者が置いた架空のデータ（記事2788）"


def by_par(S, par, order):
    top, bot = order[:10], order[-10:]
    rows = []
    for k in (3, 4, 5):
        X = S[..., par == k]
        pm = X.mean(axis=(0, 1, 3))
        g = X[:, :, bot].mean() - X[:, :, top].mean()
        v = X.var(); vb = pm.var()                      # 全体の分散と、選手ごとの平均の分散
        rows.append({"par": k, "holes": int((par == k).sum()), "mean": R(X.mean()), "sd": R(X.std()),
                     "top10_mean": R(X[:, :, top].mean()), "bottom10_mean": R(X[:, :, bot].mean()), "gap": R(g),
                     "gap_over_sd": R(g / X.std()), "gap_per_par_stroke": R(g / k), "sd_over_mean": R(X.std() / X.mean()),
                     "sd_player_means": R(pm.std()), "between_player_var_pct": R(vb / v * 100),
                     "gap_all_holes_day": R(g * (par == k).sum())})
    return rows


def main():
    out = {"field_check": check()}
    holes, pl, S = c.simulate_field()
    par = holes["par"]; order = np.argsort(-pl["a"], kind="stable")
    B = by_par(S, par, order); d = {r["par"]: r for r in B}
    X = {k: S[..., par == k] for k in (3, 5)}
    top, bot = order[:10], order[-10:]
    gp = lambda k: X[k][:, :, bot].mean() - X[k][:, :, top].mean()
    day_gap = S[:, :, bot].sum(axis=3).mean() - S[:, :, top].sum(axis=3).mean()
    out["main"] = {"sd_par3": d[3]["sd"], "sd_par5": d[5]["sd"], "sd_ratio_5_over_3": R(X[5].std() / X[3].std()),
                   "gap_par3": d[3]["gap"], "gap_par5": d[5]["gap"], "gap_ratio_5_over_3": R(gp(5) / gp(3)),
                   "gap_diff": R(gp(5) - gp(3)), "sd_player_means_ratio_5_over_3": R(X[5].mean(axis=(0, 1, 3)).std() / X[3].mean(axis=(0, 1, 3)).std()),
                   "gap_per_par_stroke_ratio_5_over_3": R(gp(5) / 5 / (gp(3) / 3)),
                   "gap_day_all": R(day_gap), "gap_day_share_pct": {str(r["par"]): R(S[:, :, bot][..., par == r["par"]].sum(axis=3).mean() / day_gap * 100
                                                                    - S[:, :, top][..., par == r["par"]].sum(axis=3).mean() / day_gap * 100) for r in B},
                   "skill_top10_mean": R(pl["a"][top].mean()), "skill_bottom10_mean": R(pl["a"][bot].mean())}
    out["by_par"] = B
    capd = by_par(c.cap(S, holes), par, order)
    out["by_par_capped"] = capd
    h = []
    for i in range(18):
        Y = S[..., i]
        h.append({"hole": i + 1, "par": int(par[i]), "dist": int(holes["dist"][i]), "sd": R(Y.std()), "gap": R(Y[:, :, bot].mean() - Y[:, :, top].mean())})
    out["holes_range"] = {str(k): {"sd_min_max": [min(q["sd"] for q in h if q["par"] == k), max(q["sd"] for q in h if q["par"] == k)],
                                   "gap_min_max": [min(q["gap"] for q in h if q["par"] == k), max(q["gap"] for q in h if q["par"] == k)]} for k in (3, 4, 5)}
    wcsv(DATA / "holes.csv", h)
    pm3, pm5 = X[3].mean(axis=(0, 1, 3)) - 3, X[5].mean(axis=(0, 1, 3)) - 5
    wcsv(DATA / "players_mean_over.csv", [{"player": f"P{i + 1:02d}", "skill_rank": n + 1, "skill_a": R(pl["a"][i]),
                                           "par3_over": R(pm3[i]), "par5_over": R(pm5[i])} for n, i in enumerate(order)])
    del S, X

    # 腕前の4つの値を1つずつだけ動かす（ほかは腕前 a＝0 の値）
    base = c.players_from(np.zeros(60)); comp = []
    for key, nm in [("L", "1打で進む距離"), ("sig", "距離のばらつき"), ("p", "近くから入る割合"), ("w", "打ちそこない")]:
        h1, p1, rng = c.make_field()
        q = {k: v.copy() for k, v in base.items()}; q[key] = p1[key]
        S1 = c.play(h1, q, c.N_TOUR, rng)
        r = {"moved": nm}
        for k in (3, 4, 5):
            Y = S1[..., par == k]; r[f"gap_par{k}"] = R(Y[:, :, bot].mean() - Y[:, :, top].mean())
        comp.append(r); del S1
    out["one_by_one"] = comp
    out["one_by_one_sum"] = {f"par{k}": R(sum(r[f"gap_par{k}"] for r in comp)) for k in (3, 4, 5)}

    reb = []
    for k in range(1, 6):
        h2, p2, S2 = c.simulate_field(seed=2788 * 100 + k)
        o2 = np.argsort(-p2["a"], kind="stable")
        b = {r["par"]: r for r in by_par(S2, h2["par"], o2)}
        g2 = {q: S2[:, :, o2[-10:]][..., par == q].mean() - S2[:, :, o2[:10]][..., par == q].mean() for q in (3, 5)}
        reb.append({"seed": 278800 + k, "sd_par3": b[3]["sd"], "sd_par5": b[5]["sd"], "sd_ratio": R(S2[..., par == 5].std() / S2[..., par == 3].std()),
                    "gap_par3": b[3]["gap"], "gap_par4": b[4]["gap"], "gap_par5": b[5]["gap"], "gap_ratio": R(g2[5] / g2[3])})
        del S2
    out["rebuild"] = reb
    wcsv(RES / "by_par.csv", B); wcsv(RES / "by_par_capped.csv", capd); wcsv(RES / "one_by_one.csv", comp); wcsv(RES / "rebuild.csv", reb)

    # 図1：散らばりと差
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    col = [BLUE, LIGHT, ORANGE]; x = np.arange(3)
    for ax, k, yl, tt in [(axes[0], "sd", "1穴の打数の標準偏差（打）", "打数の散らばり"), (axes[1], "gap", "下位10人−上位10人の1穴の平均（打）", "腕前の上位と下位の差")]:
        v = [r[k] for r in B]
        ax.bar(x, v, color=col, width=0.58)
        for i, t in enumerate(v):
            ax.text(i, t + max(v) * 0.02, f"{t:.4f}", ha="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"基準{r['par']}" for r in B]); ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel(yl); ax.set_title(tt)
    fig.tight_layout()
    save(fig, "a2788_sd_gap.png", SRC)

    # 図2：60人
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color=GRAY, lw=0.8)
    for v, cc, k in [(pm3, BLUE, 3), (pm5, ORANGE, 5)]:
        ax.scatter(pl["a"], v, s=30, color=cc, label=f"基準{k}の穴（平均の標準偏差{v.std():.4f}打）", alpha=0.9)
    ax.set_xlabel("腕前 a（大きいほど上手）"); ax.set_ylabel("1穴の平均の「打数−基準」（打）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("基準5の穴のほうが、腕前で大きく傾く")
    save(fig, "a2788_players.png", SRC)

    # 図3：1つずつ動かす
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(4)
    for j, (k, cc) in enumerate([(3, BLUE), (5, ORANGE)]):
        v = [r[f"gap_par{k}"] for r in comp]
        ax.bar(x + (j - 0.5) * 0.36, v, 0.34, color=cc, label=f"基準{k}")
        for i, t in enumerate(v):
            ax.text(x[i] + (j - 0.5) * 0.36, max(t, 0) + 0.004, f"{t:.4f}", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(max(r["gap_par3"], r["gap_par5"]) for r in comp) * 1.12)
    ax.set_xticks(x); ax.set_xticklabels([r["moved"] for r in comp]); ax.set_ylabel("下位10人−上位10人の1穴の平均（打）")
    ax.legend(frameon=False); ax.set_title("腕前の4つの値を1つずつだけ動かしたときの差")
    save(fig, "a2788_one_by_one.png", SRC)
    dump(2788, out)


if __name__ == "__main__":
    main()
