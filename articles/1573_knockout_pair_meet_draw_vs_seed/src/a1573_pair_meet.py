"""1573 ある2チームが大会のどこかで当たる割合は、くじとシードとで、強さの順位の組ごとにどう変わるか（勝ち抜き戦）"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK
from knockout import play_bracket, true_rank

SEED = 1573
N = 20000
T = 16
SRC = "出典：架空の大会（作成者が乱数で作成、seed 1573）"
KEY_PAIRS = [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4), (1, 5), (1, 8), (1, 16), (4, 5), (8, 9), (15, 16)]
GROUPS = [("上位4どうし", lambda i, j: j <= 4), ("上位4と5〜8位", lambda i, j: i <= 4 and 5 <= j <= 8),
          ("上位4と9〜16位", lambda i, j: i <= 4 and j >= 9), ("5〜16位どうし", lambda i, j: i >= 5)]


def make_slots(strength, method, seed_sd, rng):
    n = strength.shape[0]
    rows = np.arange(n)[:, None]
    slots = np.empty((n, T), dtype=int)
    if method == "draw":
        slots[:] = np.argsort(rng.random((n, T)), axis=1)
        return slots
    # シード：前の大会の成績の順＝本当の強さ＋振れ（標準偏差 seed_sd）で並べた順
    prev = strength + rng.normal(0.0, seed_sd, size=strength.shape)
    order = np.argsort(-prev, axis=1)  # order[:,0] がシード1位
    swap = rng.random(n) < 0.5  # シード3位・4位を2つ目・3つ目の4枠（山）にくじで置く
    s3 = np.where(swap, 11, 4); s4 = np.where(swap, 4, 11)
    slots[:, 0] = order[:, 0]; slots[:, 15] = order[:, 1]
    slots[rows[:, 0], s3] = order[:, 2]; slots[rows[:, 0], s4] = order[:, 3]
    rest_slots = np.array([s for s in range(T) if s not in (0, 4, 11, 15)])
    perm = np.argsort(rng.random((n, 12)), axis=1)
    slots[:, rest_slots] = np.take_along_axis(order[:, 4:], perm, axis=1)
    return slots


def run(sd, method, seed_sd, n, rng):
    strength = rng.normal(0.0, sd, size=(n, T))
    rank = true_rank(strength) if sd > 0 else np.argsort(rng.random((n, T)), axis=1) + 1
    slots = make_slots(strength, method, seed_sd, rng)
    rounds = play_bracket(slots, strength, rng)
    meet = np.zeros((len(rounds), T + 1, T + 1))
    rows = np.arange(n)[:, None]
    for r, (a, b, w, played) in enumerate(rounds):
        ra = rank[rows, a].ravel(); rb = rank[rows, b].ravel()
        i = np.minimum(ra, rb); j = np.maximum(ra, rb)
        np.add.at(meet[r], (i, j), 1)
    meet /= n
    return meet  # meet[回, i, j]：順位 i と j（i<j）が その回で当たった割合


def pairs_table(m_total, label):
    out = []
    for i in range(1, T + 1):
        for j in range(i + 1, T + 1):
            out.append(dict(method=label, rank_i=i, rank_j=j, meet_pct=round(m_total[i, j] * 100, 2)))
    return out


def group_means(m_total):
    res = {}
    for name, f in GROUPS:
        v = [m_total[i, j] for i in range(1, T + 1) for j in range(i + 1, T + 1) if f(i, j)]
        res[name] = round(float(np.mean(v)) * 100, 2)
    return res


def main():
    rng = np.random.default_rng(SEED)
    base = {}
    for label, method in [("くじ", "draw"), ("シード", "seed")]:
        base[label] = run(0.6, method, 0.6, N, rng)
    tot = {k: v.sum(axis=0) for k, v in base.items()}

    pt = pd.DataFrame(pairs_table(tot["くじ"], "くじ") + pairs_table(tot["シード"], "シード"))
    pt.to_csv(RES / "pairs_all.csv", index=False)
    rnames = ["1回戦", "準々決勝", "準決勝", "決勝"]
    key = []
    for (i, j) in KEY_PAIRS:
        row = dict(rank_i=i, rank_j=j)
        for label in ["くじ", "シード"]:
            row[f"{'draw' if label == 'くじ' else 'seed'}_pct"] = round(tot[label][i, j] * 100, 2)
            for r in range(4):
                row[f"{'draw' if label == 'くじ' else 'seed'}_r{r + 1}_pct"] = round(base[label][r, i, j] * 100, 2)
        for side, label in [("draw", "くじ"), ("seed", "シード")]:
            row[f"{side}_before_sf_pct"] = round((base[label][0, i, j] + base[label][1, i, j]) * 100, 2)
        row["diff_pt"] = round(row["seed_pct"] - row["draw_pct"], 2)
        row["ratio"] = round(row["seed_pct"] / row["draw_pct"], 4)
        key.append(row)
    key = pd.DataFrame(key)
    key.to_csv(RES / "key_pairs.csv", index=False)
    grp = pd.DataFrame([dict(group=g, draw_pct=group_means(tot["くじ"])[g], seed_pct=group_means(tot["シード"])[g]) for g, _ in GROUPS])
    grp["diff_pt"] = (grp["seed_pct"] - grp["draw_pct"]).round(2)
    grp.to_csv(RES / "group_means.csv", index=False)

    sums = {k: round(float(v[np.triu_indices(T + 1, 1)].sum()), 4) for k, v in tot.items()}
    up = np.triu_indices(T + 1, 1)
    sel = (up[0] >= 1)
    drawv = np.round(tot["くじ"][up][sel] * 100, 2)
    seedv = np.round(tot["シード"][up][sel] * 100, 2)
    diff = np.round(seedv - drawv, 2)
    pi, pj = up[0][sel], up[1][sel]

    # 確かめ：強さの標準偏差 × シードの振れ
    rob = []
    for sd in [0.0, 0.3, 0.6, 1.0]:
        md = run(sd, "draw", 0.0, N, rng).sum(axis=0)
        u = md[up][sel] * 100
        row = dict(sd=sd, method="くじ", seed_sd=None, sum_meets=round(float(md[up].sum()), 4),
                   pair_min_pct=round(float(u.min()), 2), pair_max_pct=round(float(u.max()), 2))
        for (i, j) in [(1, 2), (1, 3), (1, 16), (15, 16)]:
            row[f"p{i}_{j}_pct"] = round(md[i, j] * 100, 2)
        row.update({f"g_{k}": v for k, v in group_means(md).items()})
        rob.append(row)
        if sd == 0:
            continue
        for ss in [0.0, 0.6, 1.2]:
            ms = run(sd, "seed", ss, N, rng).sum(axis=0)
            u = ms[up][sel] * 100
            row = dict(sd=sd, method="シード", seed_sd=ss, sum_meets=round(float(ms[up].sum()), 4),
                       pair_min_pct=round(float(u.min()), 2), pair_max_pct=round(float(u.max()), 2))
            for (i, j) in [(1, 2), (1, 3), (1, 16), (15, 16)]:
                row[f"p{i}_{j}_pct"] = round(ms[i, j] * 100, 2)
            row.update({f"g_{k}": v for k, v in group_means(ms).items()})
            rob.append(row)
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    # data：くじとシードの、順位の組ごとの当たった割合（16×16の表）
    for label, fn in [("くじ", "meet_matrix_draw.csv"), ("シード", "meet_matrix_seed.csv")]:
        m = tot[label][1:, 1:] * 100
        m = np.triu(m, 1) + np.triu(m, 1).T
        pd.DataFrame(np.round(m, 2), index=range(1, T + 1), columns=range(1, T + 1)).to_csv(DATA / fn, index_label="rank")

    main_json = dict(seed=SEED, tournaments=N, n_teams=T, strength_sd=0.6, seed_noise_sd=0.6,
                     sum_meets=sums, pair_mean_pct=round(15 / 120 * 100, 2), draw_r1_formula_pct=round(100 / 15, 2),
                     draw_pair_range_pct=[round(float(drawv.min()), 2), round(float(drawv.max()), 2)],
                     seed_pair_range_pct=[round(float(seedv.min()), 2), round(float(seedv.max()), 2)],
                     diff_range_pt=[round(float(diff.min()), 2), round(float(diff.max()), 2)],
                     diff_min_pair=[int(pi[diff.argmin()]), int(pj[diff.argmin()])], diff_max_pair=[int(pi[diff.argmax()]), int(pj[diff.argmax()])],
                     draw_max_pair=[int(pi[drawv.argmax()]), int(pj[drawv.argmax()])], draw_min_pair=[int(pi[drawv.argmin()]), int(pj[drawv.argmin()])],
                     seed_min_pair=[int(pi[seedv.argmin()]), int(pj[seedv.argmin()])],
                     pairs_up_n=int((diff > 0.5).sum()), pairs_down_n=int((diff < -0.5).sum()), pairs_n=int(diff.size),
                     sd0_draw_pair_range_pct=[float(rob.loc[0, "pair_min_pct"]), float(rob.loc[0, "pair_max_pct"])])
    (RES / "a1573_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：順位の組ごとの当たった割合（くじ・シード）
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    vmax = max(drawv.max(), seedv.max())
    for ax, label in zip(axes, ["くじ", "シード"]):
        m = tot[label][1:, 1:] * 100
        m = np.triu(m, 1) + np.triu(m, 1).T
        np.fill_diagonal(m, np.nan)
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(T)); ax.set_xticklabels(range(1, T + 1), fontsize=8)
        ax.set_yticks(range(T)); ax.set_yticklabels(range(1, T + 1), fontsize=8)
        ax.set_xlabel("本当の強さの順位"); ax.set_ylabel("本当の強さの順位")
        ax.set_title(f"{label}の組み合わせ表", fontsize=12)
    fig.colorbar(im, ax=axes, shrink=0.8, label="大会のどこかで当たった割合（%）")
    fig.suptitle("2チームが大会のどこかで当たった割合（16チーム、各2万大会）", fontsize=13, y=0.98)
    save(fig, "a1573_meet_heatmap.png", SRC)

    # 図2：主な組（くじ・シード、回ごとの内訳）
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(key))
    cols = [GRAY, "#a9c9ef", BLUE, INK]
    for side, off, lab in [("draw", -0.2, "くじ"), ("seed", 0.2, "シード")]:
        bottom = np.zeros(len(key))
        for r in range(4):
            v = key[f"{side}_r{r + 1}_pct"].values
            ax.bar(x + off, v, 0.38, bottom=bottom, color=cols[r], edgecolor="white", lw=0.5,
                   label=rnames[r] if side == "draw" else None, hatch=None if side == "draw" else "//")
            bottom += v
    ax.set_xticks(x); ax.set_xticklabels([f"{i}位と{j}位" for i, j in KEY_PAIRS], fontsize=9, rotation=30)
    ax.set_ylabel("大会のどこかで当たった割合（%）"); ax.set_ylim(0, key[["draw_pct", "seed_pct"]].values.max() * 1.15)
    ax.legend(frameon=False, title="当たった回（斜線はシード）", fontsize=8, title_fontsize=8)
    ax.set_title("主な順位の組：くじ（左）とシード（右、斜線）")
    save(fig, "a1573_key_pairs.png", SRC + "　各2万大会")

    # 図3：確かめ（1位と2位、1位と3位）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    sds = [0.3, 0.6, 1.0]
    for ax, col, ttl in zip(axes, ["p1_2_pct", "p1_3_pct"], ["1位と2位が当たった割合", "1位と3位が当たった割合"]):
        for k, (meth, ss, c, lab) in enumerate([("くじ", None, GRAY, "くじ"), ("シード", 0.0, INK, "シード（本当の強さの順）"),
                                                 ("シード", 0.6, ORANGE, "シード（振れ0.6、基本）"), ("シード", 1.2, BLUE, "シード（振れ1.2）")]):
            vals = []
            for sd in sds:
                s = rob[(rob["sd"] == sd) & (rob["method"] == meth)]
                if meth == "シード":
                    s = s[s["seed_sd"] == ss]
                vals.append(float(s[col].iloc[0]))
            ax.bar(np.arange(3) + (k - 1.5) * 0.2, vals, 0.2, color=c, label=lab)
        ax.axhline(12.5, color=GRAY, ls="--", lw=1, label="全部の組の平均 12.5%（作りどおり）")
        ax.set_xticks(range(3)); ax.set_xticklabels([str(s) for s in sds]); ax.set_xlabel("チームの強さの標準偏差")
        ax.set_title(ttl, fontsize=11)
    axes[0].set_ylabel("大会のどこかで当たった割合（%）"); axes[0].set_ylim(0, rob[["p1_2_pct", "p1_3_pct"]].max().max() * 1.15)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("確かめ：強さの差とシードの振れを変えて", fontsize=13, y=1.03)
    save(fig, "a1573_robust.png", SRC + "　各2万大会")

    print(json.dumps(main_json, ensure_ascii=False, indent=1)); print(key.to_string()); print(grp.to_string()); print(rob.to_string())


if __name__ == "__main__":
    main()
