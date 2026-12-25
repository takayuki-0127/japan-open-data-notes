"""3637 飛び地だけを毎年抜く（全部・半分）と、15年後の株の数はどうなるか（種の飛び方）

共通の場（場の種3633）の「近くにそろう」飛び方に、平均20m飛ぶ種を0.5%まぜ、15年・200回。
縦・横・斜めに3マス以内の株をつなげて1つのかたまりとし、株のいちばん多いかたまりを本体、ほかを飛び地とする。
抜く・抜かないの乱数は [3637, 回の番号]（作り直しは [3637, 場の種, 回の番号]）。
"""
import csv
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from common import (grow, distance, edge_mean, field_check, rounded, mean_band, ratio_band, share_band, q_inv, reach, pack, far_speed, round_half_up,
                    FIELD_EXPECTED, FIELD_SEED, START, HALF, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

REDO = (363301, 363302, 363303, 363304, 363305)
KINDS = {"もとのまま": {}, "ばらつく": {"kernel": "wide"}, "まれに遠くへ飛ぶ": {"kernel": "far"}, "種2粒": {"seeds": 2.0}, "種4粒": {"seeds": 4.0},
         "種の数がみな同じ": {"equal": True}, "親が枯れずに残る": {"stay": True}, "始めが25株": {"start": [(i, j) for i in range(-2, 3) for j in range(-2, 3)]}}


def write_csv(path, head, rows):
    """小数は6桁。名前にコンマが入れば囲む。書いたあと読み直して、列の数を確かめる"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}, path


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def ru(v, nd=1):
    """図に書く数字：四捨五入して、3けたごとにコンマ"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def dots(ax, x, y, color, size=1.0, **kw):
    ax.scatter(x, y, s=size, marker="s", lw=0, color=color, **kw); ax.set_aspect("equal")


SRC = "出典：作成者が置いた架空のデータ（記事3637）。場の乱数の種 3633"
YEARS, RUNS, LONG_SHARE, LINK = 15, 200, 0.005, 3


def mixed(p, long=20.0):
    """割合 p の種だけ、平均 long m 飛ぶ（距離の乱数のすぐ後に、もう1本引く）"""
    def dist(u, rng):
        v = rng.random(len(u)); return np.where(v < p, distance("near", u, long), distance("near", u))
    return dist


def clusters(x, y, link):
    """つながりの番号：縦・横・斜めに link マス以内の株をつなげる"""
    key = pack(x, y); lab = np.arange(len(x)); A, B = [], []
    for dx in range(0, link + 1):
        for dy in range(-link, link + 1):
            if dx == 0 and dy <= 0:
                continue
            q = pack(x + dx, y + dy); j = np.minimum(np.searchsorted(key, q), len(key) - 1); ok = np.flatnonzero(key[j] == q); A.append(ok); B.append(j[ok])
    A, B = np.concatenate(A), np.concatenate(B)
    while True:
        m = np.minimum(lab[A], lab[B]); new = lab.copy(); np.minimum.at(new, lab[A], m); np.minimum.at(new, lab[B], m)
        while True:
            z = new[new]
            if (z == new).all():
                break
            new = z
        if (new == lab).all():
            return lab
        lab = new


def main_patch(x, y, link):
    """本体＝いちばん株の多いかたまり（同じ数なら、真ん中にいちばん近い株のあるかたまり）"""
    lab = clusters(x, y, link); c = np.bincount(lab); big = np.flatnonzero(c == c.max()); d = x * x + y * y
    return lab, min(big, key=lambda b: (d[lab == b].min(), b))


def pull(share, link, begin, rng, log):
    """begin 年目から毎年、飛び地ごとに share の割合で丸ごと抜く。抜いた株の数を log に残す"""
    def f(t, x, y):
        if t < begin:
            return np.ones(len(x), bool)
        lab, best = main_patch(x, y, link); r = rng.random(len(x)); keep = (lab == best) | (r[lab] >= share); log[t] = int((~keep).sum()); return keep
    return f


def many(share=0.0, link=LINK, begin=1, seed=FIELD_SEED, count=RUNS, p=LONG_SHARE, pos=False, **kw):
    """全部の回：株の数・端［回×年］、抜いた株の数［回×年］、終わりの場所"""
    N, E, P, xy = [], [], [], []
    for i in range(count):
        log = np.zeros(YEARS + 1, np.int64); tag = [3637, i] if seed == FIELD_SEED else [3637, seed, i]
        rem = pull(share, link, begin, np.random.default_rng(tag), log) if share else None
        n, e, x, y = grow(i, seed=seed, years=YEARS, dist=mixed(p), remove=rem, **kw); N.append(n); E.append(e); P.append(log)
        if pos:
            xy.append((x, y))
    return np.array(N), np.array(E), np.array(P), xy


def pack_up(a, none):
    """1つの抜き方のまとめ"""
    n, e, p, _ = a; n0 = none[0][:len(n)]
    return {"plants": mean_band(n[:, -1]), "pct": [100 * v for v in ratio_band(n[:, -1], n0[:, -1])], "edge": edge_mean(e[:, -1]), "gone_runs": int((n[:, -1] == 0).sum()),
            "pulled_total": mean_band(p.sum(1)), "pulled_share_of_stood_pct": float(100 * p.sum() / (p.sum() + n[:, 1:].sum()))}


def main():
    out = {"field_check": check()}
    none = many(pos=True); full = many(1.0, pos=True); half = many(0.5, pos=True); bare = many(p=0.0, count=400)
    out["main"] = {"runs": RUNS, "none": {"plants": mean_band(none[0][:, -1]), "edge": edge_mean(none[1][:, -1])}, "all": pack_up(full, none), "half": pack_up(half, none),
                   "no_long_seeds_400runs": {"plants": mean_band(bare[0][:, -1]), "edge": edge_mean(bare[1][:, -1])}}
    M = out["main"]; a, h, z = (v[0][:, -1] for v in (full, half, none))
    M["half_minus_all_points"] = M["half"]["pct"][0] - M["all"]["pct"][0]
    M["runs_all_not_fewer_than_none"] = int((a >= z).sum()); M["runs_half_not_fewer_than_none"] = int((h >= z).sum()); M["runs_half_not_more_than_all"] = int((h <= a).sum())
    M["runs_half_pulled_more_than_all"] = int((half[2].sum(1) > full[2].sum(1)).sum()); M["pulled_half_over_all"] = ratio_band(half[2].sum(1), full[2].sum(1))
    M["fewer_plants"] = {"all": float((z - a).mean()), "half": float((z - h).mean())}
    print("main", flush=True)
    # 抜かない草地の15年後に見えている飛び地（はじめの100回）
    seen = []
    for link in (1, 2, 3):
        q = [main_patch(x, y, link) for x, y in none[3][:100]]
        seen.append([link, float(np.mean([len(np.unique(l)) - 1 for l, _ in q])), float(100 * np.mean([(l != b).mean() for l, b in q]))])
    out["seen_patches_100runs"] = [{"link": s[0], "patches": s[1], "plants_outside_pct": s[2]} for s in seen]
    # 抜く割合
    sh = {"0": None, "20": many(0.2), "50": half, "80": many(0.8), "100": full}
    out["by_share"] = {k: pack_up(v, none) for k, v in sh.items() if v}; print("share", flush=True)
    # 始める年
    out["by_begin"] = {f"{n}_from{b}": pack_up(v, none) for n, s, first in (("all", 1.0, full), ("half", 0.5, half)) for b, v in ((1, first), (6, many(s, begin=6)), (11, many(s, begin=11)))}
    print("begin", flush=True)
    # つなぎ方（100回。3マスは主な値のはじめの100回）
    cut = lambda v: tuple(q[:100] for q in v)
    out["by_link_100runs"] = {f"{n}_link{k}": pack_up(cut(first) if k == 3 else many(s, link=k, count=100), none) for n, s, first in (("all", 1.0, full), ("half", 0.5, half)) for k in (1, 2, 3)}
    print("link", flush=True)
    # 作り直し5通りと、決まりを1つ変えた場（どれも100回）
    out["redo_100runs"], out["kinds_100runs"] = {}, {}
    for s in REDO:
        z0 = many(seed=s, count=100); out["redo_100runs"][s] = {"none": mean_band(z0[0][:, -1]), "all": pack_up(many(1.0, seed=s, count=100), z0), "half": pack_up(many(0.5, seed=s, count=100), z0)}
    print("redo", flush=True)
    for k, kw in KINDS.items():
        if "kernel" in kw:
            continue
        z0 = many(count=100, **kw) if kw else cut(none); f = (lambda s, v: many(s, count=100, **kw) if kw else cut(v))
        out["kinds_100runs"][k] = {"none": mean_band(z0[0][:, -1]), "all": pack_up(f(1.0, full), z0), "half": pack_up(f(0.5, half), z0)}
    rng = lambda n, key: [min(v[n][key][0] for v in out["redo_100runs"].values()), max(v[n][key][0] for v in out["redo_100runs"].values())]
    out["redo_range"] = {f"{n}_{key}": rng(n, key) for n in ("all", "half") for key in ("pct", "edge", "pulled_total")}
    finish(out, "a3637_main.json")

    # ---- 書き出し ----
    JP = {"all": "全部抜く", "half": "半分抜く"}; row = lambda d: [*d["plants"], *d["pct"], d["edge"][0], d["pulled_total"][0]]
    head = ["plants", "plants_lo", "plants_hi", "pct", "pct_lo", "pct_hi", "edge_m", "pulled_total"]
    write_csv(RES / "by_share.csv", ["pull_share_pct", *head], [[k, *row(v)] for k, v in out["by_share"].items()])
    write_csv(RES / "by_begin.csv", ["how", "from_year", *head], [[JP[k.split("_from")[0]], k.split("_from")[1], *row(v)] for k, v in out["by_begin"].items()])
    write_csv(RES / "by_link.csv", ["how", "link_cells", *head], [[JP[k.split("_link")[0]], k.split("_link")[1], *row(v)] for k, v in out["by_link_100runs"].items()])
    write_csv(RES / "checks.csv", ["setting", "how", *head], [[f"作り直し{k}" if isinstance(k, int) else k, JP[n], *row(d[n])] for g in ("redo_100runs", "kinds_100runs") for k, d in out[g].items() for n in ("all", "half")])
    yr = [[t, none[0][:, t].mean(), full[0][:, t].mean(), half[0][:, t].mean(), full[2][:, t].mean(), half[2][:, t].mean(), none[1][:, t].mean(), full[1][:, t].mean(), half[1][:, t].mean()] for t in range(YEARS + 1)]
    write_csv(DATA / "by_year.csv", ["year", "plants_none", "plants_all", "plants_half", "pulled_all", "pulled_half", "edge_none", "edge_all", "edge_half"], yr)
    write_csv(DATA / "runs.csv", ["run", "plants_none", "plants_all", "plants_half", "pulled_all", "pulled_half"], [[i + 1, int(z[i]), int(a[i]), int(h[i]), int(full[2][i].sum()), int(half[2][i].sum())] for i in range(RUNS)])

    # ---- 図1：株の数と端 ----
    lab = ["抜かない", "全部抜く", "半分抜く"]; sty = [dict(color=BLUE), dict(color=ORANGE), dict(facecolor="white", edgecolor=ORANGE, hatch="///", lw=1.4)]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for q, key, unit, tt in ((ax[0], "plants", "株", "15年後の株の数"), (ax[1], "edge", "m", "15年後の端")):
        for i, k in enumerate(("none", "all", "half")):
            m, lo, hi = M[k][key]; q.bar(i, m, width=0.6, **sty[i]); q.plot([i, i], [lo, hi], color=INK, lw=1.2)
            t = f"{ru(m, 0)}株" if key == "plants" else f"{ru(m)}m"
            if key == "plants" and i:
                t += f"\n（{ru(M[k]['pct'][0])}%）"
            q.text(i, hi + (M["none"][key][0] * 0.02), t, ha="center", va="bottom", fontsize=10)
        q.set_xticks(range(3)); q.set_xticklabels(lab); q.set_ylim(0, M["none"][key][0] * 1.2); q.set_ylabel(f"{tt}（{unit}）"); q.set_title(tt)
    fig.suptitle("飛び地を抜いた草地：株の数は近いが、端は離れる（200回の平均。細い線は幅）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3637_plants_and_edge.png", SRC)

    # ---- 図2：1回目の株の場所 ----
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 4.2), sharex=True, sharey=True)
    r = max(reach(*v[3][0]) for v in (none, full, half)) + 4
    for q, v, t in zip(ax, (none, full, half), lab):
        x, y = v[3][0]; l, b = main_patch(x, y, LINK); m = l == b
        dots(q, x[m], y[m], BLUE if t == "抜かない" else ORANGE, 1.6, label="本体の株"); dots(q, x[~m], y[~m], INK, 3.5, label="飛び地の株")
        q.set_xlim(-r, r); q.set_ylim(-r, r); q.set_title(f"{t}：{len(x):,}株（飛び地 {int((~m).sum())}株）", fontsize=11); q.set_xlabel("横の位置（m）")
        q.legend(loc="lower left", fontsize=8, markerscale=3, frameon=False)
    ax[0].set_ylabel("縦の位置（m）"); fig.suptitle("15年後の株の場所（くり返しの1回目。抜いたあと）", y=0.98, fontsize=12.5); fig.tight_layout()
    save(fig, "a3637_map_run1.png", SRC, y=-0.05)

    # ---- 図3：抜いた株の合計、つなぎ方 ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3)); Y = np.array(yr)
    ax[0].plot(Y[1:, 0], Y[1:, 4], color=ORANGE, marker="o", ms=4, label=f"全部抜く（15年の合計 {ru(M['all']['pulled_total'][0], 0)}株）")
    ax[0].plot(Y[1:, 0], Y[1:, 5], color=ORANGE, ls="--", marker="o", mfc="white", ms=5, label=f"半分抜く（15年の合計 {ru(M['half']['pulled_total'][0], 0)}株）")
    ax[0].set_xlabel("年目"); ax[0].set_ylabel("その年に抜いた株（1回の平均）"); ax[0].set_ylim(0); ax[0].set_title("毎年抜いた株"); ax[0].legend(fontsize=9, frameon=False)
    for i, (n, s) in enumerate((("all", sty[1]), ("half", sty[2]))):
        for k in (1, 2, 3):
            v = out["by_link_100runs"][f"{n}_link{k}"]["pct"]; c = k - 1 + (i - 0.5) * 0.38; ax[1].bar(c, v[0], width=0.36, label=JP[n] if k == 1 else None, **s)
            ax[1].plot([c, c], v[1:], color=INK, lw=1.1); ax[1].text(c, v[2] + 1, f"{ru(v[0])}%", ha="center", fontsize=9)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["となりの\nマスだけ", "2マス以内", "3マス以内\n（主な場）"]); ax[1].set_ylim(0, 70); ax[1].set_ylabel("抜かないときに対する株の数（%）")
    ax[1].set_title("1つのかたまりと数えるつなぎ方（100回）"); ax[1].legend(fontsize=9, frameon=False, loc="upper left"); fig.tight_layout()
    save(fig, "a3637_pulled_and_link.png", SRC)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
