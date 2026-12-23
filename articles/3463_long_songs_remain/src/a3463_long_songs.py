"""3463 50・100・200・400音の曲が同じ数ずつある目録では、10音を口ずさんで残る曲のうち400音の曲が占める割合は、探す所の数の割合の55%どおりなのか、何%なのか？（旋律の探し方）

長さの違う曲を1,250曲ずつ置いた目録で、残る曲を長さごとに数え、探す所の数の割合・割合の表から出した式と比べる。
口ずさむ音の数、書き方、偏り、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_songs, moves, pack, find, chance, mean_band, boot_band, q_inv, field_check, rounded, round_half_up, save,
                    THREE, WIDTH, WEAK, MAIN, STRONG, FIELD_SEED, FIELD_EXPECTED, SONGS, ASKS, RES, DATA, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の曲の目録（記事3463。乱数の種 3463 と 3453）"
REMAKE = [345301, 345302, 345303, 345304, 345305]
LENS = np.array((50, 100, 200, 400)); EACH = SONGS // len(LENS)


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def bar(ax, p, b, width, face):
    """棒と95%の幅。値は棒の中に書く"""
    ax.bar(p, b[0], width, color=face); ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
    ax.text(p, b[1] - 1.5, show(b[0]), ha="center", va="top", fontsize=10, color="white")


def long_field(seed, bias):
    """長さの違う4つの組の曲（1,250曲ずつ）、口ずさむ曲の番号、始まりの所に使う乱数。乱数は [3463, 場の種]"""
    g = np.random.default_rng([3463, seed]); u = g.random((SONGS, 400)); q = g.random((ASKS, 2)); S = make_songs(u, bias)
    return [S[i * EACH:(i + 1) * EACH, :L].copy() for i, L in enumerate(LENS)], (q[:, 0] * SONGS).astype(int), q[:, 1]


def ask(field, n):
    """口ずさんだ n 音と、その曲の長さの組"""
    G, who, v = field; k = who // EACH; at = (v * (LENS[k] - n + 1)).astype(int)
    return np.array([G[k[i]][who[i] % EACH, at[i]:at[i] + n] for i in range(len(who))], np.int64), k


def places(songs, x, way):
    """同じ動きの続きが出る所の数［回］（1曲に2か所あれば2と数える）"""
    k = x.shape[1] - 1; m = moves(songs, way); c = np.sort(pack(np.lib.stride_tricks.sliding_window_view(m, k, 1), way[1]).ravel())
    q = pack(moves(x, way), way[1]); return np.searchsorted(c, q, "right") - np.searchsorted(c, q, "left")


def share(a, t):
    return [100 * z for z in boot_band(lambda p, q: p / q, a, t)]


def count(field, way, n, bias):
    x, k = ask(field, n); c = np.stack([find(g, x, way)[0] for g in field[0]], 1); t = c.sum(1); v = LENS - n + 1; own = np.bincount(k, minlength=4)
    p = np.stack([EACH * (1 - (1 - chance(x, way, bias, L)) ** (L - n + 1)) for L in LENS], 1).sum(0)
    s400 = places(field[0][3], x, way)
    return c, t, k, x, {"notes": n, "share400_pct": share(c[:, 3], t), "left": list(mean_band(t)), "left_median": q_inv(t, .5), "share_by_length_pct": 100 * c.sum(0) / t.sum(),
                        "places_share_pct": 100 * v / v.sum(), "formula_share_pct": 100 * (p + own) / (p.sum() + ASKS),
                        "share400_without_true_song_pct": 100 * (c[:, 3] - (k == 3)).sum() / (t - 1).sum(),
                        "places_per_left_song400": s400.sum() / c[:, 3].sum()}


def plain_check(field, x, c, way, times=60):
    """別の作り：曲の続きを1つずつ照らして、残る曲の数の食い違いを数える"""
    bad = 0; w = [np.lib.stride_tricks.sliding_window_view(np.diff(g.astype(int), axis=1), x.shape[1] - 1, 1) for g in field[0]]
    for i in range(times):
        m = np.diff(x[i])
        for j in range(4):
            same = (np.sign(w[j]) == np.sign(m)) if way is THREE else (w[j] == m)
            bad += int(same.all(2).any(1).sum()) != int(c[i, j])
    return {"values": times * 4, "mismatch": bad}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; F = long_field(FIELD_SEED, MAIN); rows = []
    for nm, way, ns in (("three", THREE, (6, 8, 9, 10, 11, 12, 13, 14, 16)), ("width", WIDTH, (6, 7, 8, 9, 10))):
        for n in ns:
            c, t, k, x, r = count(F, way, n, MAIN); rows.append({"way": nm, **r})
            if way is THREE and n == 10:
                s = np.stack([places(g, x, way) for g in F[0]], 1)
                out["main"] = {**r, "share_of_places_found_pct": 100 * s.sum(0) / s.sum(), "places_per_left_song": s.sum(0) / c.sum(0), "times400_of_50": list(boot_band(lambda a, b: a / b, c[:, 3], c[:, 0])),
                               "places400_of_50": (400 - 9) / (50 - 9), "short_of_places_pt": r["places_share_pct"][3] - r["share400_pct"][0], "mean_of_each_ask_pct": [100 * a for a in mean_band(c[:, 3] / t)]}
                out["plain_check"] = plain_check(F, x, c, way)
                write_csv(DATA / "per_ask.csv", [{"ask": i + 1, "song_length": LENS[k[i]], **{f"left{L}": c[i, j] for j, L in enumerate(LENS)}} for i in range(ASKS)])
    out["by_notes"] = rows
    out["by_bias"] = [{"bias": nm, "way": w, **count(long_field(FIELD_SEED, b), way, 10, b)[4]} for nm, b in (("weak", WEAK), ("main", MAIN), ("strong", STRONG)) for w, way in (("three", THREE), ("width", WIDTH))]
    again = []
    for seed in REMAKE:
        x, _ = ask(f := long_field(seed, MAIN), 10); c = np.stack([find(g, x, THREE)[0] for g in f[0]], 1); again.append({"seed": seed, "share400_pct": 100 * c[:, 3].sum() / c.sum(), "left": c.sum(1).mean()})
    out["remake"] = {k: [min(a[k] for a in again), max(a[k] for a in again)] for k in ("share400_pct", "left")}
    with open(RES / "a3463_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_notes.csv", [{"way": r["way"], "notes": r["notes"], "share400_pct": r["share400_pct"][0], "low": r["share400_pct"][1], "high": r["share400_pct"][2], "places_share400_pct": r["places_share_pct"][3],
                                      "formula_share400_pct": r["formula_share_pct"][3], "share400_without_true_song_pct": r["share400_without_true_song_pct"], "places_per_left_song400": r["places_per_left_song400"], "left": r["left"][0]} for r in rows])
    write_csv(RES / "by_length.csv", [{"song_length": L, "places_share_pct": out["main"]["places_share_pct"][j], "left_share_pct": out["main"]["share_by_length_pct"][j], "formula_share_pct": out["main"]["formula_share_pct"][j],
                                       "places_per_left_song": out["main"]["places_per_left_song"][j]} for j, L in enumerate(LENS)])
    write_csv(RES / "remake.csv", again)

    # 図1：長さごとの割合
    M = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 4.6)); ax.set_ylim(0, 66)
    for j in range(4):
        v = M["share_by_length_pct"][j]; ax.bar(j, v, .6, facecolor=BLUE if j == 3 else "white", edgecolor=BLUE if j == 3 else GRAY, hatch=("..", "//", "xx", None)[j], linewidth=1.2)
        p = M["places_share_pct"][j]; ax.plot([j - .36, j + .36], [p, p], ls=":", color=INK, lw=1.8); ax.text(j, max(v, p) + 1.2, f"数えた値 {show(v)}%\n所の数 {show(p)}%", ha="center", fontsize=9)
    ax.set_xticks(range(4), [f"{L}音の曲" for L in LENS]); ax.set_ylabel("占める割合（%）"); ax.set_xlabel("曲の長さ（どれも1,250曲）")
    ax.legend(handles=[Patch(color=BLUE, label="残る曲に占める割合（400音の曲）"), Patch(facecolor="white", edgecolor=GRAY, hatch="//", label="残る曲に占める割合（ほかの長さの曲）"),
                       Line2D([], [], color=INK, ls=":", lw=1.8, label="探す所の数の割合（素朴な見込み）")], frameon=False, fontsize=9, loc="upper left")
    ax.set_title("400音の曲の割合は、探す所の数の割合より少し小さい（3通りの書き方・10音）", fontsize=12); save(fig, "a3463_by_length.png", SRC)

    # 図2：音の数ごと
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), sharey=True)
    for ax, nm, col, t in ((axes[0], "three", BLUE, "3通りの書き方"), (axes[1], "width", ORANGE, "音の幅の書き方")):
        a = [r for r in rows if r["way"] == nm]; n = [r["notes"] for r in a]
        ax.plot(n, [r["places_share_pct"][3] for r in a], ":", color=INK, lw=1.6, label="探す所の数の割合"); ax.axhline(25, color=INK, lw=.9, ls="--", label="曲の数の割合（25%）")
        ax.plot(n, [r["share400_without_true_song_pct"] for r in a], "o", mfc="white", mec=col, ms=6, label="口ずさんだ本当の曲を除いた割合")
        ax.plot(n, [r["share400_pct"][0] for r in a], "-s", color=col, ms=5.5, label="残る曲に占める400音の曲の割合"); ax.plot(n, [r["formula_share_pct"][3] for r in a], "_", color=INK, ms=14, mew=1.4, label="割合の表から出した式")
        for r in a:
            if r["notes"] in (6, 8, 10, 13, 16):
                ax.annotate(show(r["share400_pct"][0]), (r["notes"], r["share400_pct"][0]), (0, -17), textcoords="offset points", ha="center", fontsize=9)
        ax.set_ylim(0, 74); ax.set_xticks(n); ax.set_xlabel("口ずさんだ音の数"); ax.set_title(t, fontsize=11.5); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    axes[0].set_ylabel("400音の曲の割合（%）"); fig.suptitle("残る曲に占める400音の曲の割合は、口ずさむ音が少なくても多くても小さくなる", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3463_by_notes.png", SRC)

    # 図3：偏り
    fig, ax = plt.subplots(figsize=(8, 4.4)); ax.set_ylim(0, 72)
    for r in out["by_bias"]:
        i = ("weak", "main", "strong").index(r["bias"]) + (-.2 if r["way"] == "three" else .2); bar(ax, i, r["share400_pct"], .36, BLUE if r["way"] == "three" else ORANGE)
    p = out["main"]["places_share_pct"][3]; ax.axhline(p, color=INK, ls=":", lw=1.5); ax.set_xticks(range(3), ("弱い偏り", "主の偏り", "強い偏り")); ax.set_ylabel("残る曲に占める400音の曲の割合（%）")
    ax.legend(handles=[Patch(color=BLUE, label="3通りの書き方"), Patch(color=ORANGE, label="音の幅の書き方"), Line2D([], [], color=INK, lw=1, label="95%の幅"), Line2D([], [], color=INK, ls=":", lw=1.5, label=f"探す所の数の割合（{show(p)}%）")], frameon=False, fontsize=9, ncol=2, loc="upper left")
    ax.set_title("3通りの書き方では偏りでほとんど動かず、音の幅では動く（どれも10音）", fontsize=12); save(fig, "a3463_by_bias.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
