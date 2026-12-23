"""3461 口ずさんだ9音で1音を抜かすと、音の幅の書き方で違いを許さなければ何%の曲しか見つからず、1か所の違いを許すと何%まで戻るのか？（旋律の探し方）

続く9音のうち2〜8番目の1音をでたらめに抜き、8音（動き7つ）で5,000曲の目録を引く。
違いを許さない・1か所の違いまで許す・1音の抜けを許す、の3つの決まりを比べる。偏り、音の数、書き方、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, sing, moves, pack, find, find_near, one, mean_band, q_inv, field_check, rounded, round_half_up, save,
                    THREE, FIVE, WIDTH, WEAK, MAIN, STRONG, FIELD_SEED, FIELD_EXPECTED, SONGS, ASKS, RES, DATA, ORANGE, PURPLE, INK)

SRC = "出典：作成者が置いた架空の曲の目録（記事3461。乱数の種 3453、抜かす所は 3461）"
REMAKE = [345301, 345302, 345303, 345304, 345305]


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


def pct(v):
    """割合（%）と95%の幅。0と100で止める"""
    return [min(max(100 * a, 0.0), 100.0) for a in mean_band(v)]


def gap(a, b):
    """同じ回どうしの差（ポイント）と95%の幅"""
    return [100 * v for v in mean_band(np.asarray(a, float) - np.asarray(b, float))]


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def bar(ax, p, b, width, face, nd=1, unit="", **kw):
    """棒と95%の幅と値"""
    ax.bar(p, b[0], width, **{"color": face, "edgecolor": face, "linewidth": 1.2, **kw})
    ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
    ax.text(p, b[2] + ax.get_ylim()[1] * .015, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def drop(x, j):
    """x［回×n］から、回ごとに j 番目（0から）の音を抜く"""
    n = x.shape[1]; i = np.arange(n - 1)[None] + (np.arange(n - 1)[None] >= j[:, None])
    return np.take_along_axis(x, i, 1)


def find_skipped(C, y, way, who):
    """目録の側の続く音から途中の1音を抜いた形のどれかと、y の動きが全部同じ曲の数と、本当の曲があるか"""
    n = y.shape[1] + 1; hit = np.zeros((len(y), len(C)), bool); q = pack(moves(y, way), way[1])
    for k in range(1, n - 1):
        w = np.delete(np.lib.stride_tricks.sliding_window_view(C, n, 1), k, 2); c = pack(moves(w, way), way[1])
        s = np.repeat(np.arange(len(C)), c.shape[1]); c = c.ravel(); o = np.argsort(c, kind="stable"); c, s = c[o], s[o]
        for i, (a, b) in enumerate(zip(np.searchsorted(c, q, "left"), np.searchsorted(c, q, "right"))):
            hit[i, s[a:b]] = True
    return hit.sum(1), hit[np.arange(len(y)), who]


def ask(seed, bias, n):
    """口ずさんだ n 音 x、抜かした所 j（0から）、抜かしたあとの n−1 音 y"""
    S, who, at, _ = make_field(seed, bias); x = sing(S, who, at, n)
    j = 1 + (np.random.default_rng([3461, seed]).random(ASKS) * (n - 2)).astype(int)
    return S[:SONGS].copy(), who, x, j, drop(x, j)


def plain_check(C, who, y, got, times=40):
    """別の作り：目録の続きを1つずつ照らして、違う所の数と1音の抜けを数え、食い違いの数を返す"""
    k = y.shape[1] - 1; w = np.lib.stride_tricks.sliding_window_view(np.diff(C.astype(int), axis=1), k, 1); bad = 0
    full = np.lib.stride_tricks.sliding_window_view(C.astype(int), k + 2, 1)
    for i in range(times):
        m = np.diff(y[i]); miss = (w != m).sum(2).min(1); same = np.zeros(len(C), bool)
        for a in range(1, k + 1):
            keep = [b for b in range(k + 2) if b != a]; g = full[:, :, keep]
            same |= ((g - g[:, :, :1]) == (y[i] - y[i, 0])).all(2).any(1)
        ans = [(miss == 0).sum(), miss[who[i]] == 0, (miss < 2).sum(), miss[who[i]] < 2, same.sum(), same[who[i]]]
        bad += sum(int(u) != int(v[i]) for u, v in zip(ans, got))
    return {"times": times, "values": times * 6, "mismatch": bad}


def rule_row(name, r):
    return {"rule": name, "found_pct": pct(r[1]), "left": list(mean_band(r[0])), "left_median": q_inv(r[0], .5), "one_pct": pct(one(*r))}


def main():
    t0 = time.time(); out = {"field_check": check_field()}; rows = []
    for name, bias, n in (("main", MAIN, 9), ("weak", WEAK, 9), ("strong", STRONG, 9), ("notes7", MAIN, 7), ("notes11", MAIN, 11), ("notes13", MAIN, 13)):
        C, who, x, j, y = ask(FIELD_SEED, bias, n); a, b = find(C, y, WIDTH, who), find_near(C, y, WIDTH, who)
        rows.append({"name": name, "notes": n, "exact": rule_row("exact", a), "near": rule_row("near", b), "gain_pt": gap(b[1], a[1]),
                     "next_to_end_pct": 100 * 2 / (n - 2)})
        if name != "main":
            continue
        s = find_skipped(C, y, WIDTH, who); out["plain_check"] = plain_check(C, who, y, (*a, *b, *s))
        i = np.arange(ASKS); same = (x[i, j] == x[i, j - 1]) | (x[i, j] == x[i, j + 1]); inner = (j > 1) & (j < n - 2)
        out["rules"] = [rule_row("exact", a), rule_row("near", b), rule_row("one_skip", s)]
        out["near_other_only_pct"] = pct((b[0] > 0) & ~b[1])
        out["same_height"] = {"share_pct": pct(same), "exact_found_pct": pct(a[1][same]), "near_found_pct": pct(b[1][same]),
                              "exact_found_other_pct": pct(a[1][~same]), "near_found_other_pct": pct(b[1][~same])}
        out["inner5"] = {"times": inner.sum(), "near_found_pct": pct(b[1][inner]), "add_to_all_pt": 100 * (b[1] & inner).mean(),
                         "ends_share_pct": 100 * (~inner).mean()}
        place = [{"skipped": k + 1, "times": (j == k).sum(), "exact": pct(a[1][j == k]), "near": pct(b[1][j == k])} for k in range(1, n - 1)]
        out["by_place"] = place
        ways = []
        for nm, way in (("three", THREE), ("five", FIVE)):
            p, q = find(C, y, way, who), find_near(C, y, way, who); ways.append({"way": nm, "exact": rule_row("exact", p), "near": rule_row("near", q)})
        out["other_ways"] = ways
        write_csv(DATA / "per_ask.csv", [{"ask": k + 1, "song": who[k] + 1, "skipped": j[k] + 1, "exact_left": a[0][k], "exact_found": int(a[1][k]),
                                          "near_left": b[0][k], "near_found": int(b[1][k]), "one_skip_left": s[0][k]} for k in range(ASKS)])
    out["settings"] = rows
    again = []
    for seed in REMAKE:
        C, who, x, j, y = ask(seed, MAIN, 9); a, b = find(C, y, WIDTH, who), find_near(C, y, WIDTH, who)
        again.append({"seed": seed, "exact_found_pct": 100 * a[1].mean(), "near_found_pct": 100 * b[1].mean(), "gain_pt": 100 * (b[1].mean() - a[1].mean()), "near_one_pct": 100 * one(*b).mean()})
    out["remake"] = {k: [min(r[k] for r in again), max(r[k] for r in again)] for k in again[0] if k != "seed"}
    with open(RES / "a3461_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "remake.csv", again)
    write_csv(RES / "by_place.csv", [{"skipped": p["skipped"], "times": p["times"], "exact_found_pct": p["exact"][0], "exact_low": p["exact"][1], "exact_high": p["exact"][2],
                                      "near_found_pct": p["near"][0], "near_low": p["near"][1], "near_high": p["near"][2]} for p in place])
    write_csv(RES / "settings.csv", [{"name": r["name"], "notes": r["notes"], **{f"{a}_{b}": r[a][b][0] for a in ("exact", "near") for b in ("found_pct", "left", "one_pct")}, "gain_pt": r["gain_pt"][0]} for r in rows])

    R = {r["name"]: r for r in rows}; key = [Patch(color=ORANGE, label="違いを許さない"), Patch(color=PURPLE, label="1か所の違いまで許す"), Line2D([], [], color=INK, lw=1, label="95%の幅")]
    # 図1：偏りと音の数
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, gridspec_kw={"width_ratios": [3, 4]})
    for ax, names, ticks, lab in ((axes[0], ("weak", "main", "strong"), ("弱い", "主", "強い"), "曲の偏りの強さ（9音から1音を抜く）"),
                                  (axes[1], ("notes7", "main", "notes11", "notes13"), ("7音", "9音", "11音", "13音"), "抜く前の音の数（主の偏り）")):
        ax.set_ylim(0, 78)
        for i, nm in enumerate(names):
            bar(ax, i - .2, R[nm]["exact"]["found_pct"], .36, ORANGE); bar(ax, i + .2, R[nm]["near"]["found_pct"], .36, PURPLE)
        ax.set_xticks(range(len(names)), ticks); ax.set_xlabel(lab)
    axes[0].set_ylabel("本当の曲が見つかる割合（%、4,000回）")
    fig.legend(handles=key, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, .945))
    fig.suptitle("1か所の違いを許したときに見つかる割合は、偏りより音の数で大きく動く（音の幅の書き方）", y=1.0, fontsize=12.5); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "a3461_found.png", SRC)

    # 図2：抜けた所ごと
    fig, ax = plt.subplots(figsize=(9, 4.4)); ax.set_ylim(0, 112)
    for i, p in enumerate(place):
        bar(ax, i - .2, p["exact"], .36, ORANGE); bar(ax, i + .2, p["near"], .36, PURPLE)
    ax.set_xticks(range(7), [f"{p['skipped']}番目" for p in place]); ax.set_xlabel("9音のうち抜かした所"); ax.set_ylabel("本当の曲が見つかる割合（%）")
    ax.set_title("端のとなりの抜けは必ず見つかる（作りどおり）。ほかの5か所では4分の1に届かない", fontsize=12, pad=30)
    ax.legend(handles=key, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, 1.0))
    save(fig, "a3461_by_place.png", SRC)

    # 図3：見つかる割合と、1曲に決まる割合
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3)); names = ("違いを\n許さない", "1か所の\n違いまで", "1音の\n抜けまで")
    face = ({"face": ORANGE}, {"face": PURPLE}, {"face": "white", "edgecolor": PURPLE, "linewidth": 2})
    for ax, k, top, lab in ((axes[0], "found_pct", 115, "本当の曲が見つかる割合（%）"), (axes[1], "one_pct", 115, "1曲に決まる割合（%）")):
        ax.set_ylim(0, top); ax.set_title(lab, fontsize=11.5)
        for i, (r, f) in enumerate(zip(out["rules"], face)):
            bar(ax, i, r[k], .6, **f)
        ax.set_xticks(range(3), names)
    ax = axes[2]; ax.set_yscale("log"); ax.set_ylim(1, 1000); ax.set_title("残る曲の数の平均（目盛りは10倍ずつ）", fontsize=11.5); ax.set_xlim(-.5, 2.5)
    for i, r in enumerate(out["rules"]):
        b = r["left"]; ax.errorbar(i, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
        ax.plot(i, b[0], "o", ms=9, mfc=(ORANGE, PURPLE, "white")[i], mec=(ORANGE, PURPLE, PURPLE)[i], mew=2); ax.text(i, b[2] * 1.18, show(b[0]) + "曲", ha="center", fontsize=9)
    ax.set_xticks(range(3), names)
    fig.suptitle("見つかることと、1曲に決まることは別（9音から1音を抜く、主の偏り）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3461_rules.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
