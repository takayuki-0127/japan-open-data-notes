"""3026 同じ時期の木3本を平均してから照らすと、1本だけなら何年分を照らしたときと同じか（年輪の照合）

共通の場（場の種3021）の木1〜木3を同じ50年に置き、平均してから400年の基準と照らす。
1本だけの曲線（30〜160年分）の上で、同じ当たる割合になる年数を読む。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

ART = 3026
SRC = "出典：作成者が置いた架空のデータ（記事3026）。"
REMAKE = [302101, 302102, 302103]        # 場を作り直す確かめの種


def pct(x):
    """割合（%）の平均・幅の下・幅の上"""
    return list(mean_band(np.asarray(x, dtype=float) * 100))


def dif(x, y):
    """同じ回の中で引いた差（ポイント）の平均・幅の下・幅の上"""
    return pct(np.asarray(x, float) - np.asarray(y, float))


def avg(x):
    return list(mean_band(x))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def whisker(ax, x, m):
    """幅［　］を細い線で描く"""
    ax.plot([x, x], [m[1], m[2]], color=INK, lw=1, zorder=5)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def hits(x, s, ref):
    """いちばん高い位置が本当の位置とちょうど同じか"""
    return corr_all(x, ref).argmax(1) == s


def dump(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


CURVE_N = tuple(range(30, 161, 10))


def years_for(cv, h):
    """1本の木の曲線（10年おきの点をまっすぐ結ぶ）で、割合 h と同じになる年数。幅は両方の割合の幅を傾きで年に直す"""
    ns = sorted(cv); v = [cv[n].mean() * 100 for n in ns]; t = np.mean(h) * 100
    for a, b, p, q in zip(ns, ns[1:], v, v[1:]):
        if p <= t < q:
            w = (t - p) / (q - p); y = a + (b - a) * w
            var = np.var(h * 100.) + (1 - w) ** 2 * np.var(cv[a] * 100.) + w ** 2 * np.var(cv[b] * 100.)
            e = 1.96 * np.sqrt(var / len(h)) / ((q - p) / (b - a))
            return [float(y), float(y - e), float(y + e)]
    return None


def share_of_mean(k):
    """k 本の平均と、共通の増え減りの相関（式）"""
    return float(SHARE * np.sqrt(k) / np.sqrt(1 + (k - 1) * SHARE ** 2))


def trees_of(f, own, s):
    return [SHARE * cut_out(f["g"], s, 50) + np.sqrt(1 - SHARE ** 2) * e[:, :50] for e in own]


def main():
    t0 = time.time(); f = make_field(); out = {"field_check": check_field(f)}
    ref = f["g"][:, :BASE]; s = start_of(f, 50); r = np.arange(RUNS)
    cv = {n: hit_rate(f, n) for n in CURVE_N}
    out["curve"] = [{"years": n, "hit": pct(cv[n])} for n in CURVE_N]; print("曲線", round(time.time() - t0, 1), flush=True)
    own = f["own"] + [np.random.default_rng([ART, k]).standard_normal((RUNS, 50), dtype=np.float32) for k in range(2)]
    t = trees_of(f, own, s); out["trees"] = []; pos = {}
    for k in (1, 2, 3, 5):
        c = corr_all(sum(t[:k]) / k, ref); p = c.argmax(1); pos[k] = p; m = p != s; o = c.copy(); o[r, s] = -9
        out["trees"].append({"trees": k, "hit": pct(~m), "same_as_years": years_for(cv, ~m), "share_formula": share_of_mean(k),
                             "corr_true": avg(c[r, s]), "corr_best_other": avg(o.max(1)), "missed": int(m.sum()),
                             "missed_distance_median": int(q_inv(np.abs(p - s)[m], .5))})
    out["gain_3_minus_1"] = dif(pos[3] == s, pos[1] == s)
    a, b = pos[1] == s, pos[3] == s
    out["turn"] = {"1本で外れ3本の平均で当たり": pct(~a & b), "1本で当たり3本の平均で外れ": pct(a & ~b), "どちらも外れ": pct(~a & ~b)}

    # 3本を別々に照らし、2本以上が同じ位置なら決める
    ps = [corr_all(z, ref).argmax(1) for z in t[:3]]
    two = (ps[0] == ps[1]) | (ps[0] == ps[2]); v = np.where(two, ps[0], np.where(ps[1] == ps[2], ps[1], -1))
    out["separate"] = {"hit": pct(v == s), "undecided": pct(v == -1), "agree_but_wrong": pct((v != -1) & (v != s))}

    # 3本だけに共通のくせ（木だけのばらつきの分散のうち q を、3本で同じ値にする）
    loc = np.random.default_rng([ART, 9]).standard_normal((RUNS, 50)); out["common_habit"] = []
    for q in (.3, .6):
        z = [SHARE * cut_out(f["g"], s, 50) + np.sqrt(1 - SHARE ** 2) * (np.sqrt(q) * loc + np.sqrt(1 - q) * e[:, :50]) for e in own[:3]]
        h = hits(sum(z) / 3, s, ref); out["common_habit"].append({"part": q, "hit": pct(h), "same_as_years": years_for(cv, h)})
    # 1本だけ26番目の輪が抜けたまま平均する（空いた最後の1年は別に引いた値で埋める）
    z = np.concatenate([t[2][:, :25], t[2][:, 26:], own[4][:, 49:50]], 1); h = hits((t[0] + t[1] + z) / 3, s, ref)
    out["one_ring_missing"] = {"hit": pct(h), "same_as_years": years_for(cv, h)}
    print("確かめ", round(time.time() - t0, 1), flush=True)

    out["remake"] = []
    for sd in REMAKE:
        g = make_field(sd); c2 = {n: hit_rate(g, n) for n in (90, 100, 110, 120, 130, 140)}; s2 = start_of(g, 50)
        x = trees_of(g, g["own"], s2); h1 = hits(x[0], s2, g["g"][:, :BASE]); h = hits(sum(x) / 3, s2, g["g"][:, :BASE])
        out["remake"].append({"seed": sd, "one": pct(h1)[0], "three": pct(h)[0], "years": years_for(c2, h)})
        print(out["remake"][-1], round(time.time() - t0, 1), flush=True)
    dump(out)
    rows = []
    for q in out["trees"]:
        rows.append((f"{q['trees']}本の平均", q["hit"], q["same_as_years"]))
    rows += [(f"3本の平均・3本だけに共通の分が残りの{int(q['part'] * 10)}割", q["hit"], q["same_as_years"]) for q in out["common_habit"]]
    rows += [("3本の平均・1本の26番目が抜けたまま", out["one_ring_missing"]["hit"], out["one_ring_missing"]["same_as_years"]),
             ("3本を別々に照らし2本以上がそろったら決める", out["separate"]["hit"], None)]
    write_csv(RES / "ways.csv", [{"way": n, "hit": h[0], "hit_lo": h[1], "hit_hi": h[2], "years": y[0] if y else "", "years_lo": y[1] if y else "", "years_hi": y[2] if y else ""} for n, h, y in rows])
    write_csv(DATA / "curve_one_tree.csv", [{"years": q["years"], "hit": q["hit"][0], "hit_lo": q["hit"][1], "hit_hi": q["hit"][2]} for q in out["curve"]])
    draw(out)
    print("秒", round(time.time() - t0, 1))


def draw(out):
    tr = {q["trees"]: q for q in out["trees"]}
    # 図1：1本の曲線の上で読む
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot([q["years"] for q in out["curve"]], [q["hit"][0] for q in out["curve"]], color=BLUE, marker="o", ms=4, label="1本だけで照らす")
    for k, mk in ((2, "s"), (3, "D")):
        y, h = tr[k]["same_as_years"], tr[k]["hit"][0]
        ax.plot([50, y[0]], [h, h], color=INK, ls=":", lw=1); ax.plot([y[0], y[0]], [0, h], color=INK, ls=":", lw=1)
        ax.plot(50, h, mk, color=BLUE, mfc="white", ms=8, label=f"{k}本の平均（50年分）")
        ax.text(47.3, h, num(h) + "%", ha="right", va="center", fontsize=9)
    ax.plot([tr[3]["same_as_years"][1], tr[3]["same_as_years"][2]], [3, 3], color=INK, lw=1.2)
    ax.text(tr[2]["same_as_years"][0] + 1, 7, "約93年分", fontsize=9, ha="left"); ax.text(134, 7, "約125〜130年分", fontsize=9, ha="left")
    ax.text(52, tr[1]["hit"][0] - 1, num(tr[1]["hit"][0]) + "%", fontsize=9, va="top")
    ax.set_xlim(25, 165); ax.set_ylim(0, 104); ax.set_xlabel("1本の木の並びの長さ（年分）"); ax.set_ylabel("正しい位置を選べた割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.14)); ax.set_title("3本を平均した50年分は、1本なら何年分に当たるか")
    save(fig, f"a{ART}_same_as_years.png", SRC + "共有の強さ0.4、基準400年、10,000回。下の細い線は3本の読みの幅", y=-.09)
    # 図2：決め方ごとの内わけ
    sp = out["separate"]; fig, ax = plt.subplots(figsize=(8.4, 4.2))
    items = [("1本だけで照らす", tr[1]["hit"][0], 0), ("3本を平均してから照らす", tr[3]["hit"][0], 0), ("3本を別々に照らし\n2本以上がそろえば決める", sp["hit"][0], sp["undecided"][0])]
    for i, (nm, h, u) in enumerate(items):
        y = 2 - i; w = 100 - h - u
        ax.barh(y, h, .55, color=BLUE, label="当たり" if i == 0 else None); ax.text(h / 2, y, num(h) + "%", ha="center", va="center", color="white")
        if u:
            ax.barh(y, u, .55, left=h, color="white", edgecolor=INK, hatch="..", lw=.6, label="決まらない")
            ax.text(h + u / 2, y, num(u) + "%", ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.5))
        ax.barh(y, w, .55, left=h + u, color=ORANGE, label="外れ" if i == 0 else None)
        ax.text(100.8, y, "外れ " + num(w) + "%", va="center", fontsize=9)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([i[0] for i in items]); ax.set_xlim(0, 116); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("回の割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(.45, -.16)); ax.set_title("同じ3本でも、平均してから照らすほうが当たりが多い")
    save(fig, f"a{ART}_ways.png", SRC + "50年分、共有の強さ0.4、10,000回", y=-.1)
    # 図3：平均の効き目が縮む置き方
    fig, ax = plt.subplots(figsize=(8, 4.4)); ch = out["common_habit"]
    it = [("くせなし\n（主な場）", tr[3]["hit"]), ("3本に共通の分が\n残りの3割", ch[0]["hit"]), ("3本に共通の分が\n残りの6割", ch[1]["hit"]), ("1本の26番目の輪が\n抜けたまま", out["one_ring_missing"]["hit"])]
    for i, (nm, h) in enumerate(it):
        ax.bar(i, h[0], .55, color=BLUE, label="3本の平均" if i == 0 else None); whisker(ax, i, h); ax.text(i, h[2] + 1, num(h[0]) + "%", ha="center", fontsize=10)
    ax.axhline(tr[1]["hit"][0], color=INK, ls=":", lw=1, label=f"1本だけ（{num(tr[1]['hit'][0])}%）")
    ax.set_xticks(range(4)); ax.set_xticklabels([i[0] for i in it], fontsize=9.5); ax.set_ylabel("正しい位置を選べた割合（%）"); ax.set_ylim(0, 118)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right"); ax.set_title("3本に共通のくせや、1本の輪の抜けがあると、平均の効き目は縮む")
    save(fig, f"a{ART}_when_less.png", SRC + "50年分、共有の強さ0.4、10,000回。縦の細い線は平均の幅", y=-.04)


if __name__ == "__main__":
    main()
