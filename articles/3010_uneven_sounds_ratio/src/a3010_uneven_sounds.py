"""3010 子音12種の出る割合に偏りがあると、どれも同じ割合と見た見込みに比べて、偶然にそろう組は何倍になるか（似た語の偶然）

共通の場（場の種3009）のつながりのない2つの言葉、20,000組・100語。同じ割合と見た見込みは100÷144組。
偏りの強さを変えるときは、場と同じ乱数に別の割合を当てる。この場面で足す乱数は、音の多さの順を入れかえるときだけに使う。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, same, chance_one, draw_sounds, mean_band, q_inv, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, SHARE, PAIRS, DATA, RES, ORANGE, GRAY, INK)

ART = 3010
SRC = "出典：作成者が置いた架空のデータ（記事3010）。"
REMAKE = [300901, 300902, 300903]
FLAT_PAIRS = 100 / 144          # どの子音も同じ割合と見た見込み（100語・子音2つ）


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f)
    got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def avg(x):
    """平均・幅の下・幅の上"""
    return list(mean_band(x))


def pct(x):
    return avg(np.asarray(x) * 100.0)


def swing(x):
    """1つの組での振れ（5%点・95%点）"""
    return [float(q_inv(x, .05)), float(q_inv(x, .95))]


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def whisker(ax, x, m, scale=1.0):
    """幅［　］を細い線で描く"""
    ax.plot([x, x], [m[1] * scale, m[2] * scale], color=INK, lw=1)


def times(hit, base):
    """見込み base に対する倍率・幅の下・幅の上"""
    return [v / base for v in mean_band(hit)]


def reverse_same(a, b):
    """言葉Bの音の多さの順を真逆にしたとき（音1と音12、音2と音11…を入れかえる）"""
    return (a[..., :2] == 11 - b[..., :2]).all(-1)


def main():
    f = make_field()
    out = {"field_check": check_field(f)}
    q = chance_one()
    m = same(f["a"], f["b"])
    n1 = m[:, :100].sum(1)
    n3 = same(f["a"], f["b"], 3).sum(1)
    out["main"] = {
        "flat_pairs": FLAT_PAIRS, "mean": avg(n1), "times": times(n1, FLAT_PAIRS), "formula_times": q * 144,
        "one_sound_formula_times": float((SHARE ** 2).sum() * 12), "swing_times": [v / FLAT_PAIRS for v in swing(n1)],
        "three_flat_pairs_200": 200 / 1728, "three_mean_200": avg(n3), "three_times": times(n3, 200 / 1728), "three_formula_times": chance_one(cons=3) * 1728}

    # ---- どの子音がそろった分か（1つの子音がそろう割合の内わけ） ----
    part = []
    hit1 = f["a"][:, :100, 0] == f["b"][:, :100, 0]
    c = np.bincount(f["a"][:, :100, 0][hit1], minlength=12)
    for s in range(12):
        part.append({"sound": s + 1, "share_pct": float(SHARE[s] * 100), "counted_part_pct": float(c[s] / c.sum() * 100),
                     "formula_part_pct": float(SHARE[s] ** 2 / (SHARE ** 2).sum() * 100)})
    out["by_sound"] = part
    write_csv(DATA / "by_sound.csv", part)

    # ---- 偏りの強さ：割合を 0・0.5・1・1.5 乗してから合計1に直す。乱数は場と同じ ----
    st = []
    for k in (0.0, 0.5, 1.0, 1.5):
        s = SHARE ** k
        s = s / s.sum()
        a, b = (draw_sounds(np.random.default_rng([3009, j]), (PAIRS, 200, 3), s)[:, :100, :2] for j in (0, 1))
        r = times(same(a, b).sum(1), FLAT_PAIRS)
        st.append({"power": k, "most_over_least": float(s[0] / s[-1]), "times": r[0], "times_lo": r[1], "times_hi": r[2],
                   "formula_times": chance_one(s) * 144})
        del a, b
    out["by_strength"] = st
    write_csv(RES / "by_strength.csv", st)

    # ---- 音の多さの順が2つの言葉で違うとき ----
    rng = np.random.default_rng([ART, 4])
    r = np.array([chance_one(SHARE, rng.permutation(SHARE)) * 144 for _ in range(PAIRS)])
    near = SHARE[np.arange(12) ^ 1]
    rev = reverse_same(f["a"], f["b"])
    out["order"] = {
        "shuffled_mean": avg(r), "shuffled_swing": swing(r), "shuffled_below_one_pct": pct(r < 1), "shuffled_max": float(r.max()), "shuffled_min": float(r.min()),
        "shuffled_reach_same_order_pct": pct(r >= q * 144 - 1e-9),
        "reverse_times": times(rev[:, :100].sum(1), FLAT_PAIRS), "reverse_times_back100": times(rev[:, 100:].sum(1), FLAT_PAIRS),
        "reverse_formula_times": chance_one(SHARE, SHARE[::-1]) * 144,
        "neighbor_swap_formula_times": chance_one(SHARE, near) * 144}
    edges = np.arange(0.2, 2.3, 0.1)
    h, _ = np.histogram(r, bins=edges)
    write_csv(DATA / "order_histogram.csv", [{"from": float(edges[i]), "to": float(edges[i + 1]), "count": int(h[i])} for i in range(len(h))])
    del f, m

    # ---- 場の作り直し ----
    re = []
    for s in REMAKE:
        g = make_field(s)
        a, b = g["a"], g["b"]
        re.append({"seed": s, "times": float(same(a, b)[:, :100].sum(1).mean() / FLAT_PAIRS),
                   "three_times": float(same(a, b, 3).sum(1).mean() / (200 / 1728)),
                   "reverse_times": float(reverse_same(a, b)[:, :100].sum(1).mean() / FLAT_PAIRS)})
        del g, a, b
    out["remake"] = re
    (RES / "a3010_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    M = out["main"]
    # ---- 図1：組の数で見た見込みと、偏りのある場 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.bar([0], [FLAT_PAIRS], color=GRAY, width=0.55, label="式の値（どの子音も同じ割合と見た見込み）")
    ax.bar([1, 2], [M["mean"][0], out["order"]["reverse_times"][0] * FLAT_PAIRS], color=ORANGE, width=0.55, label="数えた値（つながりのない2つの言葉、20,000組）")
    whisker(ax, 1, M["mean"]); whisker(ax, 2, out["order"]["reverse_times"], FLAT_PAIRS)
    for i, (v, t) in enumerate([(FLAT_PAIRS, "0.69組"), (M["mean"][0], f"{num(M['mean'][0], 2)}組\n（{num(M['times'][0], 2)}倍）"),
                                (out["order"]["reverse_times"][0] * FLAT_PAIRS, f"{num(out['order']['reverse_times'][0] * FLAT_PAIRS, 2)}組\n（{num(out['order']['reverse_times'][0], 2)}倍）")]):
        ax.text(i, v + 0.05, t, ha="center", fontsize=9.5)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["どの子音も同じ割合\nと見た見込み", "偏りがあり、多い音が\n2つの言葉で同じ", "偏りがあり、多い音の\n順が真逆"], fontsize=9.5)
    ax.set_ylim(0, 2.3); ax.set_ylabel("100語で偶然にそろう組の平均（組）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("多い音が両方で同じなら増え、順が真逆なら減る")
    save(fig, "a3010_vs_equal.png", SRC + "型は前の2つの子音。細い線は平均の幅")

    # ---- 図2：偏りの強さ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(4)
    ax.bar(x, [z["times"] for z in st], color=ORANGE, width=0.55, label="数えた倍率")
    ax.plot(x, [z["formula_times"] for z in st], "o", color=GRAY, ms=6, mec=INK, mew=0.6, label="式の倍率")
    for i, z in enumerate(st):
        whisker(ax, i, [z["times"], z["times_lo"], z["times_hi"]])
        ax.text(i, z["times_hi"] + 0.1, f"{num(z['times'], 2)}倍", ha="center", fontsize=9.5)
    ax.axhline(1, color=INK, ls=":", lw=1.2)
    ax.set_xticks(x); ax.set_xticklabels(["偏りなし\n（1倍）", "弱い\n（3.16倍）", "主な置き方\n（10倍）", "強い\n（31.6倍）"])
    ax.set_xlabel("いちばん多い音は、いちばん少ない音の何倍出るか"); ax.set_ylabel("同じ割合と見た見込みに対する倍率（倍）")
    ax.set_ylim(0, 4.3); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("多い音が両方で同じとき、偏りが強いほど偶然の組は増える")
    save(fig, "a3010_strength.png", SRC + "100語・子音2つ。点線は1倍", y=-0.08)

    # ---- 図3：音の多さの順をでたらめに入れかえる ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.hist(r, bins=edges, color=ORANGE, edgecolor="white", lw=0.5, label="順をでたらめに入れかえた20,000通り")
    top = h.max()
    for v, t, y, ha, dx in [(1.0, "同じ割合と見た見込み（1倍）", 1.16, "left", 0.02), (q * 144, "順が同じ 2.14倍", 0.5, "right", -0.02),
                    (out["order"]["reverse_formula_times"], "順が真逆\n0.36倍", 0.62, "center", 0.0)]:
        ax.plot([v, v], [0, top * (y - 0.02)], color=INK if v == 1.0 else GRAY, ls=":" if v == 1.0 else "-", lw=1.4)
        ax.text(v + dx, top * y, t, ha=ha, fontsize=9)
    ax.set_xlim(0.15, 2.35); ax.set_ylim(0, top * 1.32)
    ax.set_xlabel("同じ割合と見た見込みに対する倍率（倍）"); ax.set_ylabel("入れかえ方の数（20,000通りのうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("音の多さの順が言葉ごとに違えば、増えるとは限らない")
    save(fig, "a3010_order.png", SRC + "倍率は入れかえ方ごとの式の値。灰色の線は順が同じ・真逆のときの式の値")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
