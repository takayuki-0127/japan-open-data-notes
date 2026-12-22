"""3016 どの子音も同じ割合で出ると見て引いた線を使うと、つながりのない2つの言葉を「あり」と見る割合は何%になるか（似た語の偶然）

共通の場（場の種3009）の、つながりのない2つの言葉20,000組を前の100語で比べる。
線を、同じ割合と見て引いたとき・置いた割合で引いたとき・比べる一覧から引いたとき・並べ替えて引いたときで比べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, draw_sounds, same, chance_one, tail, line_of, shuffle_lines, field_check, rounded, FIELD_EXPECTED,
                    round_half_up, mean_band, ratio_band, q_inv, save, RES, DATA, SHARE, PAIRS, WORDS, CONS, ORANGE, GRAY, INK)

ART = 3016
SRC = "出典：作成者が置いた架空の言葉A・言葉B（記事3016。乱数の種 3009）"
Q0, QF = chance_one(), 1 / 144          # 1組の語がそろう割合：置いた割合、どの子音も同じ割合と見たとき
SHUF = 5000
REMAKE = (300901, 300902, 300903, 300904, 300905)


# ---------------- 書き出しと数え方の小さな関数 ----------------
def pct(x):
    """割合（%）と幅。返り値は［平均、幅の下、幅の上］"""
    return list(mean_band(np.asarray(x) * 100.0))


def avg(x):
    """平均と幅、1つずつの振れ（5%点〜95%点）"""
    return {"mean": list(mean_band(x)), "q05": float(q_inv(x, .05)), "q95": float(q_inv(x, .95))}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        keys = list(rows[0]); f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")


def check(f):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def spread(main, others):
    """作り直した場の値の幅と、主な値がその外に出るか"""
    return {"main": main, "values": others, "min": min(others), "max": max(others),
            "main_outside": bool(main < min(others) or main > max(others))}


def r2(x):
    """図の中の数字：小数2桁に四捨五入"""
    return f"{round_half_up(x, 2):.2f}"


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def one(n, q, k):
    """ちょうど k 組になる割合（式）"""
    return tail(n, q, k) - tail(n, q, k + 1)


def list_lines(a, b, pooled=False):
    """比べる2つの一覧で数えた子音の割合から引いた線（組ごと）"""
    if pooled:
        q = sum((a == s).mean((1, 2)) * (b == s).mean((1, 2)) for s in range(12)) ** 2
    else:
        q = np.ones(len(a))
        for c in range(2):
            q = q * sum((a[..., c] == s).mean(1) * (b[..., c] == s).mean(1) for s in range(12))
    memo = {}
    return np.array([memo.setdefault(round(float(z), 5), line_of(a.shape[1], round(float(z), 5))) for z in q])


def main():
    t0 = time.time()
    f = make_field(); out = {"field_check": check(f)}
    fa, fb = f["a"], f["b"]; del f
    m = same(fa, fb); x = m[:, :100].sum(1); LF, LT = line_of(100, QF), line_of(100, Q0)

    # ---- 主な値と、一覧の長さ ----
    rows = []
    for w in (50, 100, 200):
        n = m[:, :w].sum(1); lf, lt = line_of(w, QF), line_of(w, Q0)
        rows.append({"words": w, "line_flat": lf, "meant_pct": 100 * tail(w, QF, lf), "counted_flat": pct(n >= lf), "formula_flat": 100 * tail(w, Q0, lf),
                     "line_true": lt, "counted_true": pct(n >= lt), "formula_true": 100 * tail(w, Q0, lt)})
    out["by_words"] = rows
    out["main"] = {**rows[1], "times_meant": [v / rows[1]["meant_pct"] for v in rows[1]["counted_flat"]], "pairs": avg(x), "mean_flat": 100 * QF, "mean_true": 100 * Q0}
    # 線は整数なので、つもりがちょうど5%になるように「2組のときは一部だけあり」と見た場合（式）
    g = (.05 - tail(100, QF, LF)) / one(100, QF, LF - 1)
    out["exact5"] = {"part_at_2": g, "real_pct": 100 * (tail(100, Q0, LF) + g * one(100, Q0, LF - 1))}
    lens = [{"words": w, "line_flat": line_of(w, QF), "meant_pct": 100 * tail(w, QF, line_of(w, QF)), "real_pct": 100 * tail(w, Q0, line_of(w, QF)),
             "line_true": line_of(w, Q0), "real_true_pct": 100 * tail(w, Q0, line_of(w, Q0))} for w in range(20, 401)]
    write_csv(RES / "by_words.csv", lens); z = [r["real_pct"] for r in lens if r["words"] >= 50]
    out["lengths_50_400"] = {"min": min(z), "max": max(z), "over5_all": bool(min(z) > 5)}

    # ---- 偏りの強さと、音の多さの順 ----
    st = []
    for i, k in enumerate((0, .25, .5, .75, 1, 1.5)):
        s = SHARE ** k; s = s / s.sum(); r = {"power": k, "most_least": float(s[0] / s[-1]), "formula": 100 * tail(100, chance_one(s), LF)}
        if k == 1:
            n = x
        else:
            a, b = (draw_sounds(np.random.default_rng([ART, 10 + 2 * i + j]), (PAIRS, 100, 2), s) for j in (0, 1)); n = same(a, b).sum(1)
        c = pct(n >= LF); st.append({**r, "counted": c[0], "low": c[1], "high": c[2]})
    out["strength"] = st; write_csv(RES / "strength.csv", st)
    rev = (fa[:, :100, :2] == 11 - fb[:, :100, :2]).all(-1).sum(1)
    out["reverse_order"] = {"formula": 100 * tail(100, chance_one(SHARE, SHARE[::-1]), LF), "counted": pct(rev >= LF)}
    rng = np.random.default_rng([ART, 5]); rate = {}
    od = np.array([100 * tail(100, chance_one(SHARE, rng.permutation(SHARE)), LF) for _ in range(PAIRS)])
    out["random_order"] = {"real_pct": avg(od), "over5": pct(od > 5), "below_meant": pct(od < rows[1]["meant_pct"])}
    # いちばん多い音から何番目までの順が両方で同じなら、どうなるか
    part = []
    for k in (0, 2, 4, 6, 12):
        v = np.array([100 * tail(100, chance_one(SHARE, np.r_[SHARE[:k], rng.permutation(SHARE[k:])]), LF) for _ in range(2000)]); part.append({"same_top": k, "real_pct": avg(v), "over5": pct(v > 5)})
    out["same_top"] = part
    print("strength", round(time.time() - t0, 1))

    # ---- 線の引き方を直す ----
    a, b = fa[:, :100, :2], fb[:, :100, :2]; fix = {}
    for name, p in (("by_place", False), ("pooled", True)):
        l = list_lines(a, b, p); fix[name] = {"real": pct(x >= l), "lines": {str(k): int(v) for k, v in enumerate(np.bincount(l)) if v}}
    l = shuffle_lines(fa[:SHUF, :100], fb[:SHUF, :100], [ART, 4]); fix["shuffle"] = {"real": pct(x[:SHUF] >= l), "lines": {str(k): int(v) for k, v in enumerate(np.bincount(l)) if v}}
    out["fixed_lines"] = fix
    print("fixed", round(time.time() - t0, 1))
    h, top = np.bincount(x, minlength=10), 9
    write_csv(DATA / "pair_counts.csv", [{"pairs": i, "counted_pct": float(h[i] / PAIRS * 100), "formula_pct": 100 * one(100, Q0, i), "flat_pct": 100 * one(100, QF, i)} for i in range(top + 1)])
    del fa, fb, m, a, b

    # ---- 場を作り直す ----
    re = []
    for s in REMAKE:
        a, b = (draw_sounds(np.random.default_rng([s, k]), (PAIRS, WORDS, CONS))[:, :100, :2] for k in (0, 1)); n = same(a, b).sum(1)
        re.append({"seed": s, "flat": float((n >= LF).mean() * 100), "true": float((n >= LT).mean() * 100), "by_place": float((n >= list_lines(a, b)).mean() * 100)})
    out["remake"] = {"rows": re, "flat": spread(rows[1]["counted_flat"][0], [r["flat"] for r in re]), "true": spread(rows[1]["counted_true"][0], [r["true"] for r in re]),
                     "by_place": spread(fix["by_place"]["real"][0], [r["by_place"] for r in re])}
    dump(out, "a3016_main.json"); print("remake", round(time.time() - t0, 1))

    # ---- 図1：組の数の割合と2つの線 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); xs = np.arange(top + 1)
    ax.bar(xs - .2, [100 * one(100, QF, i) for i in xs], width=.4, color=GRAY, label="どの子音も同じ割合と見た見込み（式）")
    ax.bar(xs + .2, h[:top + 1] / PAIRS * 100, width=.4, color=ORANGE, label="偏りのある子音で数えた値")
    ax.axvline(LF - .5, color=GRAY, ls="--", lw=1.6, label=f"同じ割合と見て引いた線（{LF}組）"); ax.axvline(LT - .5, color=INK, ls=":", lw=1.5, label=f"置いた割合で引いた線（{LT}組）")
    ax.set_xticks(xs); ax.set_ylim(0, 56); ax.set_xlabel("100語のうち、そろう組の数"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"線3組以上は、見込みでは{r2(rows[1]['meant_pct'])}%、数えると{r2(rows[1]['counted_flat'][0])}%")
    save(fig, "a3016_pair_counts.png", SRC + "。つながりのない2つの言葉、20,000組")

    # ---- 図2：線の引き方ごと ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); v = [rows[1]["counted_flat"], rows[1]["counted_true"], fix["by_place"]["real"], fix["shuffle"]["real"]]
    lab = ["同じ割合と見た線\n（3組）", "置いた割合で\n引いた線（5組）", "比べる一覧で数えた\n割合から引いた線", "並べ替えて引いた線\n（5,000組）"]
    ax.bar(range(4), [q[0] for q in v], width=.6, color=ORANGE, label="つながりのない言葉を「あり」と見た割合")
    for i, q in enumerate(v):
        ax.plot([i, i], q[1:], color=INK, lw=1.1); ax.text(i + .05, q[2] + .5, f"{r2(q[0])}%", fontsize=9.5, ha="center")
    ax.axhline(5, color=INK, ls=":", lw=1.2, label="5%"); ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 23); ax.set_ylabel("「つながりあり」と見た割合（%）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("一覧の子音の割合から線を引き直すと、5%より下に戻る")
    save(fig, "a3016_lines.png", SRC + "。100語。細い線は幅")

    # ---- 図3：偏りの強さ・順の違い ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3)); ax = axes[0]
    ks = np.linspace(0, 1.6, 81); fv = []
    for k in ks:
        s = SHARE ** k; fv.append(100 * tail(100, chance_one(s / s.sum()), LF))
    ax.plot(ks, fv, color=GRAY, lw=1.5, label="式"); ax.plot([r["power"] for r in st], [r["counted"] for r in st], "o", color=ORANGE, ms=6.5, label="数えた値"); ax.axhline(5, color=INK, ls=":", lw=1.2, label="5%")
    ax.set_xlim(-.05, 1.65); ax.set_ylim(0, 55); ax.set_xlabel("偏りの強さ（0＝どの子音も同じ、1＝置いた割合）"); ax.set_ylabel("「つながりあり」と見た割合（%）"); ax.legend(frameon=False, fontsize=9); ax.set_title("両方で同じ音が多いとき", fontsize=12)
    ax = axes[1]; ax.hist(od, bins=np.arange(0, 20, .5), weights=np.full(len(od), 100 / len(od)), color=ORANGE, label="順を20,000通り入れかえた値（式）")
    ax.axvline(5, color=INK, ls=":", lw=1.2, label="5%"); ax.axvline(rows[1]["formula_flat"], color=GRAY, lw=1.5, label="順が両方で同じとき（式）"); ax.set_xlim(0, 20)
    ax.set_xlabel("「つながりあり」と見る割合（%）"); ax.set_ylabel("順の入れかえ方の割合（%）"); ax.set_title("音の多さの順が2つの言葉で違うとき", fontsize=12); yl = ax.get_ylim()[1]; ax.set_ylim(0, yl * 1.35); ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.58, 1)); fig.tight_layout()
    save(fig, "a3016_strength_order.png", SRC.replace("3009）", "3009・3016）") + "。線は3組、100語")
    print("done", out["field_check"]["all_equal"], round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
