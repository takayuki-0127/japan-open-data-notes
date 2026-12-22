"""3009 つながりのない2つの言葉の100語を同じ意味どうしで比べると、偶然にそろう組は平均何組出て、1組も出ない割合は何%か（似た語の偶然）

共通の場（場の種3009）のつながりのない2つの言葉、20,000組。型は前の2つの子音。
この場面で足す乱数の種は3009の後ろに4以降の番号を付けたもの（子音18種と、同じ型の語を作らない一覧だけに使う）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, same, chance_one, tail, draw_sounds, mean_band, q_inv, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, SHARE, PAIRS, DATA, RES, ORANGE, GRAY, INK)

ART = 3009
SRC = "出典：作成者が置いた架空のデータ（記事3009）。"
REMAKE = [300901, 300902, 300903]
SHARE18 = np.array([15, 13, 11, 10, 8, 7, 6, 5, 5, 4, 3, 3, 2, 2, 2, 2, 1, 1]) / 100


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


def look(hit, n, q):
    """組の数のまとめ。hit：組の数、n：語数、q：1組がそろう割合（式）"""
    return {"words": n, "mean": avg(hit), "zero_pct": pct(hit == 0), "swing": swing(hit),
            "formula_mean": n * q, "formula_zero_pct": (1 - q) ** n * 100}


def distinct_list(k, words=60):
    """同じ型の語を作らない一覧：600語まで引き、前に出た型をとばして words 語を取る"""
    g = draw_sounds(np.random.default_rng([ART, k]), (PAIRS, 600, 2))
    c = g[..., 0].astype(np.int16) * 12 + g[..., 1]
    out = np.zeros((PAIRS, words), np.int16)
    for i in range(PAIRS):
        u, ix = np.unique(c[i], return_index=True)
        if len(ix) < words:
            raise ValueError("600語では足りない")
        out[i] = c[i][np.sort(ix)[:words]]
    return out


def main():
    f = make_field()
    out = {"field_check": check_field(f)}
    q = chance_one()
    m = same(f["a"], f["b"])
    n1 = m[:, :100].sum(1)

    # ---- 主な値：100語 ----
    main_ = look(n1, 100, q)
    main_["one_pair_formula_pct"] = q * 100
    main_["three_or_more_pct"] = pct(n1 >= 3)
    main_["three_or_more_formula_pct"] = tail(100, q, 3) * 100
    main_["at_least_one_pct"] = pct(n1 >= 1)
    out["main"] = main_
    cnt = np.bincount(n1, minlength=9)
    dist = []
    for k in range(int(n1.max()) + 1):
        dist.append({"pairs": k, "count": int(cnt[k]), "counted_pct": float(cnt[k] / PAIRS * 100),
                     "formula_pct": (tail(100, q, k) - tail(100, q, k + 1)) * 100})
    out["distribution"] = dist
    write_csv(DATA / "distribution_100.csv", dist)

    # ---- 語数を変える ----
    out["by_words"] = [look(m[:, :w].sum(1), w, q) for w in (50, 100, 200)]

    # ---- 子音18種 ----
    a, b = (draw_sounds(np.random.default_rng([ART, k]), (PAIRS, 100, 2), SHARE18) for k in (4, 5))
    out["sounds18"] = look(same(a, b).sum(1), 100, chance_one(SHARE18))
    del a, b

    # ---- 一覧の中に同じ型の語を作らない（60語） ----
    free = look(m[:, :60].sum(1), 60, q)
    ca = f["a"][:, :60, 0].astype(np.int16) * 12 + f["a"][:, :60, 1]
    top_free = float((ca == 0).mean() * 100)
    x60 = m[:, :60].sum(1)
    del f, m
    a, b = distinct_list(6), distinct_list(7)
    hit = (a == b).sum(1)
    use_a, use_b = np.bincount(a.ravel(), minlength=144) / a.size, np.bincount(b.ravel(), minlength=144) / b.size
    perm = np.random.default_rng([ART, 8]).permuted(b, axis=1)      # 言葉Bの並びをでたらめに直した比べ
    mixed = (a == perm).sum(1)
    out["distinct60"] = {
        "allowed": free, "distinct_mean": avg(hit), "distinct_zero_pct": pct(hit == 0), "distinct_swing": swing(hit),
        "diff_mean": [float(hit.mean() - x60.mean())] + [float(hit.mean() - x60.mean() + s * 1.96 * np.sqrt(hit.var(ddof=1) / PAIRS + x60.var(ddof=1) / PAIRS)) for s in (-1, 1)],
        "top_type_share_allowed_pct": top_free, "top_type_share_allowed_formula_pct": float(SHARE[0] ** 2 * 100),
        "top_type_share_distinct_pct": float(use_a[0] * 100), "top_type_limit_pct": 100 / 60,
        "mixed_mean": avg(mixed), "first20_mean": avg((a[:, :20] == b[:, :20]).sum(1)), "last20_mean": avg((a[:, 40:] == b[:, 40:]).sum(1)),
        "mean_from_type_shares": float(60 * (use_a * use_b).sum())}
    del a, b, perm

    # ---- 場の作り直し ----
    re = []
    for s in REMAKE:
        g = make_field(s)
        mm = same(g["a"], g["b"])
        r1, r2 = mm[:, :100].sum(1), mm.sum(1)
        re.append({"seed": s, "mean_100": float(r1.mean()), "zero_pct_100": float((r1 == 0).mean() * 100),
                   "mean_200": float(r2.mean()), "zero_pct_200": float((r2 == 0).mean() * 100)})
        del g, mm
    out["remake"] = re

    (RES / "a3009_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = []
    for nm, r in [("50語", out["by_words"][0]), ("100語", out["by_words"][1]), ("200語", out["by_words"][2]), ("100語・子音18種", out["sounds18"]), ("60語", free)]:
        rows.append({"setting": nm, "mean": r["mean"][0], "mean_lo": r["mean"][1], "mean_hi": r["mean"][2], "formula_mean": r["formula_mean"],
                     "zero_pct": r["zero_pct"][0], "zero_lo": r["zero_pct"][1], "zero_hi": r["zero_pct"][2], "formula_zero_pct": r["formula_zero_pct"]})
    write_csv(RES / "settings.csv", rows)

    # ---- 図1：組の数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    k = np.arange(len(dist))
    v = [d["counted_pct"] for d in dist]
    ax.bar(k, v, color=ORANGE, width=0.65, label="数えた割合（20,000組）")
    ax.plot(k, [d["formula_pct"] for d in dist], "o", color=GRAY, ms=6, mec=INK, mew=0.6, label="式の値")
    for i, z in enumerate(v):
        ax.text(i, max(z, dist[i]["formula_pct"]) + 1.1, f"{num(z, 2)}%", ha="center", fontsize=9)
    ax.axvline(main_["mean"][0], color=INK, ls=":", lw=1.2)
    ax.text(main_["mean"][0] + 0.06, 38.2, f"平均 {num(main_['mean'][0], 2)}組", fontsize=9.5)
    ax.set_xticks(k); ax.set_ylim(0, 41)
    ax.set_xlabel("同じ意味どうしで音の型がそろった組の数（100語）"); ax.set_ylabel("2つの言葉の組の割合（%）")
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("つながりのない2つの言葉でも、8割近くは1組以上そろう")
    save(fig, "a3009_distribution.png", SRC + "型は前の2つの子音")

    # ---- 図2：語数ごとの平均と0組の割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    x = np.arange(3)
    for ax, key, fk, yl, tt in [(axes[0], "mean", "formula_mean", "そろった組の平均（組）", "平均は語数に比例する"),
                                (axes[1], "zero_pct", "formula_zero_pct", "1組も出ない割合（%）", "1組も出ないことは減っていく")]:
        v = [r[key] for r in out["by_words"]]
        ax.bar(x, [z[0] for z in v], color=ORANGE, width=0.55, label="数えた値")
        ax.plot(x, [r[fk] for r in out["by_words"]], "o", color=GRAY, ms=6, mec=INK, mew=0.6, label="式の値")
        top = max(z[0] for z in v)
        for i, z in enumerate(v):
            whisker(ax, i, z)
            ax.text(i, z[2] + top * 0.03, f"{num(z[0], 2)}", ha="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels(["50語", "100語", "200語"]); ax.set_ylim(0, top * 1.2)
        ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left"); axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    save(fig, "a3009_by_words.png", SRC + "細い線は平均の幅（±1.96×標準偏差÷√20,000）")

    # ---- 図3：同じ型の語を作らない一覧 ----
    d = out["distinct60"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, v, yl, tt, un in [(axes[0], [free["mean"], d["distinct_mean"]], "そろった組の平均（組）", "偶然の組は減る", "組"),
                              (axes[1], [[d["top_type_share_allowed_pct"]] * 3, [d["top_type_share_distinct_pct"]] * 3], "一覧の語のうちの割合（%）", "いちばん出やすい型（音1・音1）の割合", "%")]:
        ax.bar([0], [v[0][0]], color=ORANGE, width=0.5)
        ax.bar([1], [v[1][0]], color=ORANGE, width=0.5, hatch="//", edgecolor="white")
        top = max(z[0] for z in v)
        for i, z in enumerate(v):
            if z[1] != z[2]:
                whisker(ax, i, z)
            ax.text(i, z[2] + top * 0.03, f"{num(z[0], 2)}{un}", ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["同じ型の語が\nあってもよい", "同じ型の語を\n作らない"]); ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, top * 1.2); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
    axes[1].axhline(100 / 60, color=INK, ls=":", lw=1.2)
    axes[1].text(1.58, 100 / 60 + 0.36, "60語に1回だけの\n上限 1.67%", ha="right", fontsize=8.5)
    fig.suptitle("60語の一覧で、同じ型の語を許すかどうか", y=1.0)
    fig.tight_layout()
    save(fig, "a3009_no_repeat.png", SRC + "つながりのない2つの言葉、20,000組ずつ")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
