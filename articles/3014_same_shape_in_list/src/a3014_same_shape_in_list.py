"""3014 3つの子音の型で作った200語の一覧に、同じ型の語があって1つに決まらない語は何語あるか（似た語の偶然）

共通の場（場の種3009）の言葉Aの一覧20,000個だけを使い、同じ型（3つの子音が同じ）の語がほかにもある語を数える。
400語・1,000語の一覧は、場面の乱数で2,000個作って確かめる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, draw_sounds, field_check, rounded, FIELD_EXPECTED, round_half_up, mean_band, ratio_band, q_inv, save, RES, DATA,
                    SHARE, FLAT, PAIRS, WORDS, CONS, ORANGE, GRAY, INK)

ART = 3014
SRC = "出典：作成者が置いた架空の言葉A（記事3014。乱数の種 3009）"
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


# ---------------- 式 ----------------
def shape_rates(cons=3, share=SHARE):
    p = np.array([1.0])
    for _ in range(cons):
        p = np.outer(p, share).ravel()
    return p


def f_words(n, p):
    """1つに決まらない語の数の平均"""
    return float(n * (p * (1 - (1 - p) ** (n - 1))).sum())


def f_shapes(n, p):
    """重なる型（2語以上ある型）の数の平均"""
    return float((1 - (1 - p) ** n - n * p * (1 - p) ** (n - 1)).sum())


# ---------------- 数える ----------------
def count(a, cons=3):
    """一覧ごと：1つに決まらない語の数、重なる型の数、いちばん重なる型の語数、同じ型の2語の組の数、語が2・3・4・5以上の型の数"""
    n = a.shape[1]
    code = np.zeros(a.shape[:2], np.int32)
    for c in range(cons):
        code = code * 12 + a[..., c]
    s = np.sort(code, axis=1); rows = np.arange(len(a))
    run = np.ones(len(a), np.int32); hist = np.zeros((len(a), n + 2), np.int32)
    for i in range(1, n + 1):
        go = s[:, i] == s[:, i - 1] if i < n else np.zeros(len(a), bool)
        end = ~go; hist[rows[end], run[end]] += 1
        run = np.where(go, run + 1, 1)
    k = np.arange(n + 2)
    words = (hist[:, 2:] * k[2:]).sum(1); shapes = hist[:, 2:].sum(1)
    top = np.where(hist > 0, k, 0).max(1); pairs = (hist * (k * (k - 1) // 2)).sum(1)
    return {"words": words, "shapes": shapes, "top": top, "pairs": pairs, "extra": n - hist.sum(1),
            "by_size": np.column_stack([hist[:, 2], hist[:, 3], hist[:, 4], hist[:, 5:].sum(1)]),
            "words_big": (hist[:, 4:] * k[4:]).sum(1)}


def main():
    t0 = time.time()
    f = make_field(); out = {"field_check": check(f)}
    a = f["a"]; del f
    p3, u3, p2 = shape_rates(3), shape_rates(3, FLAT), shape_rates(2)

    # ---- 主な値 ----
    c = count(a); n = WORDS
    out["main"] = {"words": avg(c["words"]), "formula": f_words(n, p3), "formula_flat": f_words(n, u3), "ratio_formula": f_words(n, p3) / f_words(n, u3),
                   "ratio_counted": [v / f_words(n, u3) for v in mean_band(c["words"])], "share_pct": [v / n * 100 for v in mean_band(c["words"])],
                   "min": int(c["words"].min()), "max": int(c["words"].max()), "none_lists": int((c["words"] == 0).sum()),
                   "shapes": avg(c["shapes"]), "shapes_formula": f_shapes(n, p3), "top": avg(c["top"]),
                   "extra": avg(c["extra"]), "pairs": avg(c["pairs"]), "pairs_formula": n * (n - 1) / 2 * float((p3 ** 2).sum()),
                   "extra_formula": n - float((1 - (1 - p3) ** n).sum()),
                   "by_size": [avg(c["by_size"][:, i]) for i in range(4)], "top_dist_pct": {str(k): float((c["top"] == k).mean() * 100) for k in range(2, int(c["top"].max()) + 1)},
                   "flat_over_pct": pct(c["words"] <= f_words(n, u3))}
    print("main", round(time.time() - t0, 1))

    # ---- どの型に集まるか：よく出る型の順 ----
    order = np.argsort(-p3, kind="stable")
    code = (a[..., 0].astype(np.int32) * 12 + a[..., 1]) * 12 + a[..., 2]
    amb = np.zeros(len(p3)); tot = np.zeros(len(p3))
    for i in range(0, PAIRS, 2000):
        cc = code[i:i + 2000]; t = np.zeros((len(cc), len(p3)), np.int32); np.add.at(t, (np.arange(len(cc))[:, None], cc), 1)
        amb += np.where(t > 1, t, 0).sum(0); tot += t.sum(0)
    amb /= PAIRS; tot /= PAIRS
    grp = []
    for lo, hi in ((0, 50), (50, 200), (200, 500), (500, 1728)):
        ix = order[lo:hi]; grp.append({"rank": f"{lo + 1}〜{hi}番目", "shapes": hi - lo, "words": float(tot[ix].sum()), "not_unique": float(amb[ix].sum()),
                                       "not_unique_pct": float(amb[ix].sum() / tot[ix].sum() * 100), "share_of_all_pct": float(amb[ix].sum() / amb.sum() * 100)})
    out["by_rank"] = grp

    # ---- 語の数・子音の数・偏りの強さ ----
    rows = []
    for w in (50, 100, 200):
        x = c["words"] if w == 200 else count(a[:, :w])["words"]; v = avg(x)
        rows.append({"words": w, "lists": PAIRS, "counted": v["mean"][0], "low": v["mean"][1], "high": v["mean"][2], "q05": v["q05"], "q95": v["q95"],
                     "formula": f_words(w, p3), "formula_flat": f_words(w, u3), "none_pct": float((x == 0).mean() * 100)})
    big = draw_sounds(np.random.default_rng([ART, 4]), (2000, 1000, CONS))
    for w in (400, 1000):
        x = count(big[:, :w])["words"]; v = avg(x)
        rows.append({"words": w, "lists": 2000, "counted": v["mean"][0], "low": v["mean"][1], "high": v["mean"][2], "q05": v["q05"], "q95": v["q95"],
                     "formula": f_words(w, p3), "formula_flat": f_words(w, u3), "none_pct": float((x == 0).mean() * 100)})
    out["by_words"] = rows; write_csv(RES / "by_words.csv", rows)
    out["within10"] = max(w for w in range(2, 400) if f_words(w, p3) <= 10)
    out["ratio_100_to_200"] = f_words(200, p3) / f_words(100, p3)
    out["ratio_100_to_200_counted"] = list(ratio_band(c["words"], count(a[:, :100])["words"]))
    x2 = count(a, 2)
    out["type2"] = {"words": avg(x2["words"]), "formula": f_words(n, p2), "formula_flat": f_words(n, shape_rates(2, FLAT))}
    x4 = shape_rates(4)
    out["type4_formula"] = {"words": f_words(n, x4), "flat": f_words(n, shape_rates(4, FLAT))}
    st = []
    for k in (0, .5, 1, 1.5):
        s = SHARE ** k; s = s / s.sum(); st.append({"power": k, "most_least": float(s[0] / s[-1]), "formula": f_words(n, shape_rates(3, s))})
    out["strength"] = st
    print("sizes", round(time.time() - t0, 1))

    # ---- 場を作り直す ----
    re = []
    for s in REMAKE:
        g = draw_sounds(np.random.default_rng([s, 0]), (PAIRS, WORDS, CONS)); d = count(g)
        re.append({"seed": s, "words": float(d["words"].mean()), "shapes": float(d["shapes"].mean()), "top": float(d["top"].mean())})
    out["remake"] = {"rows": re, **{k: spread(out["main"][k]["mean"][0], [r[k] for r in re]) for k in ("words", "shapes", "top")}}
    h = np.bincount(c["words"], minlength=100)
    write_csv(DATA / "not_unique_words.csv", [{"words": i, "lists": int(v)} for i, v in enumerate(h) if v])
    dump(out, "a3014_main.json"); m = out["main"]
    print("remake", round(time.time() - t0, 1))

    # ---- 図1：一覧ごとの散らばり ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); xs = np.arange(len(h))
    ax.bar(xs, h / PAIRS * 100, width=.9, color=ORANGE, label="偏りのある子音で作った一覧（20,000個）")
    ax.axvline(m["formula"], color=GRAY, lw=1.6, label=f"式の平均 {m['formula']:.2f}語")
    ax.axvline(m["formula_flat"], color=GRAY, lw=1.6, ls="--", label=f"どの子音も同じ割合と見た平均 {m['formula_flat']:.2f}語")
    ax.set_xlim(0, 100); ax.set_xlabel("200語のうち、1つに決まらない語の数"); ax.set_ylabel("一覧の割合（%）"); ax.set_ylim(0, 6.6)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right"); ax.set_title("同じ割合と見た見込みの約2.5倍で、一覧ごとにも振れる")
    save(fig, "a3014_histogram.png", SRC)

    # ---- 図2：語の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); g = np.arange(2, 1001)
    ax.plot(g, [f_words(w, p3) / w * 100 for w in g], color=GRAY, lw=1.5, label="式")
    ax.plot(g, [f_words(w, u3) / w * 100 for w in g], color=GRAY, lw=1.5, ls="--", label="どの子音も同じ割合と見た式")
    ax.plot([r["words"] for r in rows], [r["counted"] / r["words"] * 100 for r in rows], "o", color=ORANGE, ms=7, label="数えた値")
    for r in rows:
        ax.text(r["words"] + 14, r["counted"] / r["words"] * 100 - (6 if r["words"] == 1000 else 2), f"{r['words']:,}語のうち{r2(r['counted'])}語", fontsize=8.5, ha="right" if r["words"] == 1000 else "left", va="center", bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.set_xlim(0, 1030); ax.set_ylim(0, 80); ax.set_xlabel("一覧の語の数"); ax.set_ylabel("1つに決まらない語の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("一覧を長くすると、決まらない語は割合でも増える")
    save(fig, "a3014_by_words.png", SRC.replace("3009）", "3009・3014）") + "。400語と1,000語は2,000個、ほかは20,000個")

    # ---- 図3：何を数えるか ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    v = [m["words"], m["pairs"], m["extra"], m["shapes"]]; lab = ["1つに決まら\nない語（語）", "同じ型の\n2語の組（組）", "型の数より\n多い語（語）", "重なる型\n（種類）"]
    ax = axes[0]; ax.bar(range(4), [z["mean"][0] for z in v], width=.6, color=ORANGE, label="平均")
    for i, z in enumerate(v):
        ax.plot([i, i], [z["q05"], z["q95"]], color=INK, lw=1.2, label="1つの一覧での振れ（5%点〜95%点）" if i == 0 else None); ax.text(i + .06, z["mean"][0] + 1, r2(z["mean"][0]), fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 82); ax.set_title("同じ一覧でも、数え方で違う", fontsize=12); ax.set_ylabel("1つの一覧あたり"); ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]; z = [s["mean"][0] for s in m["by_size"]]; ax.bar(range(4), z, width=.6, color=ORANGE, label="型の数（平均）")
    for i, q in enumerate(z):
        ax.text(i, q + .3, r2(q), ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(["2語", "3語", "4語", "5語以上"]); ax.set_ylim(0, 24); ax.set_xlabel("同じ型の語の数"); ax.set_ylabel("型の数（種類）")
    ax.set_title("重なる型の多くは2語", fontsize=12); ax.legend(frameon=False, fontsize=8.5); fig.tight_layout()
    save(fig, "a3014_what_to_count.png", SRC + "。200語の一覧20,000個")
    print("done", out["field_check"]["all_equal"], round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
