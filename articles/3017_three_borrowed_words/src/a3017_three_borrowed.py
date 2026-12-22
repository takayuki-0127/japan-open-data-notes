"""3017 つながりのない2つの言葉に借りた語が3語あると、「つながりあり」と見える割合は何%になり、一覧を200語にすると下がるのか？（似た語の偶然）

架空の言葉A・Bの共通の場（場の種3009、つながりのない20,000組）で、前の3つの意味だけ、言葉Bの語を言葉Aの語と同じにする。
100語（線5組）と200語（線7組）で、そろう組が線以上になる割合を数える。200語では借りた語を3語のままにした形と、6語に増やした形を並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3017
SRC = "出典：作成者が置いた架空のデータ（記事3017）。架空の言葉A・Bの場（乱数の種 3009）"
Q = chance_one()                                   # つながりのない1組がそろう割合（式）
L100, L200 = line_of(100, Q), line_of(200, Q)       # 線：5組・7組
REDO = [300901, 300902, 300903, 300904, 300905]     # 場を作り直す種


def band(x, scale=1.0):
    m, lo, hi = mean_band(np.asarray(x, dtype=float) * scale)
    return {"mean": m, "lo": lo, "hi": hi}


def pct(x):
    return band(x, 100.0)


def count(x):
    return {**band(x), "p05": float(q_inv(x, .05)), "p95": float(q_inv(x, .95))}


def ratio(x, y):
    r, lo, hi = ratio_band(x, y)
    return {"ratio": r, "lo": lo, "hi": hi}


def span(rows, key):
    v = [r[key] for r in rows]
    return {"min": min(v), "max": max(v)}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, d):
    return {f"{name}_{k}": v for k, v in d.items()}


def err(ds, key="mean"):
    m = np.array([d[key] for d in ds])
    return m, [m - np.array([d["lo"] for d in ds]), np.array([d["hi"] for d in ds]) - m]


EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SHUF = 5000


def seen(m, words, k, line):
    """前の k 個の意味を借りた語（必ずそろう）にして、組の数が線以上か"""
    return m[:, k:words].sum(1) + k >= line


def f_seen(words, k, line=None):
    line = line_of(words, Q) if line is None else line
    return tail(words - k, Q, line - k) * 100 if line > k else 100.0


def main():
    f = make_field()
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    m = same(f["a"], f["b"])
    x, y, z = seen(m, 100, 3, L100), seen(m, 200, 3, L200), seen(m, 200, 6, L200)
    out["main"] = {"words100_k3": pct(x), "words200_k3": pct(y), "words200_k6": pct(z),
                   "diff_k3_200_minus_100": pct(y.astype(float) - x), "diff_k6_200_minus_k3_100": pct(z.astype(float) - x),
                   "formula": {"words100_k3": f_seen(100, 3), "words200_k3": f_seen(200, 3), "words200_k6": f_seen(200, 6)},
                   "line": {"100": L100, "200": L200},
                   "line_real_pct_formula": {"100": tail(100, Q, L100) * 100, "200": tail(200, Q, L200) * 100},
                   "chance_pairs_rest": {"100": count(m[:, 3:100].sum(1)), "200": count(m[:, 3:].sum(1))},
                   "chance_pairs_rest_formula": {"100": 97 * Q, "200": 197 * Q}}
    # 借りた語の数ごと
    rows = []
    for k in (0, 1, 2, 3, 4, 5, 6):
        r = {"borrowed": k}
        for w, L in ((100, L100), (200, L200)):
            r.update(flat(f"words{w}", pct(seen(m, w, k, L)))); r[f"words{w}_formula"] = f_seen(w, k)
        r.update(flat("diff_200_minus_100", pct(seen(m, 200, k, L200).astype(float) - seen(m, 100, k, L100))))
        rows.append(r)
    out["by_borrowed"] = rows
    out["diff_k4_200_minus_k3_100"] = pct(seen(m, 200, 4, L200).astype(float) - x)
    # 一覧の長さ（式だけ）：3語のまま／100語につき3語
    by = []
    for w in (50, 100, 150, 200, 300, 400):
        kp = round(w * 3 / 100 + 1e-9)
        by.append({"words": w, "line": line_of(w, Q), "k3_formula": f_seen(w, 3), "k_prop": kp, "prop_formula": f_seen(w, kp),
                   "line_real_pct_formula": tail(w, Q, line_of(w, Q)) * 100})
    out["by_length_formula"] = by
    # 線を1組ずらす
    out["line_shift"] = {"words100_line4": pct(seen(m, 100, 3, 4)), "words100_line4_formula": f_seen(100, 3, 4),
                         "line4_real_pct_formula": tail(100, Q, 4) * 100,
                         "words200_line6": pct(seen(m, 200, 3, 6)), "words200_line6_formula": f_seen(200, 3, 6),
                         "line6_real_pct_formula": tail(200, Q, 6) * 100}
    # 借りた語の子音が、1つにつき2割で近い音に変わって入る
    ch = np.random.default_rng([NO, 4]).random((PAIRS, 3, 2)) < .2
    ok = (~ch.any(-1)).sum(1)
    u, v = m[:, 3:100].sum(1) + ok >= L100, m[:, 3:].sum(1) + ok >= L200
    out["near_changed_20pct"] = {"words100": pct(u), "words200": pct(v), "diff": pct(v.astype(float) - u), "still_same_of_3": count(ok)}
    # 組ごとに並べ替えて引いた線（前の5,000組）
    a, b0 = f["a"][:SHUF], f["b"][:SHUF]
    b = b0.copy(); b[:, :3] = a[:, :3]
    sh = {}
    keep = {}
    for w in (100, 200):
        l1, l0 = shuffle_lines(a[:, :w], b[:, :w], [NO, 4]), shuffle_lines(a[:, :w], b0[:, :w], [NO, 4])
        keep[w] = same(a[:, :w], b[:, :w]).sum(1) >= l1
        sh[str(w)] = {"seen": pct(keep[w]), "seen_fixed_line_same_pairs": pct(seen(m[:SHUF], w, 3, {100: L100, 200: L200}[w])),
                      "no_borrow_seen": pct(same(a[:, :w], b0[:, :w]).sum(1) >= l0),
                      "line_mean": float(l1.mean()), "line_mean_no_borrow": float(l0.mean()),
                      "line_moved": band(l1.astype(float) - l0),
                      "line_share_pct": {str(i): float((l1 == i).mean() * 100) for i in range(int(l1.max()) + 1) if (l1 == i).any()}}
    sh["diff"] = pct(keep[200].astype(float) - keep[100])
    out["shuffle_line"] = sh
    # 場の作り直し
    redo = []
    del a, b, b0
    for s in REDO:
        g = make_field(s); q = same(g["a"], g["b"]); del g
        r = {"seed": s, "words100_k3": float(seen(q, 100, 3, L100).mean() * 100), "words200_k3": float(seen(q, 200, 3, L200).mean() * 100),
             "words200_k6": float(seen(q, 200, 6, L200).mean() * 100)}
        r["diff_k3"] = r["words200_k3"] - r["words100_k3"]; redo.append(r)
    out["redo"] = {"rows": redo, "span": {k: span(redo, k) for k in ("words100_k3", "words200_k3", "words200_k6", "diff_k3")}}
    json.dump(out, open(RES / "a3017_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_borrowed.csv", rows); wcsv(RES / "by_length_formula.csv", by); wcsv(RES / "redo.csv", redo)
    n1, n2 = m[:, 3:100].sum(1) + 3, m[:, 3:].sum(1) + 3; n6 = m[:, 6:].sum(1) + 6
    top = int(max(n1.max(), n2.max(), n6.max()))
    dist = [{"pairs": i, "words100_k3": int((n1 == i).sum()), "words200_k3": int((n2 == i).sum()), "words200_k6": int((n6 == i).sum())} for i in range(top + 1)]
    wcsv(DATA / "pairs_distribution.csv", dist)

    M = out["main"]
    # 図1
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ds = [M["words100_k3"], M["words200_k3"], M["words200_k6"]]; v, e = err(ds)
    ax.bar(range(3), v, 0.55, color=ORANGE, yerr=e, error_kw=EB, label="数えた割合（20,000組）")
    ax.plot(np.arange(3) + .2, [M["formula"][k] for k in ("words100_k3", "words200_k3", "words200_k6")], "D", color=GRAY, ms=7, mec="white", label="式の値")
    ax.axhline(5, color=INK, ls=":", lw=1.2, label="線を引いたときのつもり（5%以下）")
    for i, t in enumerate(v):
        ax.text(i, t + 3, f"{round_half_up(t, 3):.3f}%", ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(["100語・借りた語3語\n（線5組）", "200語・借りた語3語のまま\n（線7組）", "200語・借りた語6語\n（線7組）"])
    ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("「つながりあり」と見える割合（%）")
    ax.set_title("一覧を倍にすると、借りた語が3語のままなら下がり、\n6語に増えれば上がる（つながりのない2つの言葉）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a3017_100_vs_200_words.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    k = [r["borrowed"] for r in rows]
    for w, ls, mk in ((100, "-", "o"), (200, "--", "s")):
        ax.plot(k, [r[f"words{w}_mean"] for r in rows], ls=ls, marker=mk, color=ORANGE, mfc=ORANGE if w == 100 else "white", label=f"{w}語の一覧（線{L100 if w == 100 else L200}組）")
    ax.axhline(M["words100_k3"]["mean"], color=INK, ls=":", lw=1, label="100語・借りた語3語の値")
    for r in rows[2:5]:
        ax.text(r["borrowed"] - .08, r["words100_mean"] + 2.5, f"{round_half_up(r['words100_mean'], 1):.1f}", ha="right", fontsize=9)
    for r in rows[2:]:
        ax.text(r["borrowed"] + .1, r["words200_mean"] - 6, f"{round_half_up(r['words200_mean'], 1):.1f}", ha="left", fontsize=9)
    ax.set_xlim(-.4, 6.6); ax.set_ylim(0, 108); ax.set_xlabel("一覧に入っている借りた語の数（語）"); ax.set_ylabel("「つながりあり」と見える割合（%）")
    ax.set_title("借りた語が3語のままなら200語で下がるが、\n4語に増えるだけで100語・3語より高くなる")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a3017_by_borrowed.png", SRC)
    # 図3
    fig, ax = plt.subplots(figsize=(9, 4.6))
    sets = [("決めた線\n（5組・7組）", M["words100_k3"], M["words200_k3"]), ("線を1組下げる\n（4組・6組）", out["line_shift"]["words100_line4"], out["line_shift"]["words200_line6"]),
            ("組ごとに並べ替えて\n引いた線（5,000組）", sh["100"]["seen"], sh["200"]["seen"]), ("借りた語の子音が\n2割で近い音に変わる", out["near_changed_20pct"]["words100"], out["near_changed_20pct"]["words200"])]
    for j, (nm, ht) in enumerate((("100語の一覧", ""), ("200語の一覧", "///"))):
        v, e = err([s[j + 1] for s in sets]); xx = np.arange(4) + (j - .5) * .38
        ax.bar(xx, v, .36, color=ORANGE, hatch=ht, edgecolor="white", yerr=e, error_kw=EB, label=nm)
        for p, t in zip(xx, v):
            ax.text(p, t + 2.3, f"{round_half_up(t, 3):.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([s[0] for s in sets], fontsize=9.5); ax.set_ylim(0, 95)
    ax.set_ylabel("「つながりあり」と見える割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("借りた語が3語のとき、線の引き方と音の変わり方で割合は大きく動く")
    save(fig, "a3017_line_and_sound.png", SRC)


if __name__ == "__main__":
    main()
