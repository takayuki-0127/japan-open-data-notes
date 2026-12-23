"""3548 100個のでたらめな点の図で見つかった4点以上の線を向き10度ごとに分けると、いちばん多い向きに何%が集まり、線の向きが互いに関わりなく決まるときより何ポイント多いのか？

4点以上が乗る違う線の向き（0〜180度）を10度ずつ18に分け、いちばん多い向きに入る線の割合を数える。
比べる相手は、同じ本数を18の向きへ同じ出やすさででたらめに振ったとき。点を分け合う似た線をまとめた数え方でも比べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
import common as C
from common import (random_points, distinct_lines, pairs, band, field_check, rounded, q_inv, save, FIELD_EXPECTED, FIELD_SEED, CHARTS,
                    RES, DATA, BLUE, PURPLE, INK, GRAY)

NO = 3548
REMAKE = [353701, 353702, 353703, 353704, 353705]
SRC = "出典：作成者が置いた架空の図（記事3548、乱数の種 3537・3548）"


def pct(v):
    """割合（%）と幅。幅が0を下回る・100を超えるときは0・100で止める"""
    m, a, b = band(v, 100); return [m, max(a, 0.), min(b, 100.)]


def points(v):
    """同じ番号の図どうしの差（ポイント）と幅"""
    return list(band(v, 100))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def three(name, v):
    return {name: v[0], name + "_low": v[1], name + "_high": v[2]}


def rect(p, k):
    """正方形の図を、広さを変えずに k 対1 へ伸ばす"""
    return p * np.array([np.sqrt(k), 1 / np.sqrt(k)])


def angles(P, k=4, merge=()):
    """図ごとの、k 点以上が乗る違う線の向き（度、0〜180）。merge の数ごとに、その数以上の点を共にする線をまとめた残りの印も返す
    （乗る点の多い線から順に残し、残した線と merge 点以上を共にする線は除く）"""
    i, j = pairs(P.shape[1]); out = []; left = {z: [] for z in merge}; most = []
    for p in P:
        m, at = distinct_lines(p, k); v = p[j[at]] - p[i[at]]; out.append(np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180); most.append(int(m.sum(1).max()) if len(m) else 0)
        x = m.astype(int); c = x @ x.T; order = np.argsort(-x.sum(1), kind="stable")
        for z in merge:
            keep = []
            for q in order:
                if all(c[q, r] < z for r in keep): keep.append(q)
            left[z].append(np.array(keep, int))
    return out, left, most


def gather(A, g, wide=10, start=0., share=None):
    """図ごとの［線の本数、いちばん多い向きの割合、関わりなしのときの割合、いちばん多い向きの番号］。
    share（向きごとの出やすさ）を渡すと、比べる相手を、同じ出やすさでなくその割合で振る"""
    b = int(180 // wide); out = []
    for a in A:
        n = len(a)
        if not n: out.append((0, np.nan, np.nan, -1)); continue
        x = np.bincount((((a - start) % 180) // wide).astype(int) % b, minlength=b); r = np.bincount(g.integers(0, b, n) if share is None else g.choice(b, n, p=share), minlength=b); out.append((n, x.max() / n, r.max() / n, x.argmax()))
    return np.array(out)


def line(name, y, least=1, **more):
    z = y[y[:, 0] >= least]
    return {"setting": name, "charts": len(y), "least_lines": least, "charts_used": len(z), **three("lines", band(y[:, 0])), **three("top_pct", pct(z[:, 1])), **three("unrelated_pct", pct(z[:, 2])), **three("diff_points", points(z[:, 1] - z[:, 2])), **more}


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = random_points(n=100); A, left, _ = angles(P, 4, (2, 3)); x = gather(A, np.random.default_rng([NO, 1]))
    out["main"] = {**line("main", x), "fewest_lines": int(x[:, 0].min()), "times_of_even": float(x[:, 1].mean() * 18), "q10_q50_q90_pct": [float(100 * q_inv(x[:, 1], q)) for q in (.1, .5, .9)], "unrelated_q10_q50_q90_pct": [float(100 * q_inv(x[:, 2], q)) for q in (.1, .5, .9)],
                   "twenty_or_more_pct": pct(x[:, 1] >= .2), "unrelated_twenty_or_more_pct": pct(x[:, 2] >= .2), "less_than_unrelated_pct": pct(x[:, 1] < x[:, 2])}
    rows = [line("main", x)]
    # ---- 点を分け合う似た線をまとめる（始めの5,000枚） ----
    for z in (3, 2):
        B = [a[k] for a, k in zip(A[:5000], left[z][:5000])]; rows.append(line("merged_%d" % z, gather(B, np.random.default_rng([NO, 4, z]))))
    share = {}      # 点を2つ以上共にする2本と、そうでない2本の、向きの差が10度未満の割合（始めの1,000枚）
    near = np.zeros((2, 2)); i, j = pairs(100)
    for p in P[:1000]:
        m, at = distinct_lines(p, 4); v = p[j[at]] - p[i[at]]; a = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180; c = m.astype(int); c = c @ c.T; q, r = np.triu_indices(len(a), 1)
        d = np.abs(a[q] - a[r]); d = np.minimum(d, 180 - d) < 10; s = c[q, r] >= 2; near += [[(~s).sum(), (d & ~s).sum()], [s.sum(), (d & s).sum()]]
    out["line_pairs"] = {"charts": 1000, "sharing_two_or_more": int(near[1, 0]), "sharing_within_10deg_pct": float(100 * near[1, 1] / near[1, 0]), "other": int(near[0, 0]), "other_within_10deg_pct": float(100 * near[0, 1] / near[0, 0]), "sharing_share_of_pairs_pct": float(100 * near[1, 0] / near[:, 0].sum())}
    # ---- 向きの分け方を変える（同じ線） ----
    for w, st in ((5, 0.), (10, 5.), (20, 0.), (30, 0.)): rows.append(line("bins_%d_from_%g" % (w, st), gather(A, np.random.default_rng([NO, 5, w, int(st)]), w, st)))
    # ---- 正方形の図での、向きごとの出やすさの違いも入れた比べる相手 ----
    pool = np.bincount((np.concatenate(A) // 10).astype(int) % 18, minlength=18); pool = pool / pool.sum(); out["pooled_direction_pct"] = [float(100 * v) for v in pool]
    rows.append(line("against_pooled_directions", gather(A, np.random.default_rng([NO, 6]), share=pool)))
    B = [a[k] for a, k in zip(A[:5000], left[2][:5000])]; pool2 = np.bincount((np.concatenate(B) // 10).astype(int) % 18, minlength=18); rows.append(line("merged_2_against_pooled", gather(B, np.random.default_rng([NO, 7]), share=pool2 / pool2.sum())))
    # ---- 点の数・細長い図 ----
    for n, c in ((50, CHARTS), (70, 5000), (200, 300)): y = gather(angles(random_points(n=n, charts=c))[0], np.random.default_rng([NO, 2, n])); rows.append(line("points_%d" % n, y, 5, five_lines_pct=float(100 * (y[:, 0] >= 5).mean())) if n < 100 else line("points_%d" % n, y))
    y = gather(angles(rect(P[:3000], 4))[0], np.random.default_rng([NO, 3])); rows.append(line("long_4_to_1", y)); out["long_top_is_lengthwise_pct"] = pct((y[:, 3] == 0) | (y[:, 3] == 17))
    for r in rows: r.setdefault("five_lines_pct", "")
    write_csv(RES / "settings.csv", rows)

    # ---- 作り直し5通り ----
    m_rows = []
    for s in REMAKE:
        y = gather(angles(random_points(s, 100))[0], np.random.default_rng([s, 1])); m_rows.append({"seed": s, "lines": float(y[:, 0].mean()), "top_pct": float(100 * y[:, 1].mean()), "unrelated_pct": float(100 * y[:, 2].mean()), "diff_points": float(100 * (y[:, 1] - y[:, 2]).mean()), "twenty_or_more_pct": float(100 * (y[:, 1] >= .2).mean())})
    write_csv(RES / "remake.csv", m_rows); out["remake_range"] = {k: [min(r[k] for r in m_rows), max(r[k] for r in m_rows)] for k in m_rows[0] if k != "seed"}

    # ---- numpy の版との照らし合わせ ----
    keep = C._LIB; C._LIB = False; B = angles(P[:50])[0]; C._LIB = keep; out["plain_check"] = {"charts": 50, "same": all(np.array_equal(a, b) for a, b in zip(A, B))}

    # ---- 図1：1枚目の図の線と向き ----
    p = P[0]; m, at = distinct_lines(p, 4); n = np.bincount((A[0] // 10).astype(int) % 18, minlength=18); top = int(n.argmax()); fig, ax = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1.25]}); f1 = f2 = True
    for b, a in zip(at, A[0]):
        u = p[j[b]] - p[i[b]]; t = int(a // 10) % 18 == top
        ax[0].plot(*(p[i[b]][:, None] + u[:, None] * np.array([-50, 50])), color=INK, lw=1.5 if t else .6, alpha=1 if t else .4, label=("%d〜%d度の線" % (top * 10, top * 10 + 10) if t and f1 else "ほかの線" if not t and f2 else None))
        if t: f1 = False
        else: f2 = False
    ax[0].scatter(*p.T, s=18, color=BLUE, zorder=3, label="点"); ax[0].set_xlim(0, 1000); ax[0].set_ylim(0, 1000); ax[0].set_aspect("equal"); [s.set_visible(True) for s in ax[0].spines.values()]; ax[0].legend(loc="upper center", bbox_to_anchor=(.5, -.07), ncol=3, frameon=False, fontsize=9)
    ax[0].set_title("4点以上が乗る違う線：%d本" % len(at), fontsize=11.5, loc="left"); ax[1].bar(np.arange(18) * 10 + 5, n, 8.6, color=BLUE, label="線の本数"); ax[1].axhline(len(at) / 18, color=INK, ls=":", lw=1, label="均等なら%.2f本" % C.round_half_up(len(at) / 18, 2))
    ax[1].set_xticks(range(0, 181, 20)); ax[1].yaxis.get_major_locator().set_params(integer=True); ax[1].set_ylim(0, n.max() * 1.25); ax[1].set_xlabel("線の向き（度。0と180は横向き）"); ax[1].set_ylabel("線の本数"); ax[1].legend(frameon=False, loc="upper right", ncol=2)
    ax[1].set_title("いちばん多い向きに%d本（%.1f%%。同じ本数の向きが%dつ）" % (n.max(), C.round_half_up(100 * n.max() / n.sum(), 1), (n == n.max()).sum()), fontsize=11.5, loc="left"); fig.suptitle("でたらめな100個の点の図（1枚目。幅は片側1）", fontsize=13); save(fig, "a3548_first_chart.png", SRC, y=-.03)
    write_csv(DATA / "chart1_lines.csv", [{"line": k + 1, "angle": float(a), "points_on_line": int(m[k].sum()), "bin_from": int(a // 10) % 18 * 10} for k, a in enumerate(A[0])])
    out["chart1"] = {"lines": len(at), "top_lines": int(n.max()), "top_bin_from": top * 10, "tied_directions": int((n == n.max()).sum())}

    # ---- 図2：図ごとの散らばり ----
    e = np.arange(0, 52.5, 2.5); a, b = [np.histogram(100 * x[:, k] + 1e-9, e)[0] / len(x) * 100 for k in (1, 2)]; out["over_50_pct_charts"] = int((x[:, 1] >= .5).sum()); fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.bar(e[:-1] + .7, a, 1.1, color=BLUE, label="でたらめな点の図の線"); ax.bar(e[:-1] + 1.8, b, 1.1, color=GRAY, label="向きが互いに関わりなく決まるとき")
    ax.axvline(20, color=INK, ls=":", lw=1, label="2割の境"); ax.set_xlim(0, 50); ax.set_xticks(range(0, 51, 5)); ax.set_xlabel("いちばん多い向きに入る線の割合（%）"); ax.set_ylabel("図の割合（%）"); ax.legend(frameon=False); ax.set_title("いちばん多い向きの割合の散らばり（100個・10,000枚）", loc="left"); save(fig, "a3548_spread.png", SRC)
    write_csv(DATA / "spread.csv", [{"from_pct": float(e[k]), "to_pct": float(e[k + 1]), "random_points_pct_of_charts": float(a[k]), "unrelated_pct_of_charts": float(b[k])} for k in range(20)])

    # ---- 図3：まとめると差が消え、細長い図で広がる ----
    by = {r["setting"]: r for r in rows}; pick = [("main", "4点以上の\n違う線の全部"), ("merged_3", "3点以上を共に\nする線をまとめる"), ("merged_2", "2点以上を共に\nする線をまとめる"), ("long_4_to_1", "4対1の\n細長い図")]; fig, ax = plt.subplots(figsize=(9, 4.9)); z = np.arange(4)
    for o, k in ((-.2, "top_pct"), (.2, "unrelated_pct")):
        v = np.array([by[s][k] for s, _ in pick]); er = [v - [by[s][k + "_low"] for s, _ in pick], np.array([by[s][k + "_high"] for s, _ in pick]) - v]
        if k == "top_pct": ax.bar(z[:3] + o, v[:3], .38, color=BLUE, label="でたらめな点の図（正方形）"); ax.bar(z[3:] + o, v[3:], .38, color=PURPLE, label="でたらめな点の図（4対1）")
        else: ax.bar(z + o, v, .38, color=GRAY, label="向きが互いに関わりなく決まるとき")
        ax.errorbar(z + o, v, er, fmt="none", ecolor=INK, lw=1.2)
        for q, w in zip(z + o, v): ax.text(q, w + .8, "%.1f" % C.round_half_up(w, 1), ha="center", fontsize=10)
    ax.set_xticks(z, [s for _, s in pick]); ax.set_ylim(0, 42); ax.set_ylabel("いちばん多い向きに入る線の割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("似た線をまとめると、多い分は消える（幅は片側1・100個）", loc="left"); save(fig, "a3548_merged.png", SRC)

    (RES / "a3548_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k != "field_check"}, ensure_ascii=False), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
