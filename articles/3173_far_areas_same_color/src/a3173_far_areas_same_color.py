"""3173 離れた2つの区画を同じ色にする決まりを3組足すと、使う色の数が増える図は何%か（塗り分けの色の数）"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_field, paint, can_paint, neighbors, ORDERS, mean_band, ratio_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, BLUE, ORANGE, GREEN, GRAY, INK)

NO = 3173
KINDS = (("空き地2割", "blank", dict(kind="blank")), ("形のそろった区画", "even", dict(kind="even")), ("短い境は隣としない", "short", dict(shortest=0.02)))
JP = {"random": "でたらめな順", "many": "隣の多い順", "last": "後回しの順"}
COL = {"random": ORANGE, "many": GREEN, "last": BLUE}
REMAKE = tuple(FIELD_SEED * 100 + k for k in range(1, 6))          # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空の図（乱数の種 {FIELD_SEED}、組の選び方の種 {NO}）。"
PALE = {1: "#f6d9a8", 2: "#cfe3c4", 3: "#d9d2ea", 4: "#f3c9cf", 5: "#c5e4ea", 6: "#e3dccb", 7: "#ffffff"}      # 図の例の中の色番号の淡い色


def show(v, nd=2):
    """図の数字（四捨五入）"""
    s = f"{round_half_up(v, nd):.{nd}f}"; return s.rstrip("0").rstrip(".") if nd == 3 else s


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def pct(v):
    """あてはまる割合（%）と幅。幅の端は0と100で止める"""
    m, a, b = mean_band(100.0 * np.asarray(v)); return [m, max(a, 0.0), min(b, 100.0)]


def span(v):
    """作り直した値の［いちばん小さい, いちばん大きい］"""
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def whisker(ax, x, b, horizontal=False):
    """幅を細い線で書く"""
    ax.plot(*((b[1:], [x, x]) if horizontal else ([x, x], b[1:])), color=INK, lw=1.4)


def cell(P, i):
    """区画 i の形：正方形を、ほかの点との真ん中の線で切っていった残り"""
    q = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    for j in range(len(P)):
        if j != i:
            v = P[j] - P[i]; q = cut(q, v, v @ (P[i] + P[j]) / 2)
    return np.array(q)


def cut(q, v, t):
    """形 q のうち、v との内積が t 以下の側"""
    out = []
    for a, b in zip(q, q[1:] + q[:1]):
        da, db = t - v @ np.array(a), t - v @ np.array(b)
        if da >= 0: out.append(a)
        if (da > 0 > db) or (da < 0 < db):
            s = da / (da - db); out.append((a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])))
    return out


def middle(q):
    """形の重心"""
    x, y = np.asarray(q).T; x2, y2 = np.roll(x, -1), np.roll(y, -1); w = x * y2 - x2 * y; s = w.sum() * 3
    return ((x + x2) * w).sum() / s, ((y + y2) * w).sum() / s


def used(nb, rank, o):
    """順 o で塗ったときに使う色の数"""
    return max(paint(nb, ORDERS[o](nb, rank)))


# ---- 離れた2つの区画を同じ色にする ----
def tie_pairs(nb, g, k=3, near=False):
    """隣でも、共通の隣を持つ区画でもない2区画を、でたらめに k 組選ぶ（どの区画も1回だけ）。near=True なら隣でなければよい"""
    n = len(nb); out = []; taken = set()
    while len(out) < k:
        a, b = g.integers(0, n, 2).tolist()
        if a == b or a in taken or b in taken or b in nb[a] or (not near and set(nb[a]) & set(nb[b])): continue
        out.append((a, b)); taken |= {a, b}
    return out


def merged(nb, rank, pairs):
    """組の後の区画を前の区画に合わせた、隣の一覧と順の番号（合わせた区画の番号は前の区画のもの）"""
    n = len(nb); to = list(range(n))
    for a, b in pairs: to[b] = a
    keep = [i for i in range(n) if to[i] == i]; new = {v: i for i, v in enumerate(keep)}
    E = {tuple(sorted((new[to[i]], new[to[j]]))) for i in range(n) for j in nb[i]}; r = np.asarray(rank)[keep]
    return neighbors(sorted(E), len(keep)), np.argsort(np.argsort(r))


def spread(c, n, pairs):
    """合わせた区画の色を、もとの n 区画の色に戻す"""
    to = {b: a for a, b in pairs}; keep = [i for i in range(n) if i not in to]; q = dict(zip(keep, c))
    return [q[to.get(i, i)] for i in range(n)]


def tie_all(F, k=3, seed=NO, near=False):
    """全部の図で組を選び、合わせた図を返す"""
    g = np.random.default_rng([seed, k, int(near)]); T = [tie_pairs(nb, g, k, near) for nb in F["nb"]]
    return T, [merged(nb, r, t) for nb, r, t in zip(F["nb"], F["rank"], T)]


def compare(F, G, o="last", need=True):
    """組を足す前と後の、使う色の数。need なら、4色で塗れない図も数える（4色で塗れた図は調べるまでもない）"""
    a = np.array([used(nb, r, o) for nb, r in zip(F["nb"], F["rank"])]); b = np.array([used(nb, r, o) for nb, r in G])
    s = {"maps": len(a), "neighbors_mean": float(np.mean([2 * len(e) / F["n"] for e in F["E"]])), "increased": pct(b > a), "decreased": pct(b < a), "mean_before": band(a), "mean_after": band(b), "gap": band(b - a),
         "moves": {f"{x}to{y}": int(((a == x) & (b == y)).sum()) for x in np.unique(a) for y in np.unique(b) if ((a == x) & (b == y)).any()}}
    if need:
        z = np.array([u > 4 and not can_paint(nb, 4) for u, (nb, _) in zip(b, G)]); up = b > a
        s.update({"need5": pct(z), "need5_maps": int(z.sum()), "need5_can_be_5": bool((b[z] == 5).all()), "need5_not_increased": int((z & ~up).sum()),
                  "need5_in_increased": [max(100 * x, 0.0) for x in ratio_band(z & up, up)]}); return s, a, b, z
    return s, a, b, None


def draw_map(ax, P, c, pairs):
    """区画を淡い色で塗り、色の番号を書く。同じ色にする2区画は太い縁と同じ字"""
    name = {i: ch for ch, t in zip("ABC", pairs) for i in t}
    for i, k in enumerate(c):
        q = cell(P, i); w = i in name; ax.add_patch(plt.Polygon(q, facecolor=PALE[int(k)], edgecolor=INK, lw=2.8 if w else .7, zorder=3 if w else 2))
        ax.text(*middle(q), f"{name[i]}:{k}" if w else str(k), ha="center", va="center", fontsize=9 if w else 8, fontweight="bold" if w else "normal", color=INK, zorder=4)
    ax.set_xlim(-.006, 1.006); ax.set_ylim(-.006, 1.006); ax.set_aspect("equal"); ax.axis("off")


def main():
    out = {"field_check": check_field()}; F = make_field(); T, G = tie_all(F)
    out["main"], a, b, z = compare(F, G); ORD = {o: compare(F, G, o, False)[0] for o in ("random", "many")}; out["orders"] = ORD
    out["by_pairs"] = {str(k): out["main"] if k == 3 else compare(F, tie_all(F, k)[1])[0] for k in (1, 2, 3, 5, 8)}
    out["near_allowed"] = compare(F, tie_all(F, near=True)[1])[0]
    H = make_field(200); out["areas200"] = compare(H, tie_all(H)[1], need=False)[0]; del H
    out["kinds"] = {}
    for _, k, kw in KINDS:
        H = make_field(**kw); out["kinds"][k] = compare(H, tie_all(H)[1])[0]
    out["remake"] = []
    for s in REMAKE:
        H = make_field(seed=s); e = compare(H, tie_all(H, seed=s)[1])[0]
        out["remake"].append({"seed": s, **{q: e[q][0] for q in ("increased", "decreased", "need5", "need5_in_increased", "mean_before", "mean_after")}})
    out["remake_range"] = {q: span([e[q] for e in out["remake"]]) for q in out["remake"][0] if q != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("50区画・3組・後回しの順（主）", out["main"], BLUE)] + [(f"{k}組", out["by_pairs"][str(k)], BLUE) for k in (1, 2, 5, 8)]
    cases += [("共通の隣があってもよい", out["near_allowed"], BLUE), ("でたらめな順", ORD["random"], ORANGE), ("隣の多い順", ORD["many"], GREEN), ("200区画", out["areas200"], BLUE)] + [(n, out["kinds"][k], BLUE) for n, k, _ in KINDS]
    write_csv(RES / "cases.csv", [{"case": n, "maps": v["maps"], "neighbors_mean": v["neighbors_mean"], **{x: y for q in ("increased", "decreased", "mean_before", "mean_after") for x, y in flat(q, v[q]).items()},
              **(flat("need5", v["need5"]) if "need5" in v else {"need5": "", "need5_lo": "", "need5_hi": ""})} for n, v, _ in cases])
    write_csv(DATA / "colors_by_map.csv", [{"map": i + 1, "before": int(a[i]), "after_3_pairs": int(b[i]), "five_really_needed": int(z[i])} for i in range(len(a))])

    # ---- 図1：使う色は増えたのに、4色の塗り方がある例 ----
    size = lambda i: min(np.ptp(cell(F["P"][i], x), axis=0).min() for t in T[i] for x in t)         # 組の区画が見やすい図を選ぶ
    i = max(np.nonzero((a == 4) & (b == 5) & ~z)[0][:60].tolist(), key=size); nb, r = G[i]; g = np.random.default_rng([NO, 99])
    c5 = paint(nb, ORDERS["last"](nb, r)); c4 = c5
    while max(c4) > 4: c4 = paint(nb, ORDERS["last"](nb, g.permutation(r)))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.9)); p0 = paint(F["nb"][i], ORDERS["last"](F["nb"][i], F["rank"][i]))
    for ax, c, t in zip(axes, (p0, spread(c5, 50, T[i]), spread(c4, 50, T[i])), ("決まりを足す前：4色", "3組を足して後回しの順：5色", "同じ3組でも、4色の塗り方がある")):
        draw_map(ax, F["P"][i], c, T[i]); ax.set_title(t)
    fig.subplots_adjust(left=.01, right=.99, wspace=.04, bottom=.08, top=.88); fig.suptitle("使う色が増えても、5色が本当に要るとは限らない例", y=.99, fontsize=13)
    fig.legend(handles=[Patch(facecolor=PALE[k], edgecolor=INK, label=f"{k}番の色") for k in range(1, 6)] + [Patch(facecolor="white", edgecolor=INK, lw=2.8, label="太い縁：同じ字の2区画を同じ色にする")], frameon=False, fontsize=10, loc="lower center", ncol=6, bbox_to_anchor=(.5, .015))
    save(fig, f"a{NO}_map_example.png", SRC + f"数字は色の番号。{i + 1}枚目の図。右は、同点の決め方を引き直して見つけた塗り方", y=-.03)

    # ---- 図2：組の数ごとの、使う色が増えた図と、本当に5色が要る図 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    for x, k in enumerate((1, 2, 3, 5, 8)):
        for d, q, c in ((-.2, "increased", BLUE), (.2, "need5", GRAY)):
            v = out["by_pairs"][str(k)][q]; ax.bar(x + d, v[0], width=.38, color=c); whisker(ax, x + d, v); ax.text(x + d, v[2] + 1.5, show(v[0], 3) + "%", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{k}組" for k in (1, 2, 3, 5, 8)]); ax.set_ylim(0, 100); ax.set_xlabel("同じ色にする2区画の組の数"); ax.set_ylabel("図の割合（%）")
    ax.legend(handles=[Patch(color=BLUE, label="後回しの順で、使う色が増えた図"), Patch(color=GRAY, label="本当に5色以上が要る図")], frameon=False, fontsize=10, loc="upper left")
    ax.set_title("使う色が増えた図と、本当に5色以上が要る図"); save(fig, f"a{NO}_used_vs_needed.png", SRC + "50区画の図4,000枚。細い縦線は95%の幅", y=-.03)

    # ---- 図3：置き方を変える ----
    rows = [("でたらめな点（主）", out["main"]), *((n, out["kinds"][k]) for n, k, _ in KINDS), ("共通の隣があってもよい", out["near_allowed"]), ("200区画", out["areas200"])]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for y, (n, v) in zip(range(len(rows))[::-1], rows):
        for d, q, c in ((.2, "increased", BLUE), (-.2, "need5", GRAY)):
            if q in v: ax.barh(y + d, v[q][0], height=.38, color=c); whisker(ax, y + d, v[q], True); ax.text(v[q][2] + .6, y + d, show(v[q][0], 3) + "%", va="center", fontsize=9.5)
            else: ax.text(.6, y + d, "（調べていない）", va="center", fontsize=9)
    ax.set_yticks(range(len(rows))[::-1]); ax.set_yticklabels([f"{n}\n隣の平均{show(v['neighbors_mean'])}" for n, v in rows]); ax.set_xlim(0, 44); ax.set_ylim(-.62, len(rows) - .4); ax.set_xlabel("図の割合（%）")
    ax.legend(handles=[Patch(color=BLUE, label="後回しの順で、使う色が増えた図"), Patch(color=GRAY, label="本当に5色が要る図")], frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=2)
    ax.set_title("図の置き方を変えると、使う色が増える割合は大きく動く"); save(fig, f"a{NO}_other_maps.png", SRC + "どれも3組。200区画は1,000枚、ほかは4,000枚。細い横線は95%の幅", y=-.06)


if __name__ == "__main__":
    main()
