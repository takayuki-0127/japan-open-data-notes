"""3175 重なる相手を平均5つから10に増やすと、要る組の数は何倍になるか（塗り分けの色の数）"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import (paint, can_paint, neighbors, make_rank, ORDERS, mean_band, ratio_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, BLUE, ORANGE, GREEN, GRAY, INK)

NO = 3175
REMAKE = tuple(FIELD_SEED * 100 + k for k in range(1, 6))          # 場を作り直すときの種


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


JOBS, TABLES = 50, 4000
FEW, MANY = 125, 250                    # 重なる相手の組の数：1つの作業の相手が平均5つ・10


# ---- 重なる相手の表 ----
def works(m, n=JOBS, tables=TABLES, seed=NO):
    """重なる相手の組を m 組、全部の組からでたらめに選ぶ（m が小さい方は、大きい方の頭と同じ）"""
    I = np.stack(np.triu_indices(n, 1), 1); g = np.random.default_rng([seed, n]); return [neighbors(I[g.permutation(len(I))[:m]], n) for _ in range(tables)]


def works_near(m, n=JOBS, tables=TABLES, seed=NO):
    """確かめ：作業を正方形の中のでたらめな場所に置き、近い順に m 組を重なる相手にする"""
    I = np.stack(np.triu_indices(n, 1), 1); P = np.random.default_rng([seed, n, 2]).random((tables, n, 2)); d = ((P[:, I[:, 0]] - P[:, I[:, 1]]) ** 2).sum(2)
    return [neighbors(I[np.argsort(x, kind="stable")[:m]], n) for x in d]


def groups(G, R, o="last"):
    """表ごとの組の数"""
    return np.array([max(paint(nb, ORDERS[o](nb, r))) for nb, r in zip(G, R)])


def full_group(nb):
    """全部の組が重なり合う作業の集まりの、いちばん大きい数。組の数はこれより少なくできない"""
    S = [set(x) for x in nb]

    def go(size, left):
        best = size
        while left and size + len(left) > best:
            i = max(left, key=lambda v: len(S[v] & left)); left = left - {i}; best = max(best, go(size + 1, left & S[i]))
        return best
    return go(0, set(range(len(nb))))


def pieces(nb):
    """重なりでつながった固まりごとに分ける（固まりどうしは重ならないので、別々に調べてよい）"""
    left = set(range(len(nb))); out = []
    while left:
        go = [left.pop()]; got = set(go)
        while go:
            for j in nb[go.pop()]:
                if j not in got: got.add(j); go.append(j)
        left -= got; new = {v: i for i, v in enumerate(sorted(got))}; out.append([[new[j] for j in nb[v]] for v in sorted(got)])
    return out


def really(G):
    """本当に要る組の数。固まりごとに、全部が重なり合う集まりの大きさから始めて、分けられるかを全部つぶして確かめる"""
    z = []
    for nb in G:
        k = 1
        for q in pieces(nb):
            k = max(k, full_group(q))
            while not can_paint(q, k): k += 1
        z.append(k)
    return np.array(z)


def pair(a, b):
    """相手が少ない表・多い表の組の数と、何倍か"""
    return {"tables": len(a), "few": band(a), "many": band(b), "times": list(ratio_band(b, a)), "twice_or_more": pct(b >= 2 * a)}


def shares(u):
    return {str(k): pct(u == k) for k in range(int(u.min()), int(u.max()) + 1)}


def main():
    out = {"field_check": check_field()}; R = make_rank(JOBS, TABLES, NO); A, B = works(FEW), works(MANY)
    a, b = groups(A, R), groups(B, R); out["main"] = {**pair(a, b), "few_share": shares(a), "many_share": shares(b)}
    out["orders"] = {o: pair(groups(A, R, o), groups(B, R, o)) for o in ("random", "many")}
    za, zb = really(A[:300]), really(B[:300]); out["really_needed"] = {**pair(za, zb), "few_share": shares(za), "many_share": shares(zb), "same_300_painted": pair(a[:300], b[:300])}
    out["by_partners"] = {str(m // 25): band(a if m == FEW else b if m == MANY else groups(works(m), R)) for m in (50, FEW, MANY, 375, 500, 750)}
    out["by_partners_times"] = {f"{x}to{2 * x}": out["by_partners"][str(2 * x)][0] / out["by_partners"][str(x)][0] for x in (5, 10, 15)}
    out["jobs"] = {}
    for n in (30, 100, 200):
        q = make_rank(n, 1000, NO); out["jobs"][str(n)] = pair(*(groups(works(n * d // 2, n, 1000), q) for d in (5, 10)))
    N, M = works_near(FEW), works_near(MANY); out["near"] = {**pair(groups(N, R), groups(M, R)), "really_300": pair(really(N[:300]), really(M[:300]))}
    block = lambda k: neighbors([(i, j) for i in range(66) for j in range(i + 1, 66) if i // k == j // k], 66)          # 作りどおりの例：k個ずつの固まりの中だけ全部重なる
    side = lambda d: neighbors([(i, 25 + (i + s) % 25) for i in range(25) for s in range(d)], 50)                       # 作りどおりの例：2つの側に分かれ、相手はもう片方の側だけ
    out["by_construction"] = {"blocks_6_and_11": [int(really([block(k)])[0]) for k in (6, 11)], "two_sides_5_and_10": [int(really([side(d)])[0]) for d in (5, 10)]}
    out["remake"] = []
    for s in REMAKE:
        q = make_rank(JOBS, TABLES, s); e = pair(groups(works(FEW, seed=s), q), groups(works(MANY, seed=s), q)); out["remake"].append({"seed": s, **{k: e[k][0] for k in ("few", "many", "times")}})
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in ("few", "many", "times")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("50個・後回しの順（主）", out["main"]), ("50個・でたらめな順", out["orders"]["random"]), ("50個・隣の多い順", out["orders"]["many"]), ("50個・本当に要る数（初めの300個）", out["really_needed"]), ("50個・後回しの順（同じ300個）", out["really_needed"]["same_300_painted"])]
    cases += [(f"{n}個・後回しの順", v) for n, v in out["jobs"].items()] + [("50個・近い作業どうしが重なる", out["near"]), ("50個・近い作業どうし・本当に要る数（初めの300個）", out["near"]["really_300"])]
    write_csv(RES / "cases.csv", [{"case": n, "tables": v["tables"], **{x: y for q in ("few", "many", "times") for x, y in flat(q, v[q]).items()}} for n, v in cases])
    write_csv(RES / "by_partners.csv", [{"partners": int(k), **flat("groups", v)} for k, v in out["by_partners"].items()])
    write_csv(DATA / "groups_by_table.csv", [{"table": i + 1, "partners5": int(x), "partners10": int(y)} for i, (x, y) in enumerate(zip(a, b))])
    kind = [Patch(facecolor="white", edgecolor=INK, label="重なる相手が平均5つ"), Patch(facecolor="white", edgecolor=INK, hatch="////", label="平均10")]

    # ---- 図1：組の数（塗る順ごと・本当に要る数） ----
    S = [("後回しの順\n（主）", out["main"], BLUE), ("でたらめな順", out["orders"]["random"], ORANGE), ("隣の多い順", out["orders"]["many"], GREEN), ("本当に要る数\n（初めの300個）", out["really_needed"], GRAY), ("近い作業どうしが\n重なる（後回しの順）", out["near"], BLUE)]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for x, (n, v, c) in enumerate(S):
        for d, q, h in ((-.2, "few", None), (.2, "many", "////")):
            ax.bar(x + d, v[q][0], width=.38, color=c, edgecolor=INK, lw=.8, hatch=h); whisker(ax, x + d, v[q]); ax.text(x + d, v[q][2] + .12, show(v[q][0]), ha="center", fontsize=10)
        ax.plot([x - .4, x + .4], [2 * v["few"][0]] * 2, color=INK, lw=1.5, ls=(0, (2, 2)))
    ax.set_xticks(range(len(S))); ax.set_xticklabels([f"{n}" + ("" if "\n" in n else "\n") + f"\n{show(v['times'][0])}倍" for n, v, _ in S]); ax.set_ylim(0, 14.5); ax.set_ylabel("組の数の平均")
    ax.legend(handles=kind + [Line2D([], [], color=INK, lw=1.5, ls=(0, (2, 2)), label="平均5つの組の数のちょうど2倍")], frameon=False, fontsize=10, loc="upper right", ncol=3)
    ax.set_title("重なる相手を倍にしたとき、組の数は何倍になるか"); save(fig, f"a{NO}_five_to_ten.png", "出典：作成者が置いた架空の表（乱数の種 3175）。作業50個、表4,000個。細い縦線は95%の幅", y=-.03)

    # ---- 図2：相手の数を増やしていく ----
    fig, ax = plt.subplots(figsize=(8.6, 5)); D = [int(k) for k in out["by_partners"]]; V = np.array(list(out["by_partners"].values()))
    ax.plot(D, V[:, 0], "o-", color=BLUE, lw=2, label="後回しの順で組を作った数"); k5 = out["by_partners"]["5"][0]
    ax.plot([0, 20], [0, 4 * k5], color=INK, lw=1.3, ls=(0, (2, 2)), label="平均5つのときの数から、相手の数に比例して増えるとしたら")
    for d, v in zip(D, V[:, 0]): ax.annotate(show(v), (d, v), xytext=(-10, 9) if d == 2 else (6, -14), textcoords="offset points", fontsize=10)
    ax.set_xlim(0, 32); ax.set_ylim(0, 19); ax.set_xticks([0] + D); ax.set_xlabel("1つの作業と重なる相手の数の平均"); ax.set_ylabel("組の数の平均"); ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("重なる相手を増やすと、組の数はゆるやかに増える"); save(fig, f"a{NO}_by_partners.png", "出典：作成者が置いた架空の表（乱数の種 3175）。作業50個、表4,000個", y=-.03)

    # ---- 図3：表ごとの組の数の分かれ方 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.2), sharex=True)
    for ax, q, h, t in zip(axes, ("few_share", "many_share"), (None, "////"), ("重なる相手が平均5つ", "平均10")):
        for (s, c, d) in ((out["main"][q], BLUE, -.2), (out["really_needed"][q], GRAY, .2)):
            for k, v in s.items(): ax.bar(int(k) + d, v[0], width=.38, color=c, edgecolor=INK, lw=.8, hatch=h); whisker(ax, int(k) + d, v); ax.text(int(k) + d, v[2] + 2.5, show(v[0], 1), ha="center", fontsize=9)
        ax.set_ylim(0, 118); ax.set_ylabel("表の割合（%）"); ax.set_title(t, fontsize=12)
    axes[1].set_xticks(range(3, 10)); axes[1].set_xlabel("組の数"); axes[0].legend(handles=[Patch(color=BLUE, label="後回しの順（4,000個）"), Patch(color=GRAY, label="本当に要る数（初めの300個）")], frameon=False, fontsize=10, loc="upper right")
    fig.tight_layout(); save(fig, f"a{NO}_share.png", "出典：作成者が置いた架空の表（乱数の種 3175）。作業50個。細い縦線は95%の幅")


if __name__ == "__main__":
    main()
