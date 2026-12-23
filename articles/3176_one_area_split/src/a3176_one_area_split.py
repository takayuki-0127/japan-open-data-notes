"""3176 塗り終わった図の1区画を2つに分けたとき、新しい区画だけ塗って済む図は何%か（塗り分けの色の数）"""
import json
from itertools import permutations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import (make_field, paint, neighbors, ORDERS, mean_band, q_inv, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, BLUE, ORANGE, GREEN, INK)

NO = 3176
KINDS = (("空き地2割", "blank", dict(kind="blank")), ("形のそろった区画", "even", dict(kind="even")), ("短い境は隣としない", "short", dict(shortest=0.02)))
JP = {"random": "でたらめな順", "many": "隣の多い順", "last": "後回しの順"}
COL = {"random": ORANGE, "many": GREEN, "last": BLUE}
REMAKE = tuple(FIELD_SEED * 100 + k for k in range(1, 6))          # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空の図（乱数の種 {FIELD_SEED}、分ける区画の種 {NO}）。"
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


# ---- 1区画を2つに分ける ----
def split(E, S, P, i, turn):
    """区画 i を、点を通る向き turn（0〜πの角）のまっすぐな線で2つに分ける。片方は i のまま、もう片方は新しい番号 n。
    境が線をまたぐ隣は、どちらの区画とも隣になる"""
    n = len(P); d = np.array([-np.sin(turn), np.cos(turn)]); out = [(i, n)]
    for (a, b), s in zip(E.tolist(), S):
        if i not in (a, b): out.append((a, b)); continue
        j = a + b - i; v = (s.reshape(2, 2) - P[i]) @ d
        if (v > 0).any(): out.append((min(i, j), max(i, j)))
        if (v < 0).any(): out.append((j, n))
    return neighbors(out, n + 1)


def best_names(a, b):
    """b の色の名前を付けかえて、a と合う区画をいちばん多くする付けかえ（b の色 → a の色）"""
    a, b = np.asarray(a), np.asarray(b); k = max(a.max(), b.max()); T = np.zeros((k, k), int); np.add.at(T, (b - 1, a - 1), 1); r = np.arange(k)
    p = max(permutations(range(k)), key=lambda p: int(T[r, list(p)].sum())); return np.array(p) + 1


def one_map(F, q, u, o):
    """q 枚目を順 o で塗り、1区画を分けて、新しい区画だけ塗る場合と全部を塗り直す場合を比べる"""
    n = F["n"]; nb, r = F["nb"][q], F["rank"][q]; c = paint(nb, ORDERS[o](nb, r)); i = int(u[0] * n)
    G = split(F["E"][q], F["S"][q], F["P"][q][:n], i, np.pi * u[1]); new = i if u[2] < .5 else n; old = c + [c[i]]; top = max(c)
    free = lambda x: len({old[j] for j in G[x]}) < top; e = paint(G, ORDERS[o](G, np.append(r, n)))
    keep = [j for j in range(n + 1) if j != new]; x, y = np.array([old[j] for j in keep]), np.array([e[j] for j in keep]); names = best_names(x, y)
    return {"ok": free(new), "ok_either": free(i) or free(n), "changed": int((names[y - 1] != x).sum()), "changed_raw": int((y != x).sum()), "nbrs": len(G[new]), "more": max(e) - top}, (i, new, old, e, names, keep, x, y)


def count(F, o="last", seed=NO):
    n, M = F["n"], len(F["nb"]); U = np.random.default_rng([seed, n]).random((M, 3)); R = [one_map(F, q, U[q], o)[0] for q in range(M)]
    V = {k: np.array([x[k] for x in R]) for k in R[0]}; h = 100 * V["changed"] / n
    s = {"maps": M, "neighbors_mean": float(np.mean([2 * len(e) / n for e in F["E"]])), "only_new": pct(V["ok"]), "either_side": pct(V["ok_either"]), "changed": band(h), "changed_without_renaming": band(100 * V["changed_raw"] / n),
         "none_changed": pct(V["changed"] == 0), "changed_median": float(q_inv(h, .5)), "changed_p90": float(q_inv(h, .9)), "new_neighbors_mean": float(V["nbrs"].mean()), "repaint_more_colors": pct(V["more"] > 0), "repaint_fewer_colors": pct(V["more"] < 0)}
    return s, V, U


def draw_split(ax, F, q, u, i, new, color, mark=()):
    """分けた後の図。新しい区画は太い縁、mark の区画には黒い丸"""
    P = F["P"][q]; n = F["n"]; d = np.array([-np.sin(np.pi * u[1]), np.cos(np.pi * u[1])]); t = d @ P[i]
    for j in range(n + 1):
        q0 = [tuple(x) for x in cell(P, i if j == n else j)]
        if j == i: q0 = cut(q0, -d, -t)
        if j == n: q0 = cut(q0, d, t)
        ax.add_patch(plt.Polygon(q0, facecolor=PALE[int(color[j])] if color[j] else "white", edgecolor=INK, lw=3 if j == new else .7, zorder=3 if j == new else 2)); x, y = middle(q0)
        ax.text(x, y, str(int(color[j])) if color[j] else "？", ha="center", va="center", fontsize=8.5, color=INK, zorder=5)
        if j in mark: ax.plot(x, y - .028, "o", color=INK, ms=4, zorder=5)
    ax.set_xlim(-.006, 1.006); ax.set_ylim(-.006, 1.006); ax.set_aspect("equal"); ax.axis("off")


def main():
    out = {"field_check": check_field()}; F = make_field(); out["main"], V, U = count(F)
    out["by_new_neighbors"] = {t: {"maps": int(w.sum()), "only_new": pct(V["ok"][w])} for t, w in (("3以下", V["nbrs"] <= 3), ("4", V["nbrs"] == 4), ("5", V["nbrs"] == 5), ("6以上", V["nbrs"] >= 6))}
    out["orders"] = {o: count(F, o)[0] for o in ("random", "many")}; out["sizes"] = {str(n): count(make_field(n))[0] for n in (20, 200)}
    out["kinds"] = {k: count(make_field(**kw))[0] for _, k, kw in KINDS}; out["remake"] = []
    for s in REMAKE:
        e = count(make_field(seed=s), seed=s)[0]; out["remake"].append({"seed": s, **{k: e[k][0] for k in ("only_new", "either_side", "changed", "changed_without_renaming")}})
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in out["remake"][0] if k != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("50区画・後回しの順（主）", out["main"], BLUE), ("でたらめな順", out["orders"]["random"], ORANGE), ("隣の多い順", out["orders"]["many"], GREEN), ("20区画", out["sizes"]["20"], BLUE), ("200区画", out["sizes"]["200"], BLUE)] + [(n, out["kinds"][k], BLUE) for n, k, _ in KINDS]
    write_csv(RES / "cases.csv", [{"case": n, "maps": v["maps"], "neighbors_mean": v["neighbors_mean"], **{x: y for q in ("only_new", "either_side", "changed", "changed_without_renaming") for x, y in flat(q, v[q]).items()}} for n, v, _ in cases])
    write_csv(DATA / "split_by_map.csv", [{"map": i + 1, "new_area_neighbors": int(V["nbrs"][i]), "only_new_is_enough": int(V["ok"][i]), "changed_areas": int(V["changed"][i]), "changed_areas_without_renaming": int(V["changed_raw"][i])} for i in range(len(V["ok"]))])

    # ---- 図1：分けて、塗り直した例 ----
    def view(q):
        i = int(U[q][0] * 50); return np.ptp(cell(F["P"][q], i), axis=0).min()                     # 分ける区画が見やすい図を選ぶ
    q = max(np.nonzero(~V["ok"] & (V["changed"] == 11) & (V["more"] == 0))[0][:60].tolist(), key=view); _, (i, new, old, e, names, keep, x, y) = one_map(F, q, U[q], "last"); top = max(old)
    left = list(old); left[new] = 0; right = [names[k - 1] for k in e]; mark = {j for j, a, b in zip(keep, x, y) if names[b - 1] != a}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 6.5)); draw_split(axes[0], F, q, U[q], i, new, left); draw_split(axes[1], F, q, U[q], i, new, right, mark)
    axes[0].set_title(f"1区画を2つに分けた直後：新しい区画は{top}色のどれでも塗れない", fontsize=11.5); axes[1].set_title(f"全部を塗り直す：50区画のうち{len(mark)}区画の色が変わった", fontsize=11.5)
    fig.subplots_adjust(left=.01, right=.99, wspace=.05, bottom=.09, top=.93)
    fig.legend(handles=[Patch(facecolor=PALE[k], edgecolor=INK, label=f"{k}番の色") for k in range(1, top + 1)] + [Patch(facecolor="white", edgecolor=INK, lw=3, label="新しい区画"), Line2D([], [], marker="o", color=INK, ls="", ms=4, label="色が変わった区画")], frameon=False, fontsize=10, loc="lower center", ncol=7, bbox_to_anchor=(.5, .025))
    save(fig, f"a{NO}_map_example.png", SRC + f"{q + 1}枚目の図。右は、変わる区画がいちばん少なくなるように色の名前を付けかえてある", y=-.03)

    # ---- 図2・図3：済む割合と、変わる割合 ----
    for key, name, title, lab, xm in (("only_new", "only_new_area", "元の色のまま、新しい区画だけ塗って済む図", "図の割合（%）", 112), ("changed", "changed_share", "全部を塗り直したとき、色が変わる区画", "色が変わった区画の割合の平均（%）", 29)):
        fig, ax = plt.subplots(figsize=(9.2, 5.4))
        for yy, (n, v, c) in zip(range(len(cases))[::-1], cases): ax.barh(yy, v[key][0], height=.62, color=c); whisker(ax, yy, v[key], True); ax.text(v[key][2] + xm / 100, yy, show(v[key][0]) + "%", va="center", fontsize=10)
        ax.set_yticks(range(len(cases))[::-1]); ax.set_yticklabels([n for n, _, _ in cases]); ax.set_xlim(0, xm); ax.set_xlabel(lab); ax.set_title(title)
        ax.legend(handles=[Patch(color=COL[o], label=JP[o] + "で塗った図") for o in ("last", "random", "many")], frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=3)
        save(fig, f"a{NO}_{name}.png", SRC + "順の名前がない行は、後回しの順。200区画は1,000枚、ほかは4,000枚。細い横線は95%の幅", y=-.07)

    # ---- 図4：図ごとの散らばり ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); h = 2 * V["changed"]; g = np.array([(h == 0).mean()] + [((h > k) & (h <= k + 10)).mean() for k in range(0, int(h.max()), 10)]) * 100
    ax.bar(range(len(g)), g, width=.7, color=BLUE)
    for k, v in enumerate(g): ax.text(k, v + .6, show(v, 1) + "%", ha="center", fontsize=10)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(["0%"] + [f"{k}%超\n〜{k + 10}%" for k in range(0, int(h.max()), 10)]); ax.set_ylim(0, max(g) * 1.18); ax.set_xlabel("塗り直しで色が変わった区画の割合"); ax.set_ylabel("図の割合（%）")
    ax.legend(handles=[Patch(color=BLUE, label="後回しの順で塗った図")], frameon=False, fontsize=10, loc="upper right"); ax.set_title("塗り直しで色が変わる割合は、図ごとに大きく散らばる"); save(fig, f"a{NO}_changed_spread.png", SRC + "50区画の図4,000枚", y=-.03)


if __name__ == "__main__":
    main()
