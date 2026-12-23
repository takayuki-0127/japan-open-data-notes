"""3510 種が64から200に増えると、照らす引き方と枝分かれとで、当たりはどちらが多く下がるのか（図鑑の引き方）

64種と200種の場を同じ種の乱数で作り、照らす引き方の下がりと枝分かれの下がりを表ごとに出して、その差を数える。この場面で足す乱数はない
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, answers, gaps, nearest, branch, band, field_check, rounded, round_half_up, save, FIELD_EXPECTED,
                    FIELD_SEED, TABLES, ASKS, ITEMS, DATA, RES, BLUE, ORANGE, INK)


NO = 3510
SRC = "出典：作成者が置いた架空のデータ（記事3510）。"
COUNTS = (8, 10, 12, 14, 16, 20, 24)
REMAKE = (350101, 350102, 350103, 350104, 350105)      # 場を作り直すときの種


def r4(v):
    """小数4桁（四捨五入）。入れ子のまま直す"""
    if isinstance(v, dict):
        return {str(k): r4(i) for k, i in v.items()}
    if isinstance(v, (list, tuple)):
        return [r4(i) for i in v]
    return round_half_up(v, 4) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def diff(a, b):
    """同じ回どうしの差を表ごとに平均した［値, 幅の下, 幅の上］"""
    return band(np.asarray(a, float) - np.asarray(b, float))


def low_high(rows, *keys):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    v = []
    for r in rows:
        for k in keys:
            r = r[k]
        v.append(r[0] if isinstance(r, (list, tuple)) else r)
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(str(r4(r[k])) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3501）と照らす"""
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def bar(ax, x, m, width=.4, dy=1.2, nd=2, fs=9.5, **kw):
    """棒と、95%の幅の細い線と、上の数字"""
    ax.bar(x, m[0], width=width, **kw); ax.plot([x, x], m[1:], color=INK, lw=1.1)
    ax.text(x, m[2] + dy, num(m[0], nd), ha="center", fontsize=fs)


def formula(rate):
    """枝分かれで当たる割合（式）：64種は6問、200種は56種が7問・144種が8問を全部正しく答える割合"""
    q = 1 - rate
    return {"64": 100 * q ** 6, "200": 100 * (56 * q ** 7 + 144 * q ** 8) / 200}


def per_table(F, rate, items):
    """表1枚ごとの当たる割合（%）：引き方と種の数ごと"""
    m = {}
    for n, f in F.items():
        a = answers(f, rate); m["match", n] = (nearest(gaps(f["table"], a, items), f["pick"]) == f["who"]).mean(1) * 100
        m["tree", n] = (branch(f["table"], f["depth"], a) == f["who"]).mean(1) * 100
    return m


def summary(m):
    b = lambda v: band(v[:, None], 1.); dm, dt = m["match", 64] - m["match", 200], m["tree", 64] - m["tree", 200]
    mean = {k: float(v.mean()) for k, v in m.items()}
    return {"match_64": b(m["match", 64]), "match_200": b(m["match", 200]), "tree_64": b(m["tree", 64]), "tree_200": b(m["tree", 200]),
            "down_match": b(dm), "down_tree": b(dt), "down_match_minus_tree": b(dm - dt),
            "match_minus_tree_64": b(m["match", 64] - m["tree", 64]), "match_minus_tree_200": b(m["match", 200] - m["tree", 200]),
            "kept_match_pct": 100 * mean["match", 200] / mean["match", 64], "kept_tree_pct": 100 * mean["tree", 200] / mean["tree", 64]}


def plain_check(f, rate=.05, tables=4):
    """別の作り：200種の枝分かれは1問ずつ種をしぼり、照らす方は1種ずつ違いを数える。はじめの4枚×250回で答えが同じ回の数"""
    a = answers(f, rate); x = nearest(gaps(f["table"], a), f["pick"]); y = branch(f["table"], f["depth"], a); same = [0, 0]
    for i in range(tables):
        t = f["table"][i].tolist()
        for j in range(ASKS):
            ans = a[i, j].tolist(); left = list(range(len(t))); k = 0
            while len(left) > 1:
                left = [c for c in left if t[c][k] == ans[k]]; k += 1
            d = [sum(p != q for p, q in zip(ans[:ITEMS], c[:ITEMS])) for c in t]; top = [c for c in range(len(d)) if d[c] == min(d)]
            same[0] += top[min(int(f["pick"][i, j] * len(top)), len(top) - 1)] == x[i, j]; same[1] += left[0] == y[i, j]
    return {"checked": tables * ASKS, "same_match": same[0], "same_tree": same[1]}


def near_kinds(f, items=ITEMS):
    """種1つあたりの、違いが2項目以内の種の数（表の作りだけで決まる）"""
    g = gaps(f["table"], f["table"], items); return float(((g <= 2).sum(-1) - 1).mean())


def main():
    out = {"field_check": check_field(), "formula_tree": {}, "main": {}, "by_items": []}
    F = {n: make_field(FIELD_SEED, kinds=n) for n in (64, 200)}; per = {}
    out["questions_tree_200"] = float(F[200]["depth"].mean()); out["near_kinds_12"] = {n: near_kinds(f) for n, f in F.items()}; out["plain_check_200"] = plain_check(F[200])
    for p in (.05, .1):
        key = str(round(p * 100)); out["formula_tree"][key] = formula(p)
        for k in COUNTS:
            m = per_table(F, p, k); r = summary(m); out["by_items"].append({"miss_pct": round(p * 100), "items": k, **r})
            if k == ITEMS:
                out["main"][key] = r; per[p] = m
    del F
    out["remake"] = []
    for sd in REMAKE:
        F = {n: make_field(sd, kinds=n) for n in (64, 200)}; r = {"seed": sd}
        for p, k, name in ((.05, 12, "5"), (.1, 12, "10"), (.05, 16, "5_items16"), (.05, 24, "5_items24"), (.05, 8, "5_items8")):
            v = summary(per_table(F, p, k)); r[name] = {i: j[0] if isinstance(j, tuple) else j for i, j in v.items()}
        out["remake"].append(r); del F
    out["remake_range"] = {name: {k: low_high(out["remake"], name, k) for k in out["remake"][0][name]} for name in ("5", "10", "5_items16", "5_items24", "5_items8")}
    out = r4(out); (RES / "a3510_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ks = ("match_64", "match_200", "tree_64", "tree_200", "down_match", "down_tree", "down_match_minus_tree", "match_minus_tree_200")
    write_csv(RES / "by_items.csv", [{"miss_pct": r["miss_pct"], "items": r["items"], **{a: b for k in ks for a, b in flat(k, r[k]).items()}} for r in out["by_items"]])
    write_csv(DATA / "by_table.csv", [{"table": i + 1, **{f"{w}_{n}_{round(p * 100)}": float(per[p][w, n][i]) for p in (.05, .1) for w in ("match", "tree") for n in (64, 200)}} for i in range(TABLES)])

    # ---- 図1：2つの引き方の、64種と200種の当たり ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, p in zip(axs, ("5", "10")):
        m = out["main"][p]; h = "//" if p == "10" else ""
        for x0, w, c, name in ((0, "match", BLUE, "照らす（12項目）"), (1, "tree", ORANGE, "枝分かれ")):
            bar(ax, x0 - .21, m[w + "_64"], color=c, hatch=h, edgecolor="white", label=name); bar(ax, x0 + .21, m[w + "_200"], color=c, hatch=h, edgecolor="white")
            ax.text(x0, 108, f"下がり {num(m['down_' + w][0])}ポイント", ha="center", fontsize=10.5)
        ax.set_xticks((-.21, .21, .79, 1.21)); ax.set_xticklabels(["64種", "200種"] * 2); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20))
        ax.set_title(f"答え間違い{p}%：下がりの差 {num(m['down_match_minus_tree'][0])}ポイント", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2)
    axs[0].set_ylabel("名前が当たる割合（%）"); fig.tight_layout()
    save(fig, "a3510_down_two_ways.png", SRC + "表400枚×250回。枝分かれは64種で6問、200種で7〜8問。細い縦線は95%の幅")

    # ---- 図2：下がり方の差は、照らす項目の数で向きが変わる ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for p, ls, face in ((5, "-", BLUE), (10, "--", "white")):
        r = [r for r in out["by_items"] if r["miss_pct"] == p]; x = [i["items"] for i in r]; v = [i["down_match_minus_tree"] for i in r]
        ax.plot(x, [m[0] for m in v], color=BLUE, ls=ls, marker="o", mfc=face, label=f"答え間違い{p}%")
        for i, m in zip(x, v):
            ax.plot([i, i], m[1:], color=INK, lw=1); low = p == 5
            ax.text(i - (0 if low or i > 8 else .15), m[0] + (-.6 if low else .6), num(m[0]).replace("-", "−"), ha="center" if low or i > 8 else "right", va="top" if low else "bottom", fontsize=9)
    ax.axhline(0, color=INK, lw=.9, ls=":"); ax.set_xticks(COUNTS); ax.set_xlim(6.8, 24.8); ax.set_ylim(-9, 13); ax.set_xlabel("照らす項目の数（枝分かれの問いの数は変えない）"); ax.set_ylabel("下がりの差（照らす−枝分かれ、ポイント）")
    ax.text(24.4, 11.6, "0より上：照らす方が多く下がる", ha="right", fontsize=9.5); ax.text(7, -8.3, "0より下：枝分かれの方が多く下がる", ha="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1, .92)); ax.set_title("64種から200種へ：どちらが多く下がるかは、照らす項目の数で変わる")
    save(fig, "a3510_which_falls_more.png", SRC + "表400枚×250回。細い縦線は95%の幅")

    # ---- 図3：200種での当たり ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); r = [r for r in out["by_items"] if r["miss_pct"] == 5]; x = [i["items"] for i in r]
    for n, ls, mk in ((64, ":", "s"), (200, "-", "o")):
        ax.plot(x, [i[f"match_{n}"][0] for i in r], color=BLUE, ls=ls, marker=mk, label=f"照らす・{n}種"); ax.plot(x, [i[f"tree_{n}"][0] for i in r], color=ORANGE, ls=ls, label=f"枝分かれ・{n}種（項目の数によらない）")
    for i in r:
        ax.text(i["items"], i["match_200"][0] - (6.6 if i["items"] == 10 else 2.2), num(i["match_200"][0], 1), ha="center", va="top", fontsize=9)
    ax.set_xticks(COUNTS); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("照らす項目の数"); ax.set_ylabel("名前が当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("答え間違い5%：200種では、照らすのが8項目だと枝分かれと同じくらい")
    save(fig, "a3510_hit_by_items.png", SRC + "表400枚×250回。数字は200種を照らしたときの値")
    print("all_equal", out["field_check"]["all_equal"], out["plain_check_200"])


if __name__ == "__main__":
    main()
