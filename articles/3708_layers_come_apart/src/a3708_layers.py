"""3708 枠4つに2つずつ上げる柄を3段・4段・6段のくり返しででたらめに作ると、糸が1枚の布につながらず離れてしまう柄は何%ずつあるのか？（織り柄の糸の浮き）

決まりに合う踏み方の並びを全部数える。枠6つ・8つは [3708, 枠, 段] から20,000通りを引く
（始めと終わりが同じ並びは除く）。織って照らす布は [3708, 段] から引く。
"""
import csv, json
from itertools import product
from math import comb
from matplotlib.patches import Patch, Rectangle
from common import *

REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]          # 場の作り直し5通り


def cloth_of(seed=FIELD_SEED, runs=RUNS, ends=ENDS, picks=PICKS, shafts=SHAFTS, sizes=(LIFT,),
             same_end=False, same_pick=False, straight=False):
    if not straight:
        return field_cloth(seed, runs, ends, picks, shafts, sizes, same_end, same_pick)
    u, v = draw_field(seed, runs)
    table = lift_table(shafts, sizes)
    th = np.repeat((np.arange(ends) % shafts)[None], runs, 0)
    tr = (pick_free if same_pick else pick_no_repeat)(v[:, :picks], len(table))
    return weave(th, table[tr])


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値が合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def clean(x):
    """json に書ける形にする（小数は小数10桁で切りそろえる）"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 10)
    return x


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)} and len(set(head)) == len(head)


def num(v, nd=4):
    s = f"{round_half_up(v, nd):.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def fix(v, nd=2):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


def draw_cloth(ax, c, box=LONG, title=""):
    """布の図。縦糸が表の目は黒、横糸が表の目は白。box 目以上の浮きを茶色の枠で囲む（1段目がいちばん下）"""
    p, e = c.shape
    ax.imshow(np.where(c, 0.96, 0.0), cmap="Greys", vmin=0, vmax=1, origin="lower", extent=(0, e, 0, p), interpolation="nearest")
    def runs(v):
        cut = np.flatnonzero(np.diff(v.astype(int))) + 1
        return zip(np.r_[0, cut], np.r_[cut, len(v)])
    if box:
        for j in range(e):
            for a, b in runs(c[:, j]):
                if b - a >= box:
                    ax.add_patch(Rectangle((j + .08, a + .08), .84, b - a - .16, fill=False, ec=BROWN, lw=1.3))
        for i in range(p):
            for a, b in runs(c[i]):
                if b - a >= box:
                    ax.add_patch(Rectangle((a + .08, i + .08), b - a - .16, .84, fill=False, ec=BROWN, lw=1.3))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRAY)
    ax.set_title(title, fontsize=11)

NS = (2, 3, 4, 5, 6, 8, 10, 12)


def together(rows):
    return holds_together(rows)


def stuck_shaft(c):
    """[柄, 段, 枠]。ずっと上がりっぱなしの枠があるか、ずっと下がりっぱなしの枠があるか"""
    return c.all(1).any(1), (~c).all(1).any(1)


def lifts_off(c):
    """別の数え方：糸の組を1つずつ全部試し、ほかの糸が1本もその組の上に乗っていない組（全部でも空でもない組）があるか"""
    p, e = c.shape; n = p + e
    over = np.zeros((n, n), bool)                              # over[a, b]：糸 a が糸 b の上。前の e 本が縦糸
    over[:e, e:] = c.T; over[e:, :e] = ~c
    for s in range(1, (1 << n) - 1):
        g = (s >> np.arange(n) & 1).astype(bool)
        if not over[np.ix_(~g, g)].any():
            return True
    return False


def set_counts(m, n, repeat):
    """上げ方 m 通りから n 段（最後の段と次の始めの段もつなぐ）の並びを、使った上げ方の集まりごとに数える"""
    out = {}
    for first in range(m):
        st = {(first, 1 << first): 1}
        for _ in range(n - 1):
            nx = {}
            for (l, s), c in st.items():
                for q in range(m):
                    if repeat or q != l:
                        key = (q, s | 1 << q); nx[key] = nx.get(key, 0) + c
            st = nx
        for (l, s), c in st.items():
            if repeat or l != first:
                out[s] = out.get(s, 0) + c
    return out


def judge(table):
    """上げ方の集まりごとに、つながるか、上がりっぱなし・下がりっぱなしの枠があるか"""
    m = len(table); res = {}
    for s in range(1, 1 << m):
        c = table[[i for i in range(m) if s >> i & 1]]; up, down = stuck_shaft(c[None])
        res[s] = (bool(together(c[None])[0]), bool(up[0]), bool(down[0]))
    return res


def share(table, res, n, repeat=False):
    c = set_counts(len(table), n, repeat); tot = sum(c.values()); pick = lambda f: sum(v for s, v in c.items() if f(*res[s]))
    bad = pick(lambda ok, u, d: not ok)
    return {"all": tot, "apart": bad, "pct": 100 * bad / tot, "up_only": pick(lambda ok, u, d: not ok and u and not d), "down_only": pick(lambda ok, u, d: not ok and d and not u),
            "both": pick(lambda ok, u, d: not ok and u and d), "other": pick(lambda ok, u, d: not ok and not u and not d), "stuck_but_joined": pick(lambda ok, u, d: ok and (u or d))}


def stuck_formula(k, n):
    """枠 k つのうち半分を上げる n 段のくり返しで、上がりっぱなしか下がりっぱなしの枠がある並びの割合（%、式）。
    u 個の枠がずっと上、d 個の枠がずっと下の並びを、足したり引いたりして重なりを除く"""
    words = lambda m: (m - 1) ** n + (m - 1) * (-1) ** n if m else 0
    h = k // 2
    none = sum((-1) ** (u + d) * comb(k, u) * comb(k - u, d) * words(comb(k - u - d, h - u)) for u in range(h + 1) for d in range(h + 1))
    return 100 * (1 - none / words(comb(k, h)))


def other_example(table, res):
    """上がりっぱなしの枠も下がりっぱなしの枠もないのに離れる4段の並びの、最初の1つと、上に乗ったままの糸の組"""
    name = ["".join(str(i + 1) for i in np.flatnonzero(r)) for r in table]
    for q in product(range(len(table)), repeat=4):
        ok, up, down = res[sum(1 << i for i in set(q))]
        if all(q[i] != q[(i + 1) % 4] for i in range(4)) and not (ok or up or down):
            c = table[list(q)]; over = np.zeros((8, 8), bool); over[:4, 4:] = c.T; over[4:, :4] = ~c
            for s in range(1, 255):
                g = (s >> np.arange(8) & 1).astype(bool)
                if not over[np.ix_(~g, g)].any():
                    return {"lifts": [name[i] for i in q], "top_shafts": [int(i) + 1 for i in np.flatnonzero(g[:4])], "top_rows": [int(i) + 1 for i in np.flatnonzero(g[4:])]}


def many_shafts(k, n, seed):
    t = lift_table(k, (k // 2,)); tr = pick_no_repeat(np.random.default_rng(seed).random((20000, n)), len(t))
    c = t[tr[tr[:, 0] != tr[:, -1]]]; ok = together(c); u, d = stuck_shaft(c)
    return {"cases": len(c), "pct": mean_band(100 * ~ok), "other": int((~ok & ~u & ~d).sum())}


def main():
    out = {"field_check": check_field()}
    t2, t123 = lift_table(4, (2,)), lift_table(4, (1, 2, 3)); r2, r123 = judge(t2), judge(t123)
    # 63通りの集まりを、別の数え方（糸の組を全部試す）でも調べる
    same = [lifts_off(t2[[i for i in range(6) if s >> i & 1]]) == (not r2[s][0]) for s in r2]
    out["sets"] = {"all": len(r2), "apart": sum(not v[0] for v in r2.values()), "stuck": sum(v[1] or v[2] for v in r2.values()), "other_way_same": all(same),
                   "by_size": {k: [sum(bin(s).count("1") == k for s in r2), sum(bin(s).count("1") == k and not r2[s][0] for s in r2)] for k in range(1, 7)}}
    out["main"] = {n: share(t2, r2, n) for n in NS}
    for n in NS:                                                # 式：全部の数と離れる数
        v = out["main"][n]; e = (-1) ** n
        v["formula_all"], v["formula_apart"] = 5 ** n + 5 * e, 8 * (2 ** n + 2 * e) - (24 if n % 2 == 0 else 0)
        assert (v["all"], v["apart"]) == (v["formula_all"], v["formula_apart"])
    out["repeat_ok"] = {n: share(t2, r2, n, True) for n in NS}
    out["lift_1_to_3"] = {n: share(t123, r123, n) for n in (3, 4, 6)}
    out["lift_1_to_3_other_example"] = other_example(t123, r123)
    out["one_lift"] = {n: share(lift_table(4, (1,)), judge(lift_table(4, (1,))), n) for n in (3, 4, 6)}
    out["shafts"] = {k: {n: many_shafts(k, n, [3708, k, n]) for n in (3, 4, 6)} for k in (6, 8)}
    for n in NS:
        assert abs(stuck_formula(4, n) - out["main"][n]["pct"]) < 1e-9
    for k in (6, 8):
        for n in (3, 4, 6):
            out["shafts"][k][n]["stuck_formula_pct"] = stuck_formula(k, n)
    out["shafts_remake"] = {k: {n: [many_shafts(k, n, [370800 + s, k, n])["pct"][0] for s in range(1, 6)] for n in (3, 4, 6)} for k in (6, 8)}
    # くり返しで40本×40段を織って照らす
    out["woven"] = {}
    for n in (3, 4, 6):
        rng = np.random.default_rng([3708, n]); seqs = np.array([s for s in product(range(6), repeat=n) if all(s[i] != s[(i + 1) % n] for i in range(n))])
        pick = seqs[rng.integers(0, len(seqs), 2000)]; th = pick_no_repeat(rng.random((2000, 40)), 4); lifts = t2[pick[:, np.arange(40) % n]]
        ok = together(weave(th, lifts)); u, d = stuck_shaft(lifts)
        out["woven"][n] = {"cloths": 2000, "ways": len(seqs), "pct": mean_band(100 * ~ok), "apart_equals_stuck": bool((~ok == (u | d)).all())}
    apart = lambda seed: int(sum((~together(c)).sum() for c in np.array_split(cloth_of(seed=seed), 20)))
    out["field_40_rows"] = {"cloths": RUNS, "apart": apart(FIELD_SEED), "other_cloths": 5 * RUNS, "other_apart": sum(apart(s) for s in REMAKE),
                            "formula_one_in": (6 * 5 ** 39) // (8 * 3 * 2 ** 39 - 24)}
    dump("a3708_main.json", out)

    keys = ["all", "apart", "pct", "up_only", "down_only", "both", "other"]
    wcsv(RES / "by_rows.csv", ["置き方", "くり返しの段", "全部の並び_通り", "離れる並び_通り", "離れる割合_%", "上がりっぱなしだけ_通り", "下がりっぱなしだけ_通り", "両方ある_通り", "どちらもないのに離れる_通り"],
         [[name, n, *(v[k] for k in keys)] for name, d in (("主な場", out["main"]), ("続けて同じ踏み方でよい", out["repeat_ok"]), ("上げる枠を1〜3つから", out["lift_1_to_3"])) for n, v in d.items()])
    wcsv(RES / "shafts.csv", ["枠の数", "くり返しの段", "調べた並び_通り", "離れる割合_%", "割合の幅の下", "割合の幅の上", "作り直しの最小_%", "作り直しの最大_%", "式の割合_%"],
         [[k, n, v["cases"], *v["pct"], min(out["shafts_remake"][k][n]), max(out["shafts_remake"][k][n]), v["stuck_formula_pct"]] for k, d in out["shafts"].items() for n, v in d.items()])
    lab = ["12", "13", "14", "23", "24", "34"]
    wcsv(DATA / "lift_sets.csv", ["使った上げ方", "上げ方の数", "つながる", "上がりっぱなしの枠がある", "下がりっぱなしの枠がある"],
         [["・".join(lab[i] for i in range(6) if s >> i & 1), bin(s).count("1"), *("はい" if q else "いいえ" for q in v)] for s, v in r2.items()])

    # 図1：離れる柄とつながる柄
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.7)); e = 12; th = np.arange(e) % 4
    def panel(a, rows, title):
        c = t2[np.array(rows)[np.arange(12) % len(rows)]][:, th]; draw_cloth(a, c, 0, title)
        a.set_xticks(np.arange(e) + .5); a.set_xticklabels(th + 1, fontsize=9); a.set_xlabel("縦糸を通した枠"); a.tick_params(length=0)
        a.set_yticks(np.arange(12) + .5); a.set_yticklabels([lab[rows[i % len(rows)]] for i in range(12)], fontsize=9); a.set_ylabel("上げる枠の組（下から1段目）")
        a.set_xticks(np.arange(e + 1), minor=True); a.set_yticks(np.arange(13), minor=True); a.grid(which="minor", color=GRAY, lw=.5); a.tick_params(which="minor", length=0)
        return c
    c = panel(ax[0], [0, 1, 2], "離れる柄（12・13・14 のくり返し）")
    for j in np.flatnonzero(th == 0): ax[0].add_patch(Rectangle((j, 0), 1, 12, fc=ORANGE, ec="white", lw=.8))
    assert c[:, th == 0].all() and not together(t2[[0, 1, 2]][None])[0]
    c = panel(ax[1], [0, 1, 3], "離れる柄（12・13・23 のくり返し）")
    for j in np.flatnonzero(th == 3): ax[1].add_patch(Rectangle((j, 0), 1, 12, fc="white", ec=ORANGE, lw=1.5, hatch="///"))
    assert not c[:, th == 3].any() and not together(t2[[0, 1, 3]][None])[0]
    panel(ax[2], [0, 1, 5], "つながる柄（12・13・34 のくり返し）"); assert together(t2[[0, 1, 5]][None])[0]
    fig.legend(handles=[Patch(fc=INK, label="縦糸が表の目"), Patch(fc="white", ec=GRAY, label="横糸が表の目"), Patch(fc=ORANGE, label="上がりっぱなしの枠の縦糸（ずっと表）"),
                        Patch(fc="white", ec=ORANGE, hatch="///", label="下がりっぱなしの枠の縦糸（ずっと裏）")], loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, -.09))
    fig.suptitle("枠4つに2つずつ上げる場では、離れる柄にずっと上がりっぱなしか下がりっぱなしの枠がある", y=1.0); fig.tight_layout()
    save(fig, "a3708_layers.png", "出典：作成者が置いた架空の柄（記事3708）。縦糸12本・12段だけを描いた。枠に順に通した場合", y=-.12)

    # 図2：段数ごとの割合と内わけ
    fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(len(NS)); M = out["main"]; b = np.zeros(len(NS))
    for key, hatch, name in (("up_only", None, "離れる：上がりっぱなしの枠だけがある"), ("down_only", "///", "離れる：下がりっぱなしの枠だけがある"), ("both", "xxx", "離れる：両方ある")):
        v = np.array([100 * M[n][key] / M[n]["all"] for n in NS]); ax.bar(x, v, .65, bottom=b, color=ORANGE, edgecolor="white", hatch=hatch, label=name); b += v
    ax.bar(x, 100 - b, .65, bottom=b, color=BLUE, label="つながる")
    for i, n in enumerate(NS): ax.text(i, 103, num(M[n]["pct"]) + "%", ha="center", fontsize=9.5)
    ax.text(-.75, 103, "離れる", ha="right", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}段" for n in NS]); ax.set_ylim(0, 110); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("柄の割合（%）"); ax.set_xlabel("くり返しの段の数")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2); ax.set_title("この場の離れる柄は、段数を増やすと減るが0にはならない（式どおり）")
    save(fig, "a3708_by_rows.png", "出典：作成者が置いた架空の柄（記事3708）。枠4つに2つずつ上げ、決まりに合う踏み方の並びを全部数えた", y=-.19)

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(9.4, 4.7)); names = ["主な場（枠4つ・2つ上げ）", "続けて同じ踏み方でよい", "上げる枠を1〜3つから", "枠6つ・3つ上げ", "枠8つ・4つ上げ"]; x = np.arange(3)
    V = [[out[k][n]["pct"] for n in (3, 4, 6)] for k in ("main", "repeat_ok", "lift_1_to_3")] + [[out["shafts"][k][n]["pct"][0] for n in (3, 4, 6)] for k in (6, 8)]
    for i, (n, v) in enumerate(zip(names, V)):
        p = x + (i - 2) * .165; ax.bar(p, v, .15, color=ORANGE if i == 0 else GRAY, edgecolor="white", hatch=[None, None, "///", "...", "xxx"][i], label=n)
        for a, q in zip(p, v): ax.text(a, q + 1, fix(q, 1), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["3段のくり返し", "4段のくり返し", "6段のくり返し"]); ax.set_ylim(0, 100); ax.set_ylabel("離れる柄の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, title="決まり"); ax.set_title("決まりを変えると、同じ段数でも離れる柄の割合は大きく違う")
    save(fig, "a3708_rules.png", "出典：作成者が置いた架空の柄（記事3708）。枠6つ・8つは、でたらめに引いた約19,000通りの割合。ほかは全部数えた値")


if __name__ == "__main__":
    main()
