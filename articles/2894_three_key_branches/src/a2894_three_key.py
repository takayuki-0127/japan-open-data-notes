"""2894 大事な所だけ3回分かれる物語は、10回全部で分かれる物語より、書く量が何分の1で、1回で読まれる割合は何倍なのか？（分かれ道の物語）

場面の数は式で出し、大事な所の位置と数を全部の組で調べる。字の量は1回に1人・1,000回で数える。乱数の種は2894。
"""
from itertools import combinations
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DATA, FIG, RES, save, make_story, scenes_read, choose, readers, scene_length

R = c.round_half_up
JP = {"tree": "分かれたまま", "merge": "2回ごとに合流", "key": "大事な所だけ分かれる"}


def B(v, nd=4):
    """回ごとの値の平均と幅［平均, 下, 上］"""
    return [R(z, nd) for z in c.mean_band(v)]


def RB(a, b, nd=4):
    """平均の比と、回を束にした引き直しの幅［比, 下, 上］"""
    return [R(z, nd) for z in c.ratio_band(a, b)]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(z) for z in r) + "\n")


def check():
    got = c.rounded(c.field_check())
    assert got == c.FIELD_EXPECTED
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def dump(name, o):
    (RES / name).write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


SRC = "出典：作成者が置いた架空のデータ（記事2894）"
CUTS = (1.0, .7, .5, .3, .1)


def seed_check(cases):
    """種だけを変えた流し直しのまとめ。cases＝{名前: (式の値, [［平均か比, 下, 上］, …])}。幅が式の値を外すか、外れる向きがそろうかを見る"""
    o = {}
    for k, (f, b) in cases.items():
        m, lo, hi = np.array(b).T
        o[k] = {"formula": R(f, 4), "seeds": len(b), "above_formula": int((m > f).sum()), "below_formula": int((m < f).sum()),
                "band_all_above": int((lo > f).sum()), "band_all_below": int((hi < f).sum()), "mean_of_seeds": B(m)}
    return o


def main():
    t0 = time.time(); fc = check()
    t, k = make_story(), make_story("key"); T, K = t["total"], k["total"]
    formula = {"scenes": {"tree": T, "key": K}, "layers": {"tree": t["sizes"], "key": k["sizes"]}, "written_ratio": R(T / K, 4),
               "read_pct": {"tree": R(1100 / T, 4), "key": R(1100 / K, 4)}, "share_ratio": R((11 / K) / (11 / T), 4)}
    P = {q: make_story("key", keys=q)["total"] for q in combinations(range(1, 11), 3)}; v = np.array(list(P.values()))
    formula["positions_3"] = {"n": len(v), "min": int(v.min()), "min_at": [q for q in P if P[q] == v.min()], "max": int(v.max()), "max_at": [q for q in P if P[q] == v.max()],
                              "max_over_min": R(v.max() / v.min(), 4), "median": int(c.q_inv(v, .5)), "fewer_than_main": int((v < K).sum()), "same_as_main": int((v == K).sum())}
    cnt, rows = {}, []
    for m in range(11):
        w = np.array([make_story("key", keys=q)["total"] for q in combinations(range(1, 11), m)])
        cnt[m] = {"n": len(w), "min": int(w.min()), "median": int(c.q_inv(w, .5)), "max": int(w.max())}; rows.append([m, *cnt[m].values()])
    formula["by_number_of_keys"] = cnt
    formula["examples"] = {"なし": make_story("key", keys=())["total"], **{"・".join(map(str, q)): make_story("key", keys=q)["total"] for q in ((5,), (4, 8), (3, 6, 9), (2, 4, 6, 8), (2, 4, 6, 8, 10))}}

    # 字で数える。大事でない所の場面を短くする
    Wt, Wk = scene_length(t, seed=2894), scene_length(k, seed=2894).astype(float); C = choose(c.make_u(2894)[:, :1])
    rt = np.take_along_axis(Wt, scenes_read(t, C)[:, 0], 1).sum(1); S = scenes_read(k, C)[:, 0]; pt = rt / Wt.sum(1)
    side = np.zeros(K, bool)
    for i in range(1, 11):
        if i not in c.KEYS:
            side[k["start"][i]:k["start"][i] + k["sizes"][i]] = True
    chars, crow = {"tree": {"read_pct": B(100 * pt), "read_chars": B(rt, 1), "written_chars": B(Wt.sum(1), 1)}, "side_scenes": int(side.sum())}, []
    for a in CUTS:
        W = np.where(side, Wk * a, Wk); rk = np.take_along_axis(W, S, 1).sum(1); pk = rk / W.sum(1); n = (~side).sum() + a * side.sum()
        d = {"written_ratio": RB(Wt.sum(1), W.sum(1)), "read_pct": B(100 * pk), "share_ratio": RB(pk, pt), "read_chars": B(rk, 1), "written_chars": B(W.sum(1), 1),
             "formula_written_ratio": R(T / n, 4), "formula_share_ratio": R((4 + 7 * a) / n / (11 / T), 4)}
        chars[f"side_{a}"] = d; crow.append([a, *d["written_ratio"], *d["share_ratio"], d["formula_written_ratio"], d["formula_share_ratio"], d["read_chars"][0], d["written_chars"][0]])
    # 式は平均どうしの比、数えた割合は1回ごとの比の平均。そのずれの見込み（1場面の長さの散らばりから。2次まで）
    v2 = ((c.LEN_HI - c.LEN_LO + 1) ** 2 - 1) / 12 / 1000 ** 2
    for a in CUTS:
        x, y, cov, vy = 4 + 7 * a, 15 + 44 * a, 4 + 7 * a * a, 15 + 44 * a * a
        chars[f"side_{a}"]["share_ratio_shift_by_mean_of_ratios"] = R(x / y / (11 / T) * v2 * (vy / y ** 2 - cov / x / y), 4) + 0.0
    # 種だけを変えた20通り（289401〜289420）
    bands = {(n, a): [] for n in ("written_ratio", "share_ratio") for a in CUTS}
    for s in range(289401, 289421):
        Wt, Wk = scene_length(t, seed=s), scene_length(k, seed=s).astype(float); C = choose(c.make_u(s)[:, :1]); S = scenes_read(k, C)[:, 0]
        pt = np.take_along_axis(Wt, scenes_read(t, C)[:, 0], 1).sum(1) / Wt.sum(1)
        for a in CUTS:
            W = np.where(side, Wk * a, Wk); bands["written_ratio", a].append(c.ratio_band(Wt.sum(1), W.sum(1))); bands["share_ratio", a].append(c.ratio_band(np.take_along_axis(W, S, 1).sum(1) / W.sum(1), pt))
    seeds = seed_check({f"{n}_{a}": ((T / (15 + 44 * a)) if n == "written_ratio" else (4 + 7 * a) / (15 + 44 * a) / (11 / T), b) for (n, a), b in bands.items()})
    dump("a2894_main.json", {"field_check": fc, "formula": formula, "chars": chars, "seed_check": seeds})
    wcsv(RES / "side_length.csv", ["side_length", "written_ratio", "lo", "hi", "share_ratio", "lo", "hi", "formula_written", "formula_share", "read_chars", "written_chars"], crow)
    wcsv(RES / "number_of_keys.csv", ["keys", "sets", "min", "median", "max"], rows)
    wcsv(DATA / "positions_120.csv", ["key1", "key2", "key3", "scenes"], [[*q, z] for q, z in P.items()])

    # 図1：何回目のあとに何場面書くか
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(11)
    ax.plot(x, t["sizes"], "s-", color=ORANGE, lw=2, label=f"分かれたまま（合わせて{T:,}場面）"); ax.plot(x, k["sizes"], "o-", color=BLUE, lw=2, label=f"3・6・9回目だけ分かれたまま（合わせて{K}場面）")
    for i in (3, 6, 9):
        ax.axvline(i, color=LIGHT, lw=1, ls="--", zorder=0)
    ax.text(10, 1024 * 1.25, "1,024", ha="center", fontsize=9); ax.text(10, 16 * 1.3, "16", ha="center", fontsize=9)
    ax.set_yscale("log", base=2); ax.set_ylim(.8, 2600); ax.set_yticks([1, 4, 16, 64, 256, 1024]); ax.set_yticklabels(["1", "4", "16", "64", "256", "1,024"]); ax.set_xticks(x); ax.set_xticklabels(["始まり"] + [str(i) for i in range(1, 11)])
    ax.set_xlabel("何回目に選んだあとか"); ax.set_ylabel("書く場面の数（1目盛りで4倍）"); ax.legend(facecolor="white", edgecolor="none", framealpha=1, fontsize=9, loc="upper left"); ax.set_title("大事な所だけなら、場面の数の増え方はゆるい")
    save(fig, "a2894_scenes_by_step.png", SRC + "　縦の点線は、分かれたままにする所（3・6・9回目）")

    # 図2：120通りの位置
    fig, ax = plt.subplots(figsize=(8, 4.2)); u, m = np.unique(v, return_counts=True); ax.bar(u, m, 1.6, color=[BLUE if z == K else LIGHT for z in u]); top = m.max()
    for z, s in ((int(v.min()), "8・9・10回目\n29場面"), (K, "3・6・9回目\n59場面"), (int(v.max()), "1・2・3回目\n127場面")):
        h = m[u == z][0]; ax.annotate(s, (z, h + .1), (z, top + 1.2), ha="center", va="bottom", fontsize=9, arrowprops=dict(arrowstyle="-", color=GRAY, lw=.8))
    ax.set_ylim(0, top + 3); ax.set_yticks(range(top + 1)); ax.set_xlim(20, 136); ax.set_xlabel("書く場面の数"); ax.set_ylabel("位置の組の数（全部で120通り）"); ax.set_title("同じ3か所でも、早い所を選ぶほど書く場面が増える"); save(fig, "a2894_positions.png", SRC)

    # 図3：大事でない所の場面を短くする
    fig, ax = plt.subplots(figsize=(8, 4.4)); xx = range(len(CUTS))
    for key, col, mk, lab, up in (("written_ratio", BLUE, "o", "書く量は何分の1か", 1), ("share_ratio", ORANGE, "s", "1回で読まれる割合は何倍か", -1)):
        y = [chars[f"side_{a}"][key][0] for a in CUTS]; ax.plot(xx, y, mk + "-", color=col, lw=2, label=lab)
        for i, z in enumerate(y):
            ax.text(i, z + up * 4 - (0 if up > 0 else 1), f"{R(z, 1):.1f}", ha="center", va="bottom" if up > 0 else "top", fontsize=9, color=INK)
    ax.set_xticks(list(xx)); ax.set_xticklabels(["同じ長さ\n（主）", "7割", "5割", "3割", "1割"]); ax.set_ylim(0, 125); ax.set_xlabel("大事でない所の場面の長さ"); ax.set_ylabel("分かれたままと比べた倍（字）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("場面の長さを変えると、2つの倍は離れる"); save(fig, "a2894_side_length.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
