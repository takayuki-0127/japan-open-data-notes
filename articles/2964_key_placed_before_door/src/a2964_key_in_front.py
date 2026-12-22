"""2964 鍵を扉の手前に置く決まりで作った面でも、詰む開け方のある面は何%残るのか？（鍵と扉）

共通の場（場の種2961、部屋20・扉8・鍵8、100,000枚）で、扉を開ける順を1つ決め、1枚開ける前に、その時点で着ける部屋へ鍵を1本ずつ置く。
その順に開ければ必ず出口に着ける。同じつながり・同じ扉で鍵をでたらめに置いた面と、詰む面の割合を比べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2964
SRC = "出典：作成者が置いた架空のデータ（記事%d、乱数の種 2961）" % NO
M = 40_000                                 # 置き方を変えた確かめの枚数
ALT = [("出口をでたらめに選ぶ", dict(exit_rule="any")), ("輪を2本足す", dict(loops=2)), ("部屋15", dict(rooms=15)), ("部屋30", dict(rooms=30)),
       ("扉6・鍵6", dict(doors=6, keys=6)), ("扉7・鍵7", dict(doors=7, keys=7))]
REMAKE = (296101, 296102, 296103)          # 場を作り直す確かめの種


def run(**k):
    """面を作って全部の開け方を調べる。返り値：面の作り、調べた結果、「面」の印"""
    L = make_levels(**k); R = solve(L, play=False)
    return L, R, usable(L, R)


def pc(b):
    """割合［平均, 幅の下, 幅の上］を % にする"""
    return [100 * x for x in b]


def share(R, u):
    """「面」のうちの詰む面の割合（%）と幅"""
    return pc(mean_band(R["trap"][u]))


def made(L, R, u):
    """作った全部を分母にした、扉なし・着けない・詰まない・詰むの割合（%）"""
    n0 = L["xreg"] == 0; t = u & R["trap"]
    return {"made": len(u), "levels": int(u.sum()), "trap_levels": int(t.sum()), "no_door_pct": pc(mean_band(n0)), "no_way_pct": pc(mean_band(~n0 & ~R["ok"])),
            "safe_pct_of_made": pc(mean_band(u & ~t)), "trap_pct_of_made": pc(mean_band(t)), "trap_share": share(R, u)}


def by_hand(L, R, m=300):
    """別の作り：1枚ずつ部屋を歩いて開け方をたどり、着けるか・詰むかを solve と比べる。合わない枚数を返す"""
    bad = 0
    for i in range(m):
        par, child, ex = L["parent"][i].tolist(), L["child"][i].tolist(), int(L["exit"][i]); kc = list(zip(L["kroom"][i].tolist(), L["kcol"][i].tolist())); dc = L["dcol"][i].tolist()
        way = [(par[r], r, child.index(r) if r in child else -1) for r in range(1, L["rooms"])] + [(a, b, -1) for a, b in L["links"][i].tolist()]
        memo = {}; stuck = [False]

        def go(op):
            if op in memo:
                return memo[op]
            seen = {0}; grow = True
            while grow:
                grow = False
                for a, b, d in way:
                    if (d < 0 or d in op) and (a in seen) != (b in seen):
                        seen |= {a, b}; grow = True
            if ex in seen:
                memo[op] = True; return True
            hand = [c for r, c in kc if r in seen]
            for d in op:
                hand.remove(dc[d])
            res = [go(op | {d}) for a, b, d in way if d >= 0 and d not in op and (a in seen) != (b in seen) and dc[d] in hand]
            memo[op] = any(res); stuck[0] |= not memo[op]
            return memo[op]
        ok = go(frozenset()); bad += (ok != bool(R["ok"][i])) or ((ok and stuck[0]) != bool(R["trap"][i]))
    return {"levels": m, "mismatch": int(bad)}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（値・下・上）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list):
                o[k], o[k + "_low"], o[k + "_high"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(bands):
    """棒や折れ線の値と、幅（値からの下・上の長さ）"""
    a = np.array(bands, float); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


BAR = dict(error_kw={"ecolor": INK, "elinewidth": 1}, edgecolor="white")

def both(name, **kw):
    """手前に置く決まりと、でたらめに置いた面の、詰む面の割合"""
    x = {}; n = {}
    for p in ("front", "random"):
        _, R, u = run(place=p, **kw); x[p] = R["trap"][u]; n[p] = int(u.sum())
    return {"name": name, "levels_front": n["front"], "levels_random": n["random"], "front": pc(mean_band(x["front"])), "random": pc(mean_band(x["random"])),
            "diff": pc(diff_band(x["random"], x["front"]))}


def main():
    t0 = time.time(); res = {"field_check": check_field()}; W = {}
    for p in ("front", "random"):
        L, R, u = run(place=p); W[p] = dict(trap=R["trap"], ok=R["ok"], u=u, need=L["need"], start=(L["kreg"] == 0).sum(1), made=made(L, R, u))
        if p == "front": res["by_hand"] = by_hand(L, R)
        del L, R
    f, g = W["front"], W["random"]; a, b = f["trap"][f["u"]], g["trap"][g["u"]]
    res["main"] = {"front": f["made"], "random": g["made"], "drop": pc(diff_band(b, a)), "ratio": list(ratio_band(a, b)),
                   "start_keys_front": list(mean_band(f["start"][f["u"]])), "start_keys_random": list(mean_band(g["start"][g["u"]])), "start_keys_min_front": int(f["start"][f["u"]].min())}
    # でたらめで「面」だったもの・着けなかったものだけで見る（つながりと扉は同じで、鍵の置き場所だけが違う）
    w = g["u"]; nw = f["u"] & ~w
    res["same_layout"] = {"levels": int(w.sum()), "front": pc(mean_band(f["trap"][w])), "random": pc(mean_band(g["trap"][w])),
                          "no_way_when_random": int(nw.sum()), "front_on_no_way": pc(mean_band(f["trap"][nw]))}

    def cut(key, vals):
        out = []
        for q in vals:
            r = {key: q}
            for nm, z in W.items():
                s = z["u"] & (z[key] == q); r["levels_" + nm] = int(s.sum()); r["pct_" + nm] = float(100 * s.sum() / z["u"].sum()); r[nm] = pc(mean_band(z["trap"][s])) if s.sum() > 1 else [float("nan")] * 3
            out.append(r)
        return out
    res["by_need"] = cut("need", range(1, 6)); res["by_start_keys"] = cut("start", range(1, KEYS + 1))
    m = res["main"]
    res["by_colors"] = [{"name": "1色", "levels_front": f["made"]["levels"], "levels_random": g["made"]["levels"], "front": f["made"]["trap_share"], "random": g["made"]["trap_share"], "diff": m["drop"]}] + [both("%d色" % c, colors=c) for c in (2, 4, 8)]
    res["variants"] = [{**res["by_colors"][0], "name": "主な場（100,000枚）"}] + [both(nm, n=M, **kw) for nm, kw in ALT]
    res["remake"] = [both("種%d" % s, n=M, seed=s) for s in REMAKE]
    json.dump(res, open(RES / "a2964_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_need.csv", res["by_need"]); write_csv(RES / "by_colors.csv", res["by_colors"]); write_csv(RES / "variants.csv", res["variants"]); write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "by_start_keys.csv", res["by_start_keys"])

    def two(ax, rows, key, X, lab=True):
        for dx, nm, col, lb in ((-.2, "random", C_TRAP, "でたらめに置く"), (.2, "front", C_FRONT, "手前に置く決まり")):
            y, er = err([r[nm] for r in rows]); ax.bar(X + dx, y, .38, yerr=er, color=col, label=lb, **BAR)
            for p, v, d in zip(X, y, er[1]): ax.text(p + dx, v + d + 1.2, t1(v), ha="center", fontsize=9)

    # 図1：全体と、必ず通る扉の数ごと
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True, gridspec_kw={"width_ratios": [1, 3.4]})
    two(axes[0], res["by_colors"][:1], "name", np.arange(1)); axes[0].set_xticks([0]); axes[0].set_xticklabels(["全部の面"]); axes[0].set_xlim(-.7, .7); axes[0].set_ylabel("面のうち詰む面（%）"); axes[0].set_ylim(0, 92)
    two(axes[1], res["by_need"], "need", np.arange(1, 6)); axes[1].set_xlabel("出口までに必ず通る扉の数（枚）"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("手前に置く決まりでも、詰む面は%s%%残る" % t1(f["made"]["trap_share"][0]), fontsize=13); fig.tight_layout()
    save(fig, "a2964_front_vs_random.png", SRC + "。輪のない場、部屋20・扉8・鍵8。棒の先の細い線は散らばりの幅")

    # 図2：初めに拾える鍵の数
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.8), sharex=True); s = res["by_start_keys"]; X = np.arange(1, KEYS + 1)
    for dx, nm, col, lb in ((-.2, "random", C_TRAP, "でたらめに置く"), (.2, "front", C_FRONT, "手前に置く決まり")):
        y = [r["pct_" + nm] for r in s]; axes[0].bar(X + dx, y, .38, color=col, edgecolor="white", label=lb)
        for p, v in zip(X, y): axes[0].text(p + dx, v + .5, t1(v), ha="center", fontsize=8.5)
    axes[0].set_ylabel("面の割合（%）"); axes[0].legend(frameon=False, fontsize=9.5); axes[0].set_title("初めに拾える鍵が何本の面が多いか", fontsize=12); axes[0].set_ylim(0, max(r["pct_random"] for r in s) * 1.2)
    two(axes[1], s, "start", X); axes[1].set_ylim(0, 106); axes[1].set_ylabel("その本数の面のうち詰む面（%）"); axes[1].set_xlabel("入口から扉を開けずに拾える鍵の数（本）"); axes[1].set_xticks(X); axes[1].set_title("同じ本数どうしで比べた詰む面の割合", fontsize=12); axes[1].legend(frameon=False, fontsize=9.5)
    fig.tight_layout(); save(fig, "a2964_start_keys.png", SRC + "。輪のない場、部屋20・扉8・鍵8。下の段の細い線は散らばりの幅。8本の0%は作りどおり")

    # 図3：色の数と置き方
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"width_ratios": [1, 1.75]})
    two(axes[0], res["by_colors"], "name", np.arange(4)); axes[0].set_xticks(range(4)); axes[0].set_xticklabels([r["name"] for r in res["by_colors"]]); axes[0].set_ylim(0, 92); axes[0].set_ylabel("面のうち詰む面（%）"); axes[0].set_title("色ごとの鍵にする", fontsize=12)
    v = res["variants"]; two(axes[1], v, "name", np.arange(len(v))); axes[1].set_xticks(range(len(v))); axes[1].set_xticklabels([r["name"].replace("（100,000枚）", "").replace("をでたらめに選ぶ", "\nでたらめ").replace("を2本足す", "を\n2本足す").replace("・", "\n") for r in v], fontsize=9.5); axes[1].set_title("場の置き方を変える", fontsize=12); axes[1].legend(frameon=False, fontsize=9.5)
    fig.suptitle("どの置き方でも、手前に置く決まりの方が詰む面は少ない（8色はどちらも0%）", fontsize=13); fig.tight_layout()
    save(fig, "a2964_variants.png", SRC + "。左と主な場は100,000枚、ほかは40,000枚ずつ作った。棒の先の細い線は散らばりの幅。8色の0%は作りどおり")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
