"""2963 色ごとの鍵を2色から4色に増やすと、鍵と扉の数が同じでも、詰む面の割合は何倍になるのか？（鍵と扉）

共通の場（場の種2961、部屋20・扉8・鍵8、100,000枚）で、扉と鍵を色の数でそろえて分け、同じ色の扉だけ開く決まりにする。
面のうち詰む面の割合と、作った全部のうち出口に着けない面の割合を並べ、2色の面が4色にしたときどこへ移るかも数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2963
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
KIND = ["扉なし", "着けない", "詰まない", "詰む"]


def kind(L, R, u):
    """面の分け方：0＝扉なし、1＝着けない、2＝詰まない、3＝詰む"""
    return np.where(L["xreg"] == 0, 0, np.where(~R["ok"], 1, np.where(u & R["trap"], 3, 2)))


def pair(name, extra=0, **kw):
    """2色と4色を比べる。extra＝1なら、鍵を色ごとに1本ずつ多くする"""
    x, no = {}, {}
    for c in (2, 4):
        k = {**kw, "keys": kw.get("keys", KEYS) + extra * c}
        L, R, u = run(colors=c, **k); x[c] = R["trap"][u]; no[c] = (L["xreg"] != 0) & ~R["ok"]
    return {"name": name, "trap_2": pc(mean_band(x[2])), "trap_4": pc(mean_band(x[4])), "trap_ratio": list(ratio_band(x[4], x[2])),
            "no_way_2": pc(mean_band(no[2])), "no_way_4": pc(mean_band(no[4])), "no_way_ratio": list(ratio_band(no[4], no[2]))}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    rows, K, S = [], {}, {}
    for c in (1, 2, 3, 4, 8):
        n = M if c == 3 else LEVELS
        L, R, u = run(colors=c, n=n); rows.append({"colors": c, **made(L, R, u), "door_levels_no_way_pct": pc(mean_band(~R["ok"][L["xreg"] != 0]))})
        if c in (2, 4): K[c] = kind(L, R, u); S[c] = (R["trap"][u], (L["xreg"] != 0) & ~R["ok"], u & ~R["trap"], u & R["trap"])
        if c == 4: res["by_hand"] = by_hand(L, R)
        del L, R
    res["by_colors"] = rows
    a, b = S[4], S[2]
    res["main"] = {"trap_2": pc(mean_band(b[0])), "trap_4": pc(mean_band(a[0])), "trap_ratio": list(ratio_band(a[0], b[0])), "trap_diff": pc(diff_band(a[0], b[0])),
                   "no_way_2": pc(mean_band(b[1])), "no_way_4": pc(mean_band(a[1])), "no_way_ratio": list(ratio_band(a[1], b[1])), "no_way_diff": pc(diff_band(a[1], b[1])),
                   "safe_of_made_2": pc(mean_band(b[2])), "safe_of_made_4": pc(mean_band(a[2])), "trap_of_made_2": pc(mean_band(b[3])), "trap_of_made_4": pc(mean_band(a[3])), "trap_of_made_ratio": list(ratio_band(a[3], b[3]))}
    move = []
    for i in range(4):
        w = K[2] == i
        for j in range(4):
            v = int((w & (K[4] == j)).sum()); move.append({"two_colors": KIND[i], "four_colors": KIND[j], "levels": v, "pct_of_two": float(100 * v / w.sum()), "pct_of_made": float(100 * v / LEVELS)})
    res["move"] = move

    m = res["main"]; keep = ("trap_2", "trap_4", "trap_ratio", "no_way_2", "no_way_4", "no_way_ratio")
    alt = [{"name": "主な場（100,000枚）", **{k: m[k] for k in keep}}]
    alt += [pair(a, n=M, **kw) for a, kw in ALT if a != "扉7・鍵7"] + [pair("鍵を色ごとに1本多く", 1, n=M)]
    res["variants"] = alt; res["remake"] = [pair("種%d" % s, n=M, seed=s) for s in REMAKE]
    res["one_color_loops2"] = {"made": M, "trap_share": share(*run(n=M, loops=2)[1:])}
    json.dump(res, open(RES / "a2963_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_colors.csv", rows); write_csv(RES / "variants.csv", alt); write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "move_2_to_4.csv", move)

    # 図1：作った全部の内わけ
    fig, ax = plt.subplots(figsize=(9.2, 5)); X = np.arange(len(rows)); bot = np.zeros(len(rows))
    for key, col, h, lb in (("trap_pct_of_made", C_TRAP, "", "詰む面"), ("safe_pct_of_made", C_SAFE, "", "詰まない面"), ("no_way_pct", C_NOSOL, "", "着けない面（捨てる）"), ("no_door_pct", C_NOSOL, "///", "扉なしの面（捨てる）")):
        v = np.array([r[key][0] for r in rows]); ax.bar(X, v, bottom=bot, color=col, hatch=h, edgecolor="white", width=.62, label=lb)
        for a0, b0, z in zip(X, bot, v):
            if z > 3: ax.text(a0, b0 + z / 2, t1(z), ha="center", va="center", fontsize=10, color="white" if key == "safe_pct_of_made" else INK, bbox=dict(boxstyle="round,pad=.12", fc=col, ec="none"))
        bot += v
    ax.set_xticks(X); ax.set_xticklabels(["%d色" % r["colors"] for r in rows]); ax.set_ylim(0, 100); ax.set_xlabel("鍵と扉の色の数（鍵8本・扉8枚はどれも同じ）"); ax.set_ylabel("作った全部の面のうち（%）"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1), fontsize=9.5)
    ax.set_title("色を増やすと、詰む面は減り、着けない面は増える")
    save(fig, "a2963_breakdown.png", SRC + "。輪のない場、部屋20。3色だけ40,000枚、ほかは100,000枚作った")

    # 図2：分母の違う2つの割合を並べる
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, key, col, tt, lb in ((axes[0], "trap_share", C_TRAP, "出口に着ける面のうち、詰む面", "詰む面の割合"), (axes[1], "no_way_pct", C_NOSOL, "作った全部のうち、着けない面", "着けない面の割合")):
        y, er = err([r[key] for r in rows]); ax.bar(X, y, yerr=er, color=col, width=.6, label=lb, **BAR)
        for a0, b0, d in zip(X, y, er[1]): ax.text(a0, b0 + d + 1.5, t1(b0) + "%", ha="center", fontsize=10)
        ax.set_xticks(X); ax.set_xticklabels(["%d色" % r["colors"] for r in rows]); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 84); ax.legend(frameon=False, fontsize=9.5, loc="upper right" if ax is axes[0] else "upper left")
    axes[0].set_ylabel("割合（%）"); fig.suptitle("2色から4色で、詰む面は%s倍、着けない面は%s倍" % (t1(m["trap_ratio"][0], 2), t1(m["no_way_ratio"][0], 2)), fontsize=13); fig.tight_layout()
    save(fig, "a2963_two_shares.png", SRC + "。左右で分母が違う。左の8色の0%は作りどおり。棒の先の細い線は散らばりの幅")

    # 図3：置き方を変えた倍率
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); p = np.arange(len(alt))[::-1]
    for key, col, mk, lb, dy in (("trap_ratio", C_TRAP, "o", "詰む面の割合（分母は出口に着ける面）", .1), ("no_way_ratio", C_NOSOL, "s", "着けない面の割合（分母は作った全部）", -.1)):
        x, er = err([r[key] for r in alt]); ax.errorbar(x, p + dy, xerr=er, fmt=mk, color=col, ecolor=INK, elinewidth=1, ms=8, label=lb)
        for a0, b0, d in zip(x, p + dy, er[1]): ax.text(a0 + d + .06, b0, t1(a0, 2) + "倍", va="center", fontsize=9.5)
    ax.axvline(1, color=INK, ls=":", lw=1.2); ax.text(1.02, p[0] + .52, "1倍（変わらない）", fontsize=9); ax.set_yticks(p); ax.set_yticklabels([r["name"].replace("（100,000枚）", "") for r in alt]); ax.set_ylim(-.6, len(alt) - .2)
    ax.set_xlim(0, max(r["no_way_ratio"][2] for r in alt) + .5); ax.set_xlabel("4色の割合 ÷ 2色の割合（倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2); ax.set_title("どの置き方でも、詰む面は減り、着けない面は増える")
    save(fig, "a2963_ratio_variants.png", SRC + "。主な場は100,000枚、ほかは40,000枚ずつ作った。細い線は散らばりの幅", y=-.1)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
