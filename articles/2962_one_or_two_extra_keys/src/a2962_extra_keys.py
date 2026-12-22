"""2962 鍵を扉より1本多く置くのと2本多く置くのとで、詰む面の割合はそれぞれどれだけ下がるのか？（鍵と扉）

共通の場（場の種2961、部屋20・扉8、100,000枚）で鍵の数だけを変え、面のうち詰む面の割合を数える。
前の鍵の場所はそのままで鍵を足すので、同じ面が鍵を足したあとどうなるかも追う。置き方を変えた場でも同じ数と＋1本・＋2本を比べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2962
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

def main():
    t0 = time.time(); res = {"field_check": check_field()}
    rows, B = [], {}
    for k in range(6, 15):
        L, R, u = run(keys=k); rows.append({"keys": k, "extra": k - DOORS, **made(L, R, u)})
        if k in (8, 9, 10): B[k] = (R["ok"], R["trap"], u)
        if k == 10: res["by_hand"] = by_hand(L, R)
        del L, R
    res["by_keys"] = rows
    t = {k: B[k][1][B[k][2]] for k in B}
    res["main"] = {"same": pc(mean_band(t[8])), "plus1": pc(mean_band(t[9])), "plus2": pc(mean_band(t[10])),
                   "drop_plus1": pc(diff_band(t[8], t[9])), "drop_plus2": pc(diff_band(t[8], t[10])), "drop_second_key": pc(diff_band(t[9], t[10])),
                   "ratio_plus1": list(ratio_band(t[9], t[8])), "ratio_plus2": list(ratio_band(t[10], t[8]))}

    # 鍵8本で面だったものだけを、鍵を足したあとも追う
    u = B[8][2]; T = {k: B[k][1][u].astype(float) for k in B}
    res["same_levels"] = {"levels": int(u.sum()), "share": {str(k): pc(mean_band(T[k])) for k in B}, "drop_plus1": pc(mean_band(T[8] - T[9])), "drop_second_key": pc(mean_band(T[9] - T[10])), "drop_plus2": pc(mean_band(T[8] - T[10])),
                          "became_trap_plus1": int((T[9] > T[8]).sum()), "became_trap_plus2": int((T[10] > T[9]).sum()), "lost_way": int((~B[9][0][u]).sum() + (~B[10][0][u]).sum())}
    new = {}
    for k in (9, 10):
        w = B[k][2] & ~B[k - 1][2]; new[str(k)] = {"new_levels": int(w.sum()), "trap_share": pc(mean_band(B[k][1][w]))}
    res["new_levels"] = new                 # 鍵を1本足して、着けない面から面に変わったもの
    paths = []
    for a in (1, 0):
        for b in (1, 0):
            for c in (1, 0):
                n = int(((T[8] == a) & (T[9] == b) & (T[10] == c)).sum()); paths.append({"trap_8": a, "trap_9": b, "trap_10": c, "levels": n, "pct": float(100 * n / u.sum())})
    res["paths"] = paths

    alt = [{"name": "主な場（100,000枚）", "same": res["main"]["same"], "plus1": res["main"]["plus1"], "plus2": res["main"]["plus2"], "drop_plus1": res["main"]["drop_plus1"], "drop_second_key": res["main"]["drop_second_key"], "drop_plus2": res["main"]["drop_plus2"]}]
    def three(name, **kw):
        d = kw.get("doors", DOORS); s = []
        for e in (0, 1, 2):
            _, R, w = run(n=M, **{**kw, "keys": d + e}); s.append(R["trap"][w])
        return {"name": name, "same": pc(mean_band(s[0])), "plus1": pc(mean_band(s[1])), "plus2": pc(mean_band(s[2])), "drop_plus1": pc(diff_band(s[0], s[1])), "drop_second_key": pc(diff_band(s[1], s[2])), "drop_plus2": pc(diff_band(s[0], s[2]))}
    alt += [three(a, **kw) for a, kw in ALT]
    res["variants"] = alt; res["remake"] = [three("種%d" % s, seed=s) for s in REMAKE]
    json.dump(res, open(RES / "a2962_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_keys.csv", rows); write_csv(RES / "variants.csv", alt); write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "same_levels_paths.csv", paths)

    # 図1：鍵の数ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); y, er = err([r["trap_share"] for r in rows]); X = [r["keys"] for r in rows]
    ax.bar(X, y, yerr=er, color=C_TRAP, width=.64, label="詰む面の割合", **BAR)
    for a, b, d in zip(X, y, er[1]): ax.text(a, b + d + 1.5, t1(b) + "%", ha="center", fontsize=10)
    ax.set_xticks(X); ax.set_xticklabels([f"{k}\n（{'同じ数' if k == 8 else '%+d' % (k - 8)}）".replace("-", "−") for k in X], fontsize=9.5); ax.set_ylim(0, 112)
    ax.set_xlabel("鍵の数（本）と、扉8枚との差"); ax.set_ylabel("面のうち詰む面（%）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("2本多く置いても、3枚に1枚あまりは詰む面が残る")
    save(fig, "a2962_by_keys.png", SRC + "。輪のない場、部屋20・扉8。棒の先の細い線は散らばりの幅")

    # 図2：同じ面を追う
    fig, ax = plt.subplots(figsize=(7.6, 4.7)); s = [res["same_levels"]["share"][str(k)][0] for k in (8, 9, 10)]; X = np.arange(3)
    ax.bar(X, s, color=C_TRAP, width=.55, edgecolor="white", label="詰む面"); ax.bar(X, [100 - v for v in s], bottom=s, color=C_SAFE, width=.55, edgecolor="white", label="詰まない面")
    for a, v in zip(X, s): ax.text(a, v / 2, t1(v) + "%", ha="center", va="center", fontsize=11); ax.text(a, (100 + v) / 2, t1(100 - v) + "%", ha="center", va="center", fontsize=11, color="white")
    ax.set_xticks(X); ax.set_xticklabels(["鍵8本（扉と同じ数）", "1本足す（9本）", "もう1本足す（10本）"]); ax.set_ylim(0, 100); ax.set_ylabel("同じ面のうちの割合（%）"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title("同じ%s枚の面に、鍵を足していく" % format(int(u.sum()), ","))
    save(fig, "a2962_same_levels.png", SRC + "。輪のない場、部屋20・扉8。鍵8本のときに「面」だったものだけ")

    # 図3：置き方を変える
    fig, axes = plt.subplots(1, 7, figsize=(12.5, 4), sharey=True)
    for ax, r in zip(axes, alt):
        y, er = err([r["same"], r["plus1"], r["plus2"]]); ax.bar([0, 1, 2], y, yerr=er, color=C_TRAP, width=.7, label="詰む面の割合", **BAR)
        for a, b, d in zip(range(3), y, er[1]): ax.text(a, b + d + 1.2, t1(b), ha="center", fontsize=8.5)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["同じ", "+1", "+2"], fontsize=9); ax.set_title(r["name"].replace("（100,000枚）", "").replace("をでたらめに選ぶ", "\nでたらめ").replace("を2本足す", "を\n2本足す"), fontsize=10.5); ax.set_ylim(0, 90)
    axes[0].set_ylabel("面のうち詰む面（%）"); axes[-1].legend(frameon=False, fontsize=8.5, loc="upper right"); fig.supxlabel("扉の数と比べた鍵の数", fontsize=10.5); fig.suptitle("どの置き方でも、鍵を足すと下がり、2本目の下がりの方が小さい", fontsize=13); fig.tight_layout()
    save(fig, "a2962_variants.png", SRC + "。主な場は100,000枚、ほかは40,000枚ずつ作った。棒の先の細い線は散らばりの幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
