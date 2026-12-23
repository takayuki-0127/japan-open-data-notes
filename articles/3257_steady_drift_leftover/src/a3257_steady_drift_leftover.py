"""3257 1個ごとに0.05ずつ同じ向きにずれる機械で、毎回2割直す決まりは、狙いからいくつ外れたまま落ち着くのか？（設定の直しすぎ）

共通の場（場の種3249）の、同じ向きにずれる機械を使う。落ち着く外れは式で決まるので、式と数えた値を並べる。
場面の種は使っていない。記録は回ごとの1つの数に縮めてから次を流す。
"""
import json
import numpy as np
from common import (make_noise, wander, drift, make, square, spread_band, spread_ratio, mean_band, q_inv, field_check,
                    rounded, round_half_up, FIELD_EXPECTED, DRIFT, RES, DATA, save, plt, BLUE, ORANGE, GREEN, PURPLE,
                    GRAY, INK)

SRC = "出典：作成者が置いた架空の機械と品（記事3257。乱数の種 3249）"
LATE = 100                       # 101個目から後を「落ち着いた後」として数える
SEEDS = range(324901, 324906)


def band(v, k=1.0):
    """回ごとの値なら平均と幅、3つ組ならそのまま。k を掛けて並びで返す"""
    return [k * x for x in (v if isinstance(v, tuple) else mean_band(v))]


def low_mid_high(v):
    """回ごとの値の10・50・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def flat(d):
    """値・幅の下・幅の上の並びを、csv の3列に開く"""
    out = {}
    for k, v in d.items():
        if isinstance(v, list):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out


def wcsv(path, rows):
    rows = [flat(r) for r in rows]
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}".replace("-", "−")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def rule_left(share, rate=DRIFT):
    """式：落ち着く外れ"""
    return rate / share


def rule_curve(share, n, rate=DRIFT):
    """式：1〜n個目の、狙いの外れの平均"""
    return rate / share * (1 - (1 - share) ** np.arange(n))


def rule_spread(share, rate=DRIFT):
    """式：落ち着いた後の散らばり"""
    return float(np.sqrt(rule_left(share, rate) ** 2 + 1 + share / (2 - share)))


def short(R):
    """記録を、回ごとの数と個数ごとの平均に縮める"""
    return {"left": R["aim"][LATE:].mean(0), "sq": square(R["out"], LATE + 1), "curve": R["aim"].mean(1)}


def reach(curve, level):
    """平均の外れが level の95%に初めて届く品の番号"""
    return int(np.argmax(curve >= .95 * level) + 1)


def ahead(z, m, share=.2, rate=0.0, total=0.0):
    """外れの share を戻すほかに、1個ごとに rate を前もって戻す／外れの合計の total 倍も戻す"""
    n, runs = z.shape; aim, out = np.empty((n, runs)), np.empty((n, runs)); u, s = np.zeros(runs), np.zeros(runs)
    for t in range(n):
        aim[t] = m[t] + u; out[t] = aim[t] + z[t]; s += out[t]
        u = u - share * out[t] - total * s - rate
    return {"aim": aim, "out": out}


def main():
    out = {"field_check": checked()}
    z, m = make_noise(), drift()
    # ---- 主な値と直す割合 ----
    rows, curves = [], {}
    for g in (.05, .1, .2, .3, .5, 1):
        S = short(make(z, m, g)); curves[g] = S["curve"]
        rows.append({"share": g, "left": band(S["left"]), "left_rule": rule_left(g), "spread": band(spread_band(S["sq"])),
                     "spread_rule": rule_spread(g), "reach95": reach(S["curve"], rule_left(g)),
                     "reach95_rule": reach(rule_curve(g, 2000), rule_left(g))})
        if g == .2:
            out["main"] = {"left": band(S["left"]), "left_rule": rule_left(g), "just_after_rule": rule_left(g) - DRIFT,
                           "run_mean_q10_q50_q90": low_mid_high(S["left"]), "runs_above_zero_pct": band(S["left"] > 0, 100),
                           "reach95": rows[-1]["reach95"], "spread": rows[-1]["spread"]}
            base = S["sq"]
        if g == 1:
            out["spread_all_over_fifth"] = band(spread_ratio(S["sq"], base))
    out["by_share"] = rows; wcsv(RES / "by_share.csv", rows)
    out["no_correction_item500"] = float(m[-1, 0])
    wcsv(DATA / "aim_first60.csv", [{"item": i + 1, "counted": float(curves[.2][i]), "rule": float(rule_curve(.2, 60)[i])} for i in range(60)])
    # ---- 1個のずれの大きさ ----
    gs = np.arange(1, 101) / 100; out["by_rate"] = []
    for r in (.01, .02, .05, .1, .2):
        v = [rule_spread(g, r) for g in gs]; i = int(np.argmin(v))
        out["by_rate"].append({"rate": r, "left_fifth": band(short(make(z, drift(r)))["left"]), "left_fifth_rule": rule_left(.2, r),
                               "best_share_rule": float(gs[i]), "best_spread_rule": v[i], "fifth_spread_rule": rule_spread(.2, r)})
    wcsv(RES / "by_rate.csv", out["by_rate"])
    # ---- ほかの直し方 ----
    ways = []
    def add(name, R):
        S = short(R); a = R["aim"][LATE:]
        ways.append({"way": name, "left": band(S["left"]), "spread": band(spread_band(S["sq"])), "aim_q10": float(q_inv(a.ravel(), .1)),
                     "aim_q90": float(q_inv(a.ravel(), .9))})
    add("毎回2割", make(z, m)); add("毎回2割＋0.05を前もって戻す", ahead(z, m, rate=DRIFT)); add("毎回2割＋外れの合計の2%", ahead(z, m, total=.02))
    add("±3を越えたら全部", make(z, m, 1, 3)); add("±3を越えたら半分", make(z, m, .5, 3))
    out["ways"] = ways; wcsv(RES / "ways.csv", ways)
    R = make(z, wander()); out["wander_machine_left"] = band(short(R)["left"]); del R
    out["shapes"] = {s: band(short(make(make_noise(shape=s), m))["left"]) for s in ("flat", "tails", "alike")}
    out["remake"] = []
    for s in SEEDS:
        S = short(make(make_noise(s), m)); out["remake"].append({"seed": s, "left": band(S["left"]), "reach95": reach(S["curve"], .25)})
    dump("a3257_main.json", out)

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = np.arange(1, 61)
    ax.plot(x, rule_curve(.2, 60), color=GRAY, lw=5, alpha=.7, label="式（1個目から）")
    ax.plot(x, curves[.2][:60], color=BLUE, lw=1.6, marker="o", ms=3, label="数えた値（毎回2割、10,000回の平均）")
    ax.axhline(0, color=INK, ls=":", lw=1); ax.axhline(.25, color=INK, ls="--", lw=.9)
    ax.text(60, .257, "0.05÷0.2＝0.25", ha="right", va="bottom", fontsize=9.5); ax.text(60, .004, "狙い", ha="right", va="bottom", fontsize=9.5)
    ax.set_xlim(0, 61); ax.set_ylim(-.015, .3); ax.set_xlabel("何個目の品か"); ax.set_ylabel("狙いの外れの平均")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(1, .12))
    ax.set_title("毎回2割直しても、0.25だけ外れた所で止まる（1個に0.05ずつずれる機械）", fontsize=12)
    save(fig, "a3257_settles_off_aim.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2)); fine = np.arange(4, 101) / 100
    for a, k, f, yl, tt, top in ((ax[0], "left", rule_left, "狙いの外れの平均", "外れたまま残る大きさ", 1.3),
                                 (ax[1], "spread", rule_spread, "散らばり（101個目から）", "品の散らばり", 1.8)):
        a.plot(100 * fine, [f(g) for g in fine], color=GRAY, lw=2, label="式")
        for r in rows:
            c = ORANGE if r["share"] == 1 else BLUE
            a.plot(100 * r["share"], r[k][0], "o", color=c, ms=7, label={.2: "一部を直す（数えた値）", 1: "全部を直す（数えた値）"}.get(r["share"]))
            a.annotate(lab(r[k][0]), (100 * r["share"], r[k][0]), xytext=(7, 4) if r["share"] < .2 else (0, -16) if k == "spread" and r["share"] == .2 else (0, 8), textcoords="offset points", ha="left" if r["share"] < .2 else "center", fontsize=9)
        a.set_ylim(0, top); a.set_xlim(0, 106); a.set_xlabel("外れの何%を直すか"); a.set_ylabel(yl); a.set_title(tt, fontsize=12)
    ax[0].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("たくさん直すほど残る外れは縮むが、散らばりは2割あたりが小さい（1個のずれ0.05）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3257_left_and_spread.png", SRC + "。幅は点より小さい")
    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(9, 4)); cs = [BLUE, BLUE, BLUE, GREEN, PURPLE]
    for i, (w, c) in enumerate(zip(ways, cs)):
        y = len(ways) - 1 - i; ax.plot([w["aim_q10"], w["aim_q90"]], [y, y], color=c, lw=7, alpha=.3, solid_capstyle="butt")
        ax.plot(w["left"][0], y, "osDos"[i], color=c, ms=9); v = round_half_up(w["left"][0], 4)
        ax.text(w["left"][0], y + .22, lab(v, 4), ha="center", fontsize=9.5, zorder=6, bbox=dict(fc="white", ec="none", pad=.8))
    ax.plot([], [], "o", color=INK, ms=7, label="平均（形は直し方のちがい）"); ax.plot([], [], color=INK, lw=7, alpha=.3, label="品ごとの10〜90%点")
    ax.axvline(0, color=INK, ls=":", lw=1); ax.set_yticks(range(len(ways))); ax.set_yticklabels([w["way"] for w in ways][::-1], fontsize=10)
    ax.set_ylim(-.6, 4.7); ax.set_xlabel("狙いの外れ（101〜500個目）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(1, .93))
    ax.set_title("残る外れは、直し方で変わる", fontsize=12)
    save(fig, "a3257_other_ways.png", SRC)


if __name__ == "__main__":
    main()
