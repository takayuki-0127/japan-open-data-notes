"""3008 もとの文と違う語の数を1回分の10語で割って写しの回数を見込むと、回数を1回以上取り違える写しは何%なのか？（写しの系統）

共通の場（場の種2997、写しの木1,000回）の20本全部で数える。
見込んだ回数＝間違いの数÷1回分の語数 を四捨五入（0になったら1回とする）。本当の回数とちがえば取り違え。
本当の回数ごと・間違いの割合ごと・1回分の語数を見違えたときに分けて数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3008
SRC = "出典：作成者が置いた架空の場（記事3008、乱数の種 2997）"
REMAKE = (299701, 299702, 299703, 299704, 299705)      # 場を作り直す確かめの種


def m3(v):
    """1回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回ごとの振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(vals):
    """［平均, 下, 上］の並びから、平均と、下・上への長さ"""
    a = np.array(vals); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=1):
    """図の中の数字（四捨五入）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def spread(vals):
    """作り直しの値のいちばん小さいものと大きいもの"""
    return [min(vals), max(vals)]


EB = {"ecolor": INK, "elinewidth": 1, "capsize": 3}

def estimate(n, unit, floor=1):
    """間違いの数から見込んだ写しの回数（四捨五入。floor より小さければ floor）"""
    return np.maximum(floor, np.floor(n / unit + .5)).astype(int)


def judge(e, d):
    """回ごとの、取り違えた写しの割合（%）"""
    return {"wrong_pct": m3(100 * (e != d).mean(1)), "over_pct": m3(100 * (e > d).mean(1)), "under_pct": m3(100 * (e < d).mean(1)), "over_minus_under_pt": m3(100 * ((e > d).mean(1) - (e < d).mean(1))), "off_by_2_pct": m3(100 * (abs(e - d) >= 2).mean(1))}


def pct(x, y):
    return 100 * x / y


def by_steps(e, d, n, p):
    """本当の写しの回数ごと。1回から順に、6回まで"""
    rows = []; k1 = 0.0
    for k in range(1, 7):
        q = d == k; c = q.sum(1); k1 = k1 * (1 - p / ALT) + (1 - k1) * p
        rows.append({"steps": k, "copies": int(q.sum()), "wrong_pct": b3(pct, (q & (e != d)).sum(1), c), "over_pct": b3(pct, (q & (e > d)).sum(1), c), "under_pct": b3(pct, (q & (e < d)).sum(1), c),
                     "errors_mean": b3(lambda x, y: x / y, (n * q).sum(1), c), "errors_formula": WORDS * k1, "errors_swing": swing(n[q])})
    return rows


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); d = depth(F["par"]); n = wrong(F["text"]); unit = WORDS * P_ERR; e = estimate(n, unit)
    res["main"] = judge(e, d); res["by_steps"] = by_steps(e, d, n, P_ERR); res["max_steps"] = int(d.max())
    # 0回を1回に直す決め方をやめたとき（1回目の写しの外れへの効き）
    z = estimate(n, unit, 0); q = d == 1; res["without_floor"] = {**judge(z, d), "steps_1_wrong_pct": b3(pct, (q & (z != 1)).sum(1), q.sum(1)), "steps_1_zero_pct": b3(pct, (q & (z == 0)).sum(1), q.sum(1))}
    w = F["order"][:, :KEEP]; res["kept_8"] = judge(np.take_along_axis(e, w, 1), np.take_along_axis(d, w, 1))
    res["settings"] = []
    for nm, kw in (("間違い0.5%（1回分5語）", {"p": .005}), ("間違い1%（1回分10語）", {}), ("間違い2%（1回分20語）", {"p": .02}), ("間違い3%（1回分30語）", {"p": .03}), ("直に写したものが5本", {"first": 5}), ("直前の3本からだけ写す", {"recent": 3})):
        G = make_field(**kw); p = kw.get("p", P_ERR); dd = depth(G["par"]); nn = wrong(G["text"]); ee = estimate(nn, WORDS * p); res["settings"].append({"setting": nm, "steps_mean": m3(dd.mean(1)), **judge(ee, dd)})
        if p == .03: res["by_steps_3pct"] = by_steps(ee, dd, nn, p)
    for u in (8, 12): res["settings"].append({"setting": f"1回分を{u}語と見違える", "steps_mean": m3(d.mean(1)), **judge(estimate(n, u), d)})
    res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); res["remake"].append({"seed": sd, **judge(estimate(wrong(G["text"]), unit), depth(G["par"]))})
    res["remake_range"] = {k: spread([r[k][0] for r in res["remake"]]) for k in ("wrong_pct", "over_pct", "under_pct", "over_minus_under_pt", "off_by_2_pct")}
    json.dump(res, open(RES / "a3008_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_steps.csv", res["by_steps"]); write_csv(RES / "settings.csv", res["settings"]); write_csv(RES / "remake.csv", res["remake"])
    write_csv(DATA / "steps_by_guess.csv", [{"true_steps": a, "guessed_steps": b, "copies": int(((d == a) & (e == b)).sum())} for a in range(1, int(d.max()) + 1) for b in range(1, int(e.max()) + 1) if ((d == a) & (e == b)).any()])

    S = res["by_steps"]; x = np.arange(1, 7)
    # 図1：本当の回数ごとの取り違え
    fig, ax = plt.subplots(2, 1, figsize=(8.8, 6), sharex=True, sharey=True)
    for q, k, ttl in ((ax[0], "over_pct", "多く見込んだ写し"), (ax[1], "under_pct", "少なく見込んだ写し")):
        y, er = err([r[k] for r in S]); q.bar(x, y, .6, yerr=np.stack([np.minimum(er[0], y), er[1]]), color=LIGHT, edgecolor=INK, error_kw=EB); q.set_title(ttl, fontsize=12); q.set_ylim(0, 49); q.set_ylabel("割合（%）")
        for a, b, c in zip(x, y, er[1]): q.text(a, b + c + .8, t(b), ha="center", fontsize=10.5)
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"{k}回\n（{r['copies']:,}本）" for k, r in zip(x, S)]); ax[1].set_xlabel("本当の写しの回数"); fig.suptitle("写した回数が多いほど、見込んだ回数は外れやすい", fontsize=13); fig.tight_layout()
    save(fig, "a3008_by_steps.png", SRC + "。細い線は割合の幅")

    # 図2：間違いの数の散らばりと、回数の境
    fig, ax = plt.subplots(figsize=(8.8, 5)); m = np.array([r["errors_mean"][0] for r in S]); lo, hi = np.array([r["errors_swing"] for r in S]).T
    for b in range(1, 7): ax.axhline(10 * b + 5, color=INK, ls=":", lw=1)
    ax.plot(x, [r["errors_formula"] for r in S], color=GRAY, lw=2, label="間違いの数の平均（式）", zorder=1)
    ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="o", ms=8, color=LIGHT, mec=INK, ecolor=INK, elinewidth=1.4, capsize=4, label="数えた平均と、10%点〜90%点")
    for a, b, c, h in zip(x, m, lo, hi): ax.text(a + .1, b - 3.2, t(b), fontsize=10, bbox={"fc": "white", "ec": "none", "pad": .8})
    ax.text(6.72, 16, "点線は、見込む回数が\n1回変わる境", ha="right", va="bottom", fontsize=9.5, bbox={"fc": "white", "ec": "none", "pad": 1.5}); ax.set_xlim(.6, 6.75); ax.set_ylim(0, 78); ax.set_xticks(x); ax.set_xlabel("本当の写しの回数"); ax.set_ylabel("もとの文と違う語（語）"); ax.legend(frameon=True, framealpha=1, edgecolor="white", loc="upper left"); ax.set_title("回数が増えるほど間違いの数が散らばり、境をまたぐ")
    save(fig, "a3008_error_spread.png", SRC)

    # 図3：間違いの割合と、1回分の見違え
    R = res["settings"]; q = [R[0], R[1], R[2], R[3], R[6], R[7]]; xs = np.array([0, 1, 2, 3, 4.5, 5.5]); y, er = err([r["wrong_pct"] for r in q]); fig, ax = plt.subplots(figsize=(9.4, 4.7))
    ax.bar(xs[:4], y[:4], .62, yerr=er[:, :4], color=LIGHT, edgecolor=INK, error_kw=EB, label="1回分の語数を正しく知っている"); ax.bar(xs[4:], y[4:], .62, yerr=er[:, 4:], color=PURPLE, hatch="//", edgecolor="white", error_kw=EB, label="間違い1%の写しで、1回分を見違える")
    for a, b, c in zip(xs, y, er[1]): ax.text(a, b + c + 1, t(b) + "%", ha="center", fontsize=11)
    ax.set_xticks(xs); ax.set_xticklabels(["0.5%\n（5語）", "1%\n（10語）", "2%\n（20語）", "3%\n（30語）", "8語と\n見る", "12語と\n見る"]); ax.set_ylim(0, 82); ax.set_xlabel("1回写すごとに間違える割合（1回分の語数）", loc="left", fontsize=10.5); ax.set_ylabel("回数を取り違えた写し（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("間違いが少ない写しほど、また1回分を見違えるほど外れる")
    save(fig, "a3008_by_rate.png", SRC + "。細い線は1,000回の平均の幅", y=-0.05)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
