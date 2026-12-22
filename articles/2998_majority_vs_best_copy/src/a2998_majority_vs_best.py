"""2998 残った8本の写しの語ごとの多数決で戻した文は、いちばん間違いの少ない1本より間違いが少ないのか、1,000回のうち多数決が負けるのは何%なのか？（写しの系統）

共通の場（場の種2997、1,000回）。負け＝多数決の間違いの方が多い回。同じ語数は引き分けとして別に数える。いちばん良い1本は、答えを知っているから選べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2998
SRC = "出典：作成者が置いた架空の場（記事2998、乱数の種 2997）"
REMAKE = (299701, 299702, 299703, 299704)  # 場を作り直す確かめの種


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
    """幅つきの値は3列（平均・下・上）、振れは2列（10%点・90%点）に広げて書く"""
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


def err(rows, key):
    """平均と、図に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def dump(res, name):
    json.dump(res, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


INKBAR = {"ecolor": INK, "elinewidth": 1, "capsize": 3}


def numbers(F):
    """残った8本の、多数決の間違い v・写し1本ずつの間違い w・いちばん良い1本の間違い"""
    X = kept(F); v = wrong(vote(X, F["tie"], F["alt"])); w = wrong(X); return v, w, w.min(1)


def biggest_branch(F):
    """残った8本のうち、もとの文から直に写した同じ写しの枝にいる写しの、いちばん多い本数"""
    b = np.take_along_axis(first_branch(F["par"]), F["order"][:, :KEEP], 1); return np.stack([(b == k).sum(1) for k in range(COPIES)], 1).max(1)


def row(name, v, w, best):
    return {"setting": name, "runs": len(v), "vote": m3(v), "best": m3(best), "vote_minus_best": m3(v - best), "random_one": m3(w[:, 0]),
            "lose_pct": m3(100. * (v > best)), "tie_pct": m3(100. * (v == best)), "win_pct": m3(100. * (v < best))}


SETTINGS = [("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("直に写した写し1本", {"first": 1}), ("直に写した写し2本", {"first": 2}), ("直に写した写し5本", {"first": 5}), ("直に写した写し8本", {"first": 8}),
            ("直前の3本からだけ写す", {"recent": 3}), ("3割がもとの文へ戻って写す", {"root_share": .3}), ("別の語が1通り", {"alt": 1}), ("5,000回", {"runs": 5000})]


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); v, w, best = numbers(F); big = biggest_branch(F); d = v - best; base = row("主な場", v, w, best)
    res["main"] = {**base, "win_minus_lose_points": m3(100. * (v < best) - 100. * (v > best)), "vote_swing": swing(v), "best_swing": swing(best), "vote_median": float(q_inv(v, .5)), "best_median": float(q_inv(best, .5)),
                   "margin_when_lose": m3(d[d > 0]), "margin_when_win": m3(-d[d < 0]), "copies_worse_than_vote_of_8": m3((w > v[:, None]).sum(1)), "vote_fewer_than_random_one_pct": m3(100. * (v < w[:, 0]))}
    res["by_biggest_branch"] = [{"biggest_branch": lab, **row(lab, v[q], w[q], best[q])} for lab, q in (("3〜4本", big <= 4), ("5本", big == 5), ("6〜8本", big >= 6))]
    del F, w
    rob = [{**base, "biggest_branch_mean": m3(big), "biggest_5_or_more_pct": m3(100. * (big >= 5))}]
    for name, kw in SETTINGS:
        F = make_field(**kw); g = biggest_branch(F); rob.append({**row(name, *numbers(F)), "biggest_branch_mean": m3(g), "biggest_5_or_more_pct": m3(100. * (g >= 5))}); del F
    res["robust"] = rob; res["remake"] = []
    for s in REMAKE:
        F = make_field(s); res["remake"].append({"seed": s, **row("作り直し", *numbers(F))}); del F
    dump(res, "a2998_main.json"); write_csv(RES / "robust.csv", rob); write_csv(RES / "by_biggest_branch.csv", [{k: z for k, z in r.items() if k != "setting"} for r in res["by_biggest_branch"]])
    write_csv(DATA / "runs_vote_best.csv", [{"run": i + 1, "vote_wrong": int(a), "best_wrong": int(b), "biggest_branch": int(c)} for i, (a, b, c) in enumerate(zip(v, best, big))])

    # 図1：直に写した写しの本数で向きが変わる
    R = [next(r for r in rob if r["setting"] == n) for n in ("直に写した写し1本", "直に写した写し2本", "主な場", "直に写した写し5本", "直に写した写し8本")]; x = np.arange(5)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for key, col, dx, lab in (("vote", BLUE, -.2, "8本の多数決で戻した文"), ("best", ORANGE, .2, "いちばん良い1本（答えを知っているから選べる）")):
        y, e = err(R, key); ax.bar(x + dx, y, .38, color=col, yerr=e, error_kw=INKBAR, label=lab)
        for a, b, c in zip(x + dx, y, e[1]): ax.text(a, b + c + .35, t(b, 1), ha="center", fontsize=10)
    ax.set_xticks(x, [f"{n}\n負け {t(r['lose_pct'][0], 1)}%" for n, r in zip(("1本", "2本", "3本（主な場）", "5本", "8本"), R)]); ax.set_ylim(0, 25)
    ax.set_xlabel("もとの文から直に写した写しの本数と、多数決の間違いの方が多い回の割合"); ax.set_ylabel("もとの文と違う語（語）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("どちらが少ないかは、直に写した写しの本数で入れかわる")
    save(fig, "a2998_direct_copies.png", SRC + "。棒の先の細い線は1,000回の平均の幅", y=-.07)

    # 図2：1回ごとの差
    m = res["main"]; q, c = np.unique(np.clip(d, -20, 25), return_counts=True); fig, ax = plt.subplots(figsize=(8.8, 4.5))
    ax.bar(q[q < 0], c[q < 0], .86, color=BLUE, label=f"多数決の方が少ない {t(m['win_pct'][0], 1)}%"); ax.bar(q[q == 0], c[q == 0], .86, color="white", edgecolor=INK, label=f"同じ語数 {t(m['tie_pct'][0], 1)}%"); ax.bar(q[q > 0], c[q > 0], .86, color=ORANGE, label=f"いちばん良い1本の方が少ない {t(m['lose_pct'][0], 1)}%")
    ax.axvline(m["vote_minus_best"][0], color=INK, ls=":", lw=1.6, label=f"差の平均 {t(m['vote_minus_best'][0], 3)}語（幅に0が入る）")
    ax.set_xlabel("多数決の間違い−いちばん良い1本の間違い（語）"); ax.set_ylabel("回数（回）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_xlim(-21, 26); ax.set_title("主な場の1,000回では、どちらが少ないとも言えない")
    save(fig, "a2998_runs.png", SRC + "。右端の棒は25語以上をまとめた")

    # 図3：いちばん多い枝の本数
    B = res["by_biggest_branch"]; x = np.arange(3); fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for key, col, dx, lab in (("vote", BLUE, -.2, "8本の多数決で戻した文"), ("best", ORANGE, .2, "いちばん良い1本")):
        y, e = err(B, key); ax.bar(x + dx, y, .38, color=col, yerr=e, error_kw=INKBAR, label=lab)
        for a, b, c in zip(x + dx, y, e[1]): ax.text(a, b + c + .3, t(b, 1), ha="center", fontsize=10)
    ax.set_xticks(x, [f"{r['biggest_branch']}（{r['runs']}回）\n負け {t(r['lose_pct'][0], 1)}%" for r in B]); ax.set_ylim(0, 21)
    ax.set_xlabel("残った8本のうち、同じ1本から出た枝にいる写しのいちばん多い本数"); ax.set_ylabel("もとの文と違う語（語）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("8本が1つの枝にかたまるほど、多数決の間違いが多い")
    save(fig, "a2998_biggest_branch.png", SRC + "。棒の先の細い線は平均の幅", y=-.07)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
