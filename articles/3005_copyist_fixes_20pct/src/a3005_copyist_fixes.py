"""3005 写す人が前の人の間違いの2割に気づいて元の語へ直すと、多数決で戻した文の間違いは何割減り、枝分かれを全部正しく見込める割合は何ポイント動くのか？（写しの系統）

共通の場（場の種2997、写しの木1,000回）。手本にある間違いを1語ずつ決まった割合でもとの語へ直してから、1%を間違える。
直さない場と同じ乱数・同じ木で比べる。多数決の間違いと、同じ間違い（2語以上）から見込んだ枝分かれが全部合う割合を数える。
枝分かれの見込みは、どれが間違いか見分けられると置いた値。多数決の文とちがう語を間違いと見る場合も並べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3005
SRC = "出典：作成者が置いた架空の場（記事3005、乱数の種 2997）"
FIX = .2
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

def cut(x, y):
    """x から y へ何%減るか"""
    return 100 * (1 - y / x)


def who(F):
    return F["order"][:, :KEEP]


def right(X, T, words=WORDS, need=MIN_SAME, ref=None):
    """枝分かれを全部正しく見込めたか（回ごとに100か0）と、見落とした組・ない組の数"""
    H = guess_groups(X[:, :, :words], ALT, need, None if ref is None else ref[:, :words])
    return 100 * all_right(T, H), np.array([len(p - q) for p, q in zip(T, H)]), np.array([len(q - p) for p, q in zip(T, H)])


def formula_wrong(d, p, fix):
    """写しの回数 d［回×写し］から出す、写し1本の間違いの数の平均（式）"""
    e = [0.0]
    for _ in range(int(d.max())):
        k = e[-1] * (1 - fix); e.append(k * (1 - p / ALT) + (1 - k) * p)
    return float(WORDS * np.array(e)[d].mean())


def compare(seed=FIELD_SEED, fix=FIX, **kw):
    """直さない場と直す場を同じ木・同じ乱数で比べる"""
    F = make_field(seed, **kw); G = make_field(seed, fix=fix, **kw); T = true_groups(F["par"], who(F)); X, Y = kept(F), kept(G)
    v, w = wrong(vote(X, F["tie"])), wrong(vote(Y, F["tie"])); a, c = right(X, T)[0], right(Y, T)[0]
    return {"vote_before": m3(v), "vote_after": m3(w), "vote_cut_pct": b3(cut, v, w), "tree_before_pct": m3(a), "tree_after_pct": m3(c), "tree_change_pt": m3(c - a)}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); T = true_groups(F["par"], who(F)); d = depth(F["par"]); X0 = kept(F); V0 = vote(X0, F["tie"]); v0 = wrong(V0); a0 = right(X0, T)[0]; b0 = wrong(X0).min(1); s0 = wrong(F["text"]).mean(1)
    rows = []; texts = {}
    for f in (0., .05, .1, .2, .4, .8):
        G = make_field(fix=f) if f else F; X = kept(G); w = wrong(vote(X, F["tie"])); c, miss, extra = right(X, T); s = wrong(G["text"]).mean(1); b = wrong(X).min(1)
        rows.append({"fix_pct": 100 * f, "vote_wrong": m3(w), "vote_cut_pct": b3(cut, v0, w), "tree_right_pct": m3(c), "tree_change_pt": m3(c - a0), "missed_groups": m3(miss), "false_groups": m3(extra),
                     "one_copy_wrong": m3(s), "one_copy_wrong_formula": formula_wrong(d, P_ERR, f), "best_copy_wrong": m3(b), "one_copy_cut_pct": b3(cut, s0, s), "best_copy_cut_pct": b3(cut, b0, b), "vote_swing": swing(w)})
        if f in (0., FIX): texts[f] = X
        if f == FIX: res["main_runs"] = {"vote_more_wrong_runs_pct": m3(100. * (w > v0)), "vote_same_runs_pct": m3(100. * (w == v0)), "tree_right_to_wrong_runs": int(((a0 > 0) & (c == 0)).sum()), "tree_wrong_to_right_runs": int(((a0 == 0) & (c > 0)).sum())}; w20, c20 = w, c
    res["by_fix"] = rows; res["true_groups"] = m3([len(z) for z in T])
    # 切れ端の長さと、要る同じ間違いの語の数
    X2 = texts[FIX]; res["by_words"] = []; res["by_need"] = []
    for n in (200, 400, 1000):
        a, c = right(X0, T, n)[0], right(X2, T, n)[0]; res["by_words"].append({"words": n, "before_pct": m3(a), "after_pct": m3(c), "change_pt": m3(c - a)})
    for k in (1, 2, 3, 4, 5):
        (a, _, _), (c, ms, ex) = right(X0, T, need=k), right(X2, T, need=k); res["by_need"].append({"need_words": k, "before_pct": m3(a), "after_pct": m3(c), "change_pt": m3(c - a), "after_missed": m3(ms), "after_false": m3(ex)})
    # どれが間違いか分からず、8本の多数決の文とちがう語を間違いと見たとき（1,000語）
    a, c = right(X0, T, ref=V0)[0], right(X2, T, ref=vote(X2, F["tie"]))[0]
    res["unknown_errors"] = {"before_pct": m3(a), "after_pct": m3(c), "change_pt": m3(c - a)}
    res["settings"] = [{"setting": nm, **compare(**kw)} for nm, kw in (("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("直に写したものが5本", {"first": 5}), ("直前の3本からだけ写す", {"recent": 3}))]
    res["remake"] = [{"seed": sd, **compare(sd)} for sd in REMAKE]
    res["remake_range"] = {k: spread([r[k][0] for r in res["remake"]]) for k in ("vote_before", "vote_after", "vote_cut_pct", "tree_before_pct", "tree_after_pct", "tree_change_pt")}
    json.dump(res, open(RES / "a3005_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_fix.csv", rows); write_csv(RES / "settings.csv", res["settings"]); write_csv(RES / "remake.csv", res["remake"])
    write_csv(DATA / "runs_before_after.csv", [{"run": i + 1, "vote_before": int(v0[i]), "vote_after": int(w20[i]), "tree_before": int(a0[i] > 0), "tree_after": int(c20[i] > 0)} for i in range(RUNS)])

    r0, r2 = rows[0], rows[3]
    # 図1：直す前と後
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.6)); lab = ["直さない", "2割を直す"]
    for x, key, col, ttl, yl, top, u in ((ax[0], "vote_wrong", BLUE, "多数決で戻した文の間違い", "間違い（語）", 14, "語"), (ax[1], "tree_right_pct", RED, "枝分かれを全部正しく見込める割合", "割合（%）", 115, "%")):
        y, e = err([r0[key], r2[key]]); B = x.bar(lab, y, .55, yerr=e, color=[col, PURPLE], error_kw=EB, edgecolor="white"); B[1].set_hatch("//")
        for i in (0, 1): x.text(i, y[i] + e[1, i] + top * .02, t(y[i], 1) + u, ha="center", fontsize=12)
        x.set_ylim(0, top); x.set_ylabel(yl); x.set_title(ttl, fontsize=12)
    fig.suptitle("間違いは減るが、枝分かれをたどる当たりも減る（間違いを見分けられると置いた場）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3005_before_after.png", SRC + "。細い線は1,000回の平均の幅")

    # 図2：直す割合を変える
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.6)); x = [r["fix_pct"] for r in rows]
    for q, key, col, mk, ttl, yl, top in ((ax[0], "vote_wrong", BLUE, "o", "多数決で戻した文の間違い", "間違い（語）", 14), (ax[1], "tree_right_pct", RED, "s", "枝分かれを全部正しく見込める割合", "割合（%）", 110)):
        y, e = err([r[key] for r in rows]); q.errorbar(x, y, yerr=e, color=col, marker=mk, **EB)
        for a, b in zip(x, y): q.annotate(t(b), (a, b), xytext=(8, 7), textcoords="offset points", fontsize=10)
        q.set_ylim(0, top); q.set_xlim(-3, 88); q.set_xticks(x); q.set_xticklabels([str(int(z)) for z in x]); q.set_xlabel("前の間違いを直す割合（%）"); q.set_ylabel(yl); q.set_title(ttl, fontsize=12)
    fig.suptitle("5%を直すだけでも、枝分かれの当たりは大きく下がる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3005_by_fix_rate.png", SRC + "。細い線は1,000回の平均の幅")

    # 図3：語の数と、間違いを見分けられないとき
    fig, ax = plt.subplots(figsize=(9, 4.6)); q = res["by_words"] + [res["unknown_errors"]]; lab = ["200語", "400語", "1,000語（主な場）", "1,000語・どれが間違いか\n分からないとき"]; x = np.arange(4)
    for k, col, dx, nm, ht in (("before_pct", RED, -.2, "直さない", None), ("after_pct", PURPLE, .2, "2割を直す", "//")):
        y, e = err([z[k] for z in q]); e = np.stack([np.minimum(e[0], y), e[1]]); ax.bar(x + dx, y, .38, yerr=e, color=col, hatch=ht, edgecolor="white", label=nm, error_kw=EB)
        for a, b, c in zip(x + dx, y, e[1]): ax.text(a, b + c + 1.5, t(b), ha="center", fontsize=10.5)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 112); ax.set_ylabel("全部正しく見込める割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("間違いを見分けられないと、直さない写しでも当たりは低い")
    save(fig, "a3005_known_or_not.png", SRC + "。細い線は1,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
