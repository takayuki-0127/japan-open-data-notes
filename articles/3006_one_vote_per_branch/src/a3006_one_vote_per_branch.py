"""3006 写し1本に1票の多数決と、もとの文から直に分かれた枝ごとに1票の多数決とで、戻した文の間違いは何語違うのか？（写しの系統）

共通の場（場の種2997、写しの木1,000回、残った8本）。枝＝もとの文から直に写したどの写しから出たか。
枝の中でまず語ごとの多数決をし、枝の文どうしで1票ずつの多数決をする。残っていない枝に票はない。
残った枝の数・残った本数・木の形で向きが変わるかを、分けて数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3006
SRC = "出典：作成者が置いた架空の場（記事3006、乱数の種 2997・3006）"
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

def branch_texts(X, br, tie2):
    """枝ごとの多数決の文［回×枝×語］と、その枝が残っているか［回×枝］"""
    k = int(br.max()) + 1
    return np.stack([vote(X, tie2[i], ALT, br == i) for i in range(k)], 1), np.stack([(br == i).any(1) for i in range(k)], 1)


def run(seed=FIELD_SEED, m=KEEP, **kw):
    """1本1票と枝ごと1票の、回ごとの間違いの数。残った枝の数 n も返す"""
    F = make_field(seed, **kw); X = kept(F, m); br = np.take_along_axis(first_branch(F["par"]), F["order"][:, :m], 1)
    t2 = [np.random.default_rng([NO, 4, i]).random((len(X), WORDS)) for i in range(max(kw.get("first", FIRST), 8))]
    Y, on = branch_texts(X, br, t2); a = wrong(vote(X, F["tie"])); c = wrong(vote(Y, F["tie"], ALT, on))
    return {"F": F, "X": X, "br": br, "t2": t2, "Y": Y, "on": on, "one": a, "branch": c, "n": on.sum(1)}


def row(a, c):
    """2つの数え方の比べ。diff は 1本1票−枝ごと1票（正なら枝ごとの方が間違いが少ない）"""
    return {"runs": len(a), "one_vote_per_copy": m3(a), "one_vote_per_branch": m3(c), "diff": m3(a - c)}


def share(a, c):
    return {"branch_fewer_runs_pct": m3(100. * (c < a)), "same_runs_pct": m3(100. * (c == a)), "branch_more_runs_pct": m3(100. * (c > a))}


def by_branches(R):
    return [{"branches_left": i, **row(R["one"][R["n"] == i], R["branch"][R["n"] == i])} for i in (3, 2, 1)]


def guess_branch(X):
    """同じ間違いから見込んだ枝分かれのうち、いちばん外側の組を1つの枝と見る。どの組にも入らない写しは1本で1つの枝"""
    m = X.shape[1]; lab = np.zeros(X.shape[:2], dtype=np.int64)
    for i, g in enumerate(guess_groups(X)):
        top = [s for s in g if not any((s & u) == s and s != u for u in g)]; z = 0
        for j in range(m):
            hit = [q for q, s in enumerate(top) if s >> j & 1]; lab[i, j] = hit[0] if hit else len(top) + z; z += not hit
    return lab


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    R = run(); a, c = R["one"], R["branch"]
    res["main"] = {**row(a, c), **share(a, c), "one_swing": swing(a), "branch_swing": swing(c), "diff_swing": swing(a - c), "best_copy": m3(wrong(R["X"]).min(1))}
    res["by_branches"] = by_branches(R)
    # 枝の文どうしがちがう語（2つの枝なら必ず同数になる）と、そのうち間違いに決まった語
    res["branch_ties"] = []
    for i in (3, 2):
        q = np.flatnonzero(R["n"] == i); T = vote(R["Y"][q], R["F"]["tie"][q], ALT, R["on"][q]); n = np.stack([((R["Y"][q] == r) & R["on"][q][:, :, None]).sum(1) for r in range(ALT + 1)], 2)
        tie = (n == n.max(2, keepdims=True)).sum(2) > 1; res["branch_ties"].append({"branches_left": i, "runs": len(q), "tied_words": m3(tie.sum(1)), "wrong_from_tie": m3((tie & (T != 0)).sum(1)), "wrong_without_tie": m3((~tie & (T != 0)).sum(1))})
    # 枝を、同じ間違いから見込んだとき
    lab = guess_branch(R["X"]); Y, on = branch_texts(R["X"], lab, R["t2"]); g = wrong(vote(Y, R["F"]["tie"], ALT, on))
    res["guessed_branch"] = {**row(a, g), "guessed_branches": m3(on.sum(1)), "guess_minus_known": m3(g - c)}
    # 残った本数
    res["by_kept"] = []
    for m in (5, 8, 12):
        Q = R if m == KEEP else run(m=m); res["by_kept"].append({"kept": m, **row(Q["one"], Q["branch"]), **share(Q["one"], Q["branch"]), "branches": by_branches(Q)})
    res["settings"] = []
    for nm, kw in (("間違い0.5%", {"p": .005}), ("間違い3%", {"p": .03}), ("直に写したものが2本", {"first": 2}), ("直に写したものが4本", {"first": 4}), ("直に写したものが5本", {"first": 5}), ("直に写したものが8本", {"first": 8}), ("直前の3本からだけ写す", {"recent": 3})):
        Q = run(**kw); res["settings"].append({"setting": nm, **row(Q["one"], Q["branch"]), **share(Q["one"], Q["branch"])})
    res["remake"] = []
    for sd in REMAKE:
        Q = run(sd); z = by_branches(Q); res["remake"].append({"seed": sd, **row(Q["one"], Q["branch"]), "diff_3_branches": z[0]["diff"], "diff_2_branches": z[1]["diff"]})
    res["remake_range"] = {k: spread([r[k][0] for r in res["remake"]]) for k in ("one_vote_per_copy", "one_vote_per_branch", "diff", "diff_3_branches", "diff_2_branches")}
    json.dump(res, open(RES / "a3006_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_branches_and_kept.csv", [{"kept": k["kept"], **b} for k in res["by_kept"] for b in k["branches"]])
    write_csv(RES / "settings.csv", res["settings"]); write_csv(RES / "remake.csv", res["remake"])
    write_csv(DATA / "runs_two_ways.csv", [{"run": i + 1, "branches_left": int(R["n"][i]), "one_vote_per_copy": int(a[i]), "one_vote_per_branch": int(c[i])} for i in range(RUNS)])

    def pair(ax, x, rows, nd=1):
        for k, col, dx, nm in (("one_vote_per_copy", BLUE, -.2, "写し1本に1票"), ("one_vote_per_branch", GREEN, .2, "枝ごとに1票")):
            y, e = err([r[k] for r in rows]); ax.bar(x + dx, y, .38, yerr=np.stack([np.minimum(e[0], y), e[1]]), color=col, label=nm, error_kw=EB)
            for u, v, w in zip(x + dx, y, e[1]): ax.text(u, v + w + .4, t(v, nd), ha="center", fontsize=10)

    # 図1：残った枝の数で向きが変わる
    fig, ax = plt.subplots(figsize=(9, 4.8)); B = res["by_branches"]; pair(ax, np.arange(4), [res["main"]] + B)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(["全部の回\n（1,000回）"] + [f"枝が{r['branches_left']}つ残った\n（{r['runs']}回）" for r in B]); ax.set_ylim(0, 30); ax.set_ylabel("戻した文の間違い（語）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("この場では、枝が3つ残れば枝ごと、2つなら1本ごとの方が間違いが少ない"); save(fig, "a3006_by_branches.png", SRC + "。細い線は平均の幅")

    # 図2：残った本数と木の形で向きが変わる
    Z = [("主な場（8本残る・直に写したもの3本）", res["main"]), ("5本だけ残る", res["by_kept"][0]), ("12本残る", res["by_kept"][2])] + [(r["setting"], r) for r in res["settings"]]
    fig, ax = plt.subplots(figsize=(9.6, 5.6)); y = np.arange(len(Z))[::-1]; v, e = err([r["diff"] for _, r in Z]); ax.axvline(0, color=INK, ls=":", lw=1.3)
    for i in range(len(Z)): ax.barh(y[i], v[i], .6, color=GREEN if v[i] > 0 else BLUE, xerr=e[:, i:i + 1], error_kw=EB)
    for i in range(len(Z)): ax.text(v[i] + (e[1, i] + .25 if v[i] > 0 else -e[0, i] - .25), y[i], t(abs(v[i])), va="center", ha="left" if v[i] > 0 else "right", fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="写し1本に1票の方が少ない"), Patch(color=GREEN, label="枝ごとに1票の方が少ない")], frameon=False, loc="lower right", bbox_to_anchor=(1, .12))
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in Z]); ax.set_xlim(-8, 16); ax.set_xticks([-5, 0, 5, 10, 15]); ax.set_xticklabels(["5", "0", "5", "10", "15"]); ax.set_xlabel("2つの数え方の間違いの差（語）"); ax.set_title("どちらの間違いが少ないかは、残った本数と木の形で変わる")
    save(fig, "a3006_by_setting.png", SRC + "。細い線は1,000回の平均の幅")

    # 図3：残った本数×残った枝の数
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for ax, i in zip(axs, (0, 1, 2)):
        rows = [k["branches"][i] for k in res["by_kept"]]; ok = [r for r in rows if r["runs"] >= 30]; x = np.arange(len(ok)); pair(ax, x, ok); ax.set_xticks(x); ax.set_xticklabels([f"{k['kept']}本\n（{r['runs']}回）" for k, r in zip(res["by_kept"], rows) if r["runs"] >= 30]); ax.set_title(f"枝が{3 - i}つ残った回", fontsize=12); ax.set_xlabel("残った写しの本数")
    axs[0].set_ylabel("戻した文の間違い（語）"); axs[0].set_ylim(0, 31); axs[0].legend(frameon=False, loc="upper left"); fig.suptitle("残った本数が同じでも、残った枝の数で向きが分かれる", fontsize=13); fig.tight_layout()
    save(fig, "a3006_kept_and_branches.png", SRC + "。細い線は平均の幅。30回に満たない所は描いていない")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
