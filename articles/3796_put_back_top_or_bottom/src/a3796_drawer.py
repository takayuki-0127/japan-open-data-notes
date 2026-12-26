"""3796 洗った分を引き出しの上に戻すのと下に戻すのとで、いちばんはいた5組が全体の何%を受け持ち、10日に1日ほどでたらめに取ると、その差はどれだけ縮むのか？（靴下の片割れ）

20組の引き出しの上から1日1組はき、7日ごとに洗って戻す1年を2,000回くり返す。乱数の種は 3796。
"""
import csv, json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

NO = 3796
SRC = "出典：作成者が置いた架空のデータ（記事3796。架空の靴下20組、乱数の種 3796）"
REMAKE = [NO * 100 + k for k in range(1, 6)]                   # 作り直し5通り
BACK = {"top": "上に戻す", "bottom": "下に戻す"}
SHARES = (0, .03, .05, .1, .2, .3, .4, .5, .75, 1.)            # でたらめに取る日の割合
FINE = [k / 100 for k in range(28, 40)]                        # 差が10ポイントを切る所を1%きざみで探す
CASES = [("主な場（20組、7日ごと、1年）", {}), ("3日ごとに洗う", dict(wash=3)), ("14日ごとに洗う", dict(wash=14)), ("14組", dict(pairs=14)), ("30組", dict(pairs=30)), ("2年", dict(days=730))]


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
    """小数4桁で書き、読み直して全部の行の列の数が同じことを確かめる"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow([round_half_up(v, 4) if isinstance(v, (float, np.floating)) else v for v in r])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)} and len(set(head)) == len(head)


def fix(v, nd=1):
    """図の中の数字。小数の桁をそろえる"""
    return f"{round_half_up(v, nd):.{nd}f}"


def q3(v):
    """回ごとの値の10%点・真ん中・90%点"""
    return [q_inv(v, q) for q in (.1, .5, .9)]


def span(v):
    return [min(v), max(v)]


def whisker(ax, x, band, **k):
    ax.vlines(x, band[1], band[2], color=INK, lw=1.3, **k)


def both(share, seed=NO, **kw):
    """上に戻す・下に戻すを同じ乱数で1年ずつ。返り値は、はいた日数の表2つ"""
    return {b: drawer(b, seed, share, **kw) for b in BACK}


def summary(w):
    t = {b: top_share(v) for b, v in w.items()}
    return {**{b: {"top5": mean_band(t[b]), "top5_q": q3(t[b]), "never": mean_band((v == 0).sum(1)), "never_none_pct": 100 * ((v == 0).sum(1) == 0).mean(), "most_days": np.max(v, 1).mean()} for b, v in w.items()}, "gap": mean_band(t["top"] - t["bottom"])}


def by_hand(back, share, runs=300, wash=7, days=365, pairs=PAIRS):
    """引き出しを上からの並びで持つ別の作り（同じ乱数）。返り値は、はいた日数"""
    rng = np.random.default_rng([NO, 1]); box = [list(range(pairs)) for _ in range(runs)]; used = [[] for _ in range(runs)]; worn = np.zeros((runs, pairs), np.int64)
    for d in range(1, days + 1):
        u = rng.random((runs, pairs + 1))
        for r in range(runs):
            i = min(box[r], key=lambda k: u[r, k]) if u[r, pairs] < share else box[r][0]
            box[r].remove(i); used[r].append(i); worn[r, i] += 1
        if d % wash == 0:
            u = rng.random((runs, pairs))
            for r in range(runs):
                pile = sorted(used[r], key=lambda k: u[r, k]); box[r] = pile + box[r] if back == "top" else box[r] + pile; used[r] = []
    return worn


def main():
    out = {"field_check": check_field()}
    W = {s: both(s) for s in SHARES}; out["shares"] = {f"{s:g}": summary(w) for s, w in W.items()}; S = out["shares"]
    out["gap_left_pct"] = 100 * S["0.1"]["gap"][0] / S["0"]["gap"][0]
    out["even_pct"] = 100 * 5 / PAIRS
    fine = {s: summary(both(s))["gap"] for s in FINE}; out["fine_gap"] = {f"{s:g}": v for s, v in fine.items()}
    first = lambda g: next(s for s in FINE if g[s] < 10)
    out["gap_below_10_at"] = {"main": first({s: v[0] for s, v in fine.items()}), "remake": []}
    out["remake"] = []
    for s in REMAKE:
        a, b = summary(both(0, s)), summary(both(.1, s))
        out["remake"].append({"seed": s, "none": {k: a[k]["top5"][0] for k in BACK}, "tenth": {k: b[k]["top5"][0] for k in BACK}, "gap_none": a["gap"][0], "gap_tenth": b["gap"][0], "never_tenth": b["top"]["never"][0]})
        out["gap_below_10_at"]["remake"].append(first({q: summary(both(q, s))["gap"][0] for q in FINE}))
    R = out["remake"]
    out["remake_span"] = {"none_bottom": span([q["none"]["bottom"] for q in R]), "tenth_top": span([q["tenth"]["top"] for q in R]), "tenth_bottom": span([q["tenth"]["bottom"] for q in R]), "gap_none": span([q["gap_none"] for q in R]), "gap_tenth": span([q["gap_tenth"] for q in R]), "never_tenth": span([q["never_tenth"] for q in R])}
    out["cases"] = {n: {"none": summary(both(0, **kw)), "tenth": summary(both(.1, **kw))} for n, kw in CASES}
    same = {f"{BACK[b]}・でたらめ{s:g}": bool((by_hand(b, s) == drawer(b, NO, s, runs=300)).all()) for b in BACK for s in (0, .1)}
    assert all(same.values()); out["by_hand_300_runs_equal"] = same
    dump("a3796_main.json", out)

    B = lambda n: [n, f"{n}の幅の下", f"{n}の幅の上"]
    head = [*[c for b in BACK.values() for c in B(f"{b}_上位5組の%")], *B("差_ポイント"), *[f"{b}_1度もはかない組" for b in BACK.values()]]
    row = lambda v: [*v["top"]["top5"], *v["bottom"]["top5"], *v["gap"], v["top"]["never"][0], v["bottom"]["never"][0]]
    wcsv(RES / "shares.csv", ["でたらめに取る日の割合_%", *head], [[round(float(s) * 100), *row(v)] for s, v in S.items()])
    wcsv(RES / "cases.csv", ["置き方", "でたらめに取る日", *head], [[n, lab, *row(v[k])] for n, v in out["cases"].items() for k, lab in (("none", "なし"), ("tenth", "10日に1日ほど"))])
    wcsv(RES / "remake.csv", ["乱数の種", "上_なし", "下_なし", "差_なし", "上_10日に1日", "下_10日に1日", "差_10日に1日"], [[q["seed"], q["none"]["top"], q["none"]["bottom"], q["gap_none"], q["tenth"]["top"], q["tenth"]["bottom"], q["gap_tenth"]] for q in R])
    rank = {(b, s): np.sort(W[s][b], 1)[:, ::-1].mean(0) for b in BACK for s in (0, .1)}
    wcsv(DATA / "days_by_rank.csv", ["多い順", *[f"{BACK[b]}_{'でたらめなし' if s == 0 else '10日に1日'}_日" for b in BACK for s in (0, .1)]], [[i + 1, *[float(rank[b, s][i]) for b in BACK for s in (0, .1)]] for i in range(PAIRS)])

    col = {"top": ORANGE, "bottom": BLUE}
    # 図1：答え
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for i, s in enumerate(("0", "0.1")):
        for d, b in ((-.2, "top"), (.2, "bottom")):
            v = S[s][b]["top5"]; ax.bar(i + d, v[0], .37, color=col[b]); whisker(ax, i + d, v); ax.text(i + d, v[2] + 1, fix(v[0]) + "%", ha="center")
        ax.text(i, 84, f"差 {fix(S[s]['gap'][0])}ポイント", ha="center", fontsize=11.5)
    ax.axhline(25, color=INK, ls=":", lw=1); ax.set_xticks([0, 1]); ax.set_xticklabels(["いつも上から取る", "10日に1日ほど、でたらめに取る"]); ax.set_ylim(0, 92); ax.set_xlim(-.6, 1.6); ax.set_ylabel("いちばんはいた5組の受け持ち（%）")
    ax.legend(handles=[Patch(color=ORANGE, label="上に戻す"), Patch(color=BLUE, label="下に戻す"), Line2D([], [], color=INK, ls=":", label="どの組も同じだけはくときの25%")], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.24), fontsize=9.5)
    ax.set_title("7日ごとに洗うこの場では、でたらめな日を少しまぜると差が半分より小さくなる")
    save(fig, "a3796_answer.png", SRC + "。2,000回の平均。黒い細い線は平均の幅", y=-.09)

    # 図2：でたらめな日の割合
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = [100 * s for s in SHARES]
    for b in BACK: ax.plot(x, [S[f"{s:g}"][b]["top5"][0] for s in SHARES], "o-", color=col[b], lw=2, label=BACK[b])
    ax.axhline(25, color=INK, ls=":", lw=1, label="どの組も同じだけはくときの25%"); at = 100 * out["gap_below_10_at"]["main"]
    ax.axvline(at, color=GRAY, ls="--", lw=1.2, label=f"差が10ポイントを切る割合（{at:.0f}%）"); ax.set_ylim(0, 80); ax.set_xlim(-2, 102); ax.set_xlabel("でたらめに取る日の割合（%）"); ax.set_ylabel("いちばんはいた5組の受け持ち（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("でたらめな日が1割の所までで、上に戻す側が大きく下がる")
    save(fig, "a3796_shares.png", SRC + "。2,000回の平均")

    # 図3：多い順に見た、はいた日数
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True); r = np.arange(1, PAIRS + 1)
    for a, s, t in zip(ax, (0, .1), ("いつも上から取る", "10日に1日ほど、でたらめに取る")):
        for d, b in ((-.2, "top"), (.2, "bottom")): a.bar(r + d, rank[b, s], .4, color=col[b], label=BACK[b])
        a.set_title(t); a.set_xlabel("よくはいた順（20組）"); a.set_xticks([1, 5, 10, 15, 20])
    ax[0].set_ylabel("はいた日数（1年の平均）"); ax[1].legend(frameon=False, loc="upper right")
    ax[0].text(14, 24, "上に戻すと、\n8番目より後ろは0日", ha="center", color=INK, fontsize=10)
    save(fig, "a3796_rank.png", SRC + "。2,000回の平均。順は回ごとに付け直す")


if __name__ == "__main__":
    main()
