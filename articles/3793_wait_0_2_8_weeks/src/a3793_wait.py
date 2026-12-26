"""3793 なくした靴下の7割があとから出てくるとき、片割れを1週も待たずに捨てる・2週待つ・8週待つのとで、1年後に残る組と、取っておく片割れはどれだけ違うのか？（靴下の片割れ）

1週ごとに、なくす・見つかる・待ちきれず捨てる、の順に進める1年を20,000回くり返す。乱数の種は 3793。
"""
import csv, json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

NO = 3793
SRC = "出典：作成者が置いた架空のデータ（記事3793。架空の靴下20組、乱数の種 3793）"
REMAKE = [NO * 100 + k for k in range(1, 6)]                   # 作り直し5通り
WAITS = (0, 2, 8)
LAB = {0: "待たない", 1: "1週", 2: "2週", 4: "4週", 8: "8週", 16: "16週", None: "捨てない"}
CASES = [                                                      # 置き方を1つだけ変える
    ("主な場", {}), ("1週に1%なくなる", dict(lose=.01)), ("見つかるのが1週に15%", dict(found=.15)), ("見つかるのが1週に60%", dict(found=.6)),
    ("あとから出てくるのが4割", dict(come_back=.4)), ("全部があとから出てくる", dict(come_back=1.)), ("1枚も出てこない", dict(come_back=0.)), ("半年後（26週）", dict(weeks=26))]
STEPS = [("1週（主な場）", 1), ("半週", 2), ("4分の1週", 4)]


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


def year(w, seed=NO, **kw):
    pairs, kept, late, thrown = wait_weeks(w, seed, **kw)
    return pairs, kept, late, thrown


def summary(r):
    pairs, kept, late, thrown = r
    return {"pairs": mean_band(pairs), "pairs_q": q3(pairs), "kept": mean_band(kept.mean(1)), "kept_q": q3(kept.mean(1)), "kept_end": kept[:, -1].mean(),
            "thrown": mean_band(thrown), "late": mean_band(late)}


def by_hand(w, runs=300, lose=.02, come_back=.7, found=.3, weeks=52):
    """1枚ずつ状態を持ち、同じ乱数で1週ずつ進める別の作り。返り値は（組の数、片割れの週ごとの枚数、捨てた枚数）"""
    rng = np.random.default_rng([NO, 1]); U = [rng.random((3, runs, PAIRS, 2)) for _ in range(weeks)]; out = []
    for r in range(runs):
        where = [["ある", "ある"] for _ in range(PAIRS)]; since = [None] * PAIRS; path = []; thrown = 0
        for t in range(weeks):
            u = U[t][:, r]; one = 0
            for i, s in enumerate(where):
                ready = s == ["ある", "ある"]; back = [s[j] == "あとで出てくる" and u[2, i, j] < found for j in (0, 1)]
                for j in (0, 1):
                    if back[j]: s[j] = "ある"
                    if ready and u[0, i, j] < lose: s[j] = "あとで出てくる" if u[1, i, j] < come_back else "もうない"
                if s.count("ある") != 1:
                    since[i] = None; continue
                j = s.index("ある")
                if since[i] is None or since[i][0] != j: since[i] = (j, t)
                if w is not None and t - since[i][1] >= w:
                    s[j] = "もうない"; since[i] = None; thrown += 1
                else:
                    one += 1
            path.append(one)
        out.append((sum(s == ["ある", "ある"] for s in where), path, thrown))
    return out


def main():
    out = {"field_check": check_field()}
    main_ = {w: year(w) for w in LAB}
    out["wait"] = {LAB[w]: summary(r) for w, r in main_.items()}
    out["gain"] = {f"{LAB[b]}−{LAB[a]}": mean_band(main_[b][0] - main_[a][0]) for a, b in ((0, 2), (2, 8), (8, 16), (16, None))}
    out["kept_by_week"] = {LAB[w]: main_[w][1].mean(0) for w in LAB}
    dist = {w: np.bincount(main_[w][0], minlength=PAIRS + 1) for w in WAITS}
    fewer = {"2週＜待たない": int((main_[2][0] < main_[0][0]).sum()), "8週＜2週": int((main_[8][0] < main_[2][0]).sum())}; same = {"2週＝待たない": int((main_[2][0] == main_[0][0]).sum()), "8週＝2週": int((main_[8][0] == main_[2][0]).sum())}

    out["remake"] = []
    for s in REMAKE:
        r = {w: year(w, s) for w in WAITS}
        fewer["2週＜待たない"] += int((r[2][0] < r[0][0]).sum()); fewer["8週＜2週"] += int((r[8][0] < r[2][0]).sum())
        out["remake"].append({"seed": s, **{LAB[w]: {"pairs": r[w][0].mean(), "kept": r[w][1].mean()} for w in WAITS}})
    out["remake_span"] = {LAB[w]: {k: span([q[LAB[w]][k] for q in out["remake"]]) for k in ("pairs", "kept")} for w in WAITS}
    out["longer_wait_fewer_pairs"] = {"runs": WEEK_RUNS * 6, "count": fewer, "same_in_main_runs": same}

    out["cases"] = {n: {LAB[w]: summary(year(w, **kw)) for w in WAITS} for n, kw in CASES}
    out["steps"] = {n: {LAB[w]: summary(year(w, per_week=k)) for w in WAITS} for n, k in STEPS}
    same_way = {}
    for w in (*WAITS, None):
        a = by_hand(w); p, c, _, th = wait_weeks(w, NO, runs=300)
        same_way[LAB[w]] = bool([x[0] for x in a] == p.tolist() and [x[1] for x in a] == c.astype(int).tolist() and [x[2] for x in a] == th.tolist())
    assert all(same_way.values())
    out["by_hand_300_runs_equal"] = same_way
    dump("a3793_main.json", out)

    B = lambda n: [f"{n}", f"{n}の幅の下", f"{n}の幅の上"]
    row = lambda v: [*v["pairs"], *v["pairs_q"], *v["kept"], v["kept_end"], v["thrown"][0], v["late"][0]]
    head = [*B("残る組"), "残る組の10%点", "残る組の真ん中", "残る組の90%点", *B("取っておく片割れ_枚"), "最後の週の片割れ_枚", "捨てた枚数", "出てきたとき相手がもうない枚数"]
    wcsv(RES / "wait.csv", ["待つ週", *head], [[n, *row(v)] for n, v in out["wait"].items()])
    wcsv(RES / "cases.csv", ["置き方", "待つ週", *head], [[n, w, *row(v)] for n, c in out["cases"].items() for w, v in c.items()])
    wcsv(RES / "steps.csv", ["刻み", "待つ週", *head], [[n, w, *row(v)] for n, c in out["steps"].items() for w, v in c.items()])
    wcsv(RES / "remake.csv", ["乱数の種", *[f"残る組_{LAB[w]}" for w in WAITS], *[f"片割れ_{LAB[w]}" for w in WAITS]], [[q["seed"], *[q[LAB[w]]["pairs"] for w in WAITS], *[q[LAB[w]]["kept"] for w in WAITS]] for q in out["remake"]])
    wcsv(DATA / "pairs_after_year.csv", ["1年後に残る組", *[f"回の数_{LAB[w]}" for w in WAITS]], [[k, *[int(dist[w][k]) for w in WAITS]] for k in range(PAIRS + 1)])
    wcsv(DATA / "kept_by_week.csv", ["週", *[f"片割れの平均_{LAB[w]}" for w in LAB if w != 0]], [[t + 1, *[out["kept_by_week"][LAB[w]][t] for w in LAB if w != 0]] for t in range(52)])

    face = {0: dict(color=BLUE), 2: dict(facecolor="white", edgecolor=ORANGE, linewidth=1.8), 8: dict(color=ORANGE)}
    # 図1：残る組と、取っておく片割れ
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [3, 2]})
    for i, w in enumerate(WAITS):
        v = out["wait"][LAB[w]]["pairs"]; ax[0].bar(i, v[0], .55, **face[w]); whisker(ax[0], i, v); ax[0].text(i, v[2] + .25, fix(v[0]) + "組", ha="center")
    ax[0].axhline(20, color=INK, lw=1, ls=":"); ax[0].text(2.45, 19.8, "始めの20組", ha="right", va="top", fontsize=9)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["待たずに捨てる", "2週待つ", "8週待つ"]); ax[0].set_ylim(0, 21); ax[0].set_ylabel("1年後に残る組"); ax[0].set_title("残る組")
    for i, w in enumerate((2, 8)):
        v = out["wait"][LAB[w]]["kept"]; ax[1].bar(i, v[0], .5, color=GREEN); whisker(ax[1], i, v); ax[1].text(i, v[2] + .06, fix(v[0]) + "枚", ha="center")
    ax[1].set_xticks(range(2)); ax[1].set_xticklabels(["2週待つ", "8週待つ"]); ax[1].set_ylim(0, 3.2); ax[1].set_xlim(-.6, 1.6); ax[1].set_ylabel("取っておく片割れ（52週の平均、枚）"); ax[1].set_title("取っておく片割れ")
    fig.legend(handles=[Patch(**face[0], label="待たない"), Patch(**face[2], label="2週待つ"), Patch(**face[8], label="8週待つ"), Patch(color=GREEN, label="片割れ"), Line2D([], [], color=INK, lw=1.3, label="平均の幅")], loc="lower center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, -.05))
    save(fig, "a3793_answer.png", SRC + "。20,000回の平均。待たないときの片割れは、決まりどおり0枚", y=-.07)

    # 図2：待つ週を7通りに
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3)); ks = list(LAB)
    for i, w in enumerate(ks):
        v = out["wait"][LAB[w]]; k = face.get(w, dict(color=GRAY)); ax[0].bar(i, v["pairs"][0], .62, **k); ax[0].vlines(i, v["pairs_q"][0], v["pairs_q"][2], color=INK, lw=1.2, ls=(0, (4, 2)))
        ax[0].text(i, v["pairs_q"][2] + .25, fix(v["pairs"][0]), ha="center", fontsize=9.5)
    ax[0].set_xticks(range(7)); ax[0].set_xticklabels([LAB[w] for w in ks], fontsize=9.5); ax[0].set_ylim(0, 16); ax[0].set_ylabel("1年後に残る組"); ax[0].set_title("16週待つと、捨てないときに近い")
    ax[0].legend(handles=[Patch(color=GRAY, label="ほかの待ち方"), Line2D([], [], color=INK, lw=1.2, ls=(0, (4, 2)), label="回ごとの10%点〜90%点")], frameon=False, fontsize=9, loc="upper left")
    for w, ls in ((None, "-"), (16, "--"), (8, "-."), (2, ":")):
        y = out["kept_by_week"][LAB[w]]; ax[1].plot(range(1, 53), y, color=GREEN, ls=ls, lw=2, label=LAB[w] + ("" if w is None else "待つ"))
    ax[1].set_xlim(0, 53); ax[1].set_ylim(0, 11); ax[1].set_xlabel("始めからの週"); ax[1].set_ylabel("取ってある片割れの平均（枚）"); ax[1].legend(frameon=False, fontsize=9.5, loc="upper left"); ax[1].set_title("捨てないと、片割れは1年増え続ける")
    save(fig, "a3793_wait_weeks.png", SRC + "。20,000回の平均")

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(10, 5.2)); names = [n for n, _ in CASES]
    for i, n in enumerate(names):
        for d, w in ((-.26, 0), (0, 2), (.26, 8)):
            v = out["cases"][n][LAB[w]]["pairs"][0]; ax.barh(i + d, v, .24, **face[w]); ax.text(v + .15, i + d, fix(v), va="center", fontsize=8.5)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis(); ax.get_yticklabels()[names.index("1枚も出てこない")].set_color(BROWN)
    ax.set_xlim(0, 20); ax.set_xlabel("1年後（半年後の行は26週のあと）に残る組"); ax.legend(handles=[Patch(**face[0], label="待たない"), Patch(**face[2], label="2週待つ"), Patch(**face[8], label="8週待つ")], frameon=False, loc="lower right")
    ax.set_title("待つ効き目は、出てくる割合と早さで大きく変わる")
    save(fig, "a3793_cases.png", SRC + "。20,000回の平均。茶色の行は、差が消える例")


if __name__ == "__main__":
    main()
