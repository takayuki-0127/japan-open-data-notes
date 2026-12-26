"""3794 よく似た柄が2組ずつ・4組ずつ・10組ずつあり、見比べるたびに5%で似た柄と間違えると、左右の違う組に入る靴下と、最後に余る靴下は何枚ずつなのか？（靴下の片割れ）

共通の場と同じ取り出す順で、似た柄の片方と見比べるたびに5%で組にしてしまう片付けを20,000回くり返す。間違いの乱数の種は 3794。
"""
import csv, json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

NO = 3794
SRC = "出典：作成者が置いた架空のデータ（記事3794。架空の靴下20組、乱数の種 3789・3794）"
REMAKE = [1, 2, 3, 4, 5]                                       # 作り直し5通り（種は 378901〜378905 と 379401〜379405）
GROUPS = (2, 4, 10)
CASES = [                                                      # 置き方を1つだけ変える：片付けの決まり、取り出す順の決まり
    ("主な場", {}, {}), ("間違いが2%", dict(m=.02), {}), ("間違いが10%", dict(m=.1), {}), ("あとから置いた物から見比べる", dict(seek="new"), {}),
    ("正しい相手が机にあれば必ずそれを選ぶ", dict(seek="right"), {}), ("相手がかなり近くにかたまる", {}, dict(near=.6)), ("どの組も1枚目が全部先に出る", {}, dict(left_first=True))]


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


def one(order, g, m=.05, seek="old", seed=NO):
    f = fold(order, similar=g, mistake=m, rng=np.random.default_rng([seed, 1]), seek=seek)
    assert (f["left"] <= f["wrong"]).all()                     # 余った靴下の相手は、必ず違う組に入っている
    return f


def summary(f):
    w, z = f["wrong"], f["left"]
    return {"wrong": mean_band(w), "wrong_q": q3(w), "left": mean_band(z), "left_q": q3(z), "left_per_wrong": ratio_band(z, w), "none_pct": 100 * (w == 0).mean(),
            "wrong_but_no_left_pct": 100 * ((w > 0) & (z == 0)).mean(), "no_left_among_wrong_pct": 100 * (z[w > 0] == 0).mean() if (w > 0).any() else 0.0}


def by_hand(order, g, m=.05, runs=300):
    """机の靴下を並びで持ち、先に置いた物から1枚ずつ見比べる別の作り（同じ乱数）。返り値は（違う組の靴下、余り）"""
    rng = np.random.default_rng([NO, 1]); R, N = order.shape; U = [None] + [rng.random((R, t))[:runs].copy() for t in range(1, N)]; out = []
    for r in range(runs):
        desk = []; wrong = 0                                   # desk：（置いた順の番号、柄）
        for t in range(N):
            p = int(order[r, t]) // 2; hit = None
            for k, (at, q) in enumerate(desk):
                if q == p or (q // g == p // g and U[t][r, at] < m):
                    hit = k; wrong += 0 if q == p else 2; break
            if hit is None: desk.append((t, p))
            else: desk.pop(hit)
        out.append((wrong, len(desk)))
    return out


def main():
    out = {"field_check": check_field()}; o = draw_order()
    F = {g: one(o, g) for g in (*GROUPS, 20)}
    out["groups"] = {g: summary(f) for g, f in F.items()}
    out["cases"] = {n: {g: summary(one(draw_order(**ok) if ok else o, g, **fk)) for g in GROUPS} for n, fk, ok in CASES}
    out["remake"] = []
    for k in REMAKE:
        q = draw_order(FIELD_SEED * 100 + k); s = {g: summary(one(q, g, seed=NO * 100 + k)) for g in GROUPS}
        out["remake"].append({"no": k, **{g: {"wrong": s[g]["wrong"][0], "left": s[g]["left"][0], "left_per_wrong": s[g]["left_per_wrong"][0]} for g in GROUPS}})
    out["remake_span"] = {g: {k: span([q[g][k] for q in out["remake"]]) for k in ("wrong", "left", "left_per_wrong")} for g in GROUPS}
    same = {g: by_hand(o, g) == list(zip(F[g]["wrong"][:300].tolist(), F[g]["left"][:300].tolist())) for g in GROUPS}
    assert all(same.values()); out["by_hand_300_runs_equal"] = same
    dump("a3794_main.json", out)

    B = lambda n: [n, f"{n}の幅の下", f"{n}の幅の上"]
    head = [*B("違う組に入る靴下_枚"), *B("余る靴下_枚"), *B("余り÷違う組の靴下"), "間違いが1つもない回_%", "間違いがあるのに余りが0枚の回_%"]
    row = lambda v: [*v["wrong"], *v["left"], *v["left_per_wrong"], v["none_pct"], v["wrong_but_no_left_pct"]]
    wcsv(RES / "groups.csv", ["似た柄の組の数", *head], [[g, *row(v)] for g, v in out["groups"].items()])
    wcsv(RES / "cases.csv", ["置き方", "似た柄の組の数", *head], [[n, g, *row(v)] for n, c in out["cases"].items() for g, v in c.items()])
    wcsv(RES / "remake.csv", ["作り直し", *[f"違う組_{g}組ずつ" for g in GROUPS], *[f"余り_{g}組ずつ" for g in GROUPS]], [[q["no"], *[q[g]["wrong"] for g in GROUPS], *[q[g]["left"] for g in GROUPS]] for q in out["remake"]])
    cnt = {(k, g): np.bincount(F[g][k], minlength=41) for k in ("wrong", "left") for g in GROUPS}
    wcsv(DATA / "count_by_run.csv", ["枚数", *[f"違う組の靴下_{g}組ずつ_回" for g in GROUPS], *[f"余る靴下_{g}組ずつ_回" for g in GROUPS]],
         [[n, *[int(cnt["wrong", g][n]) for g in GROUPS], *[int(cnt["left", g][n]) for g in GROUPS]] for n in range(0, 41, 2)])

    # 図1：違う組の靴下と余る靴下
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for i, g in enumerate(GROUPS):
        for d, k, c in ((-.2, "wrong", PURPLE), (.2, "left", GREEN)):
            v = out["groups"][g][k]; ax.bar(i + d, v[0], .37, color=c); whisker(ax, i + d, v); ax.text(i + d, v[2] + .12, fix(v[0]) + "枚", ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{g}組ずつ似ている" for g in GROUPS]); ax.set_ylim(0, 10); ax.set_ylabel("40枚のうちの枚数（平均）")
    ax.legend(handles=[Patch(color=PURPLE, label="左右の違う組に入った靴下"), Patch(color=GREEN, label="最後に余る靴下"), Line2D([], [], color=INK, lw=1.3, label="平均の幅")], frameon=False, loc="upper left")
    ax.set_title("余る靴下は、違う組に入った靴下より少ない")
    save(fig, "a3794_answer.png", SRC + "。見比べるたびに5%で間違える。20,000回の平均")

    # 図2：回ごとの分布
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.1), sharey=True); n = np.arange(0, 41, 2)
    for a, g in zip(ax, GROUPS):
        for d, k, c in ((-.42, "wrong", PURPLE), (.42, "left", GREEN)): a.bar(n + d, cnt[k, g][n] / RUNS * 100, .8, color=c)
        a.set_xlim(-1.4, 21); a.set_xticks(range(0, 21, 4)); a.set_title(f"{g}組ずつ似ている"); a.set_xlabel("枚数")
    ax[0].set_ylabel("回の割合（%）"); ax[2].legend(handles=[Patch(color=PURPLE, label="違う組に入った靴下"), Patch(color=GREEN, label="余る靴下")], frameon=False, fontsize=9.5, loc="upper right")
    over = int(max(cnt["wrong", 10][22:].sum(), 0)); fig.suptitle("1回ごとに見た枚数（枚数はいつも偶数）", y=1.0)
    save(fig, "a3794_runs.png", SRC + f"。20,000回。10組ずつで21枚を超えた{over}回は、図の右の外")

    # 図3：置き方を変える
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True); names = [c[0] for c in CASES]
    for a, g in zip(ax, GROUPS):
        for i, m in enumerate(names):
            v = out["cases"][m][g]; a.barh(i - .19, v["wrong"][0], .36, color=PURPLE, alpha=1 if i == 0 else .55); a.barh(i + .19, v["left"][0], .36, color=GREEN, alpha=1 if i == 0 else .55)
            a.text(v["wrong"][0], i - .19, " " + fix(v["wrong"][0]), va="center", fontsize=8.5); a.text(v["left"][0], i + .19, " " + fix(v["left"][0]), va="center", fontsize=8.5)
        a.set_xlim(0, max(out["cases"][m][g]["wrong"][0] for m in names) * 1.18); a.set_title(f"{g}組ずつ似ている"); a.set_xlabel("枚数（平均）")
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names, fontsize=9.5); ax[0].invert_yaxis()
    fig.legend(handles=[Patch(color=PURPLE, label="違う組に入った靴下"), Patch(color=GREEN, label="余る靴下")], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.06))
    save(fig, "a3794_cases.png", SRC + "。20,000回の平均。横の目盛りは3つの図で違う。うすい棒は置き方を変えた値", y=-.08)


if __name__ == "__main__":
    main()
