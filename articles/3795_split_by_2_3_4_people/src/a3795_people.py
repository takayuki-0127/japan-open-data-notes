"""3795 かごの山を2人・3人・4人ででたらめに分けて別々に組を作ると、相手のない靴下は何枚ずつ残り、組にし終えるまでに見比べる回数の合計は、1人でするときの何%になるのか？（靴下の片割れ）

共通の場と同じ取り出す順を、始めから同じ枚数ずつに区切って人に渡す。片付けは20,000回。この場面だけの乱数は使わない。
"""
import csv, json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3795。架空の靴下20組、乱数の種 3789）"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]           # 作り直し5通り
PEOPLE = (2, 3, 4)
RULES = [("主な場", {}), ("相手が少し近くにかたまる", dict(near=.3)), ("相手がかなり近くにかたまる", dict(near=.6)), ("どの組も1枚目が全部先に出る", dict(left_first=True))]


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


def sizes(h):
    return np.bincount(np.arange(2 * PAIRS) * h // (2 * PAIRS)).tolist()


def left_formula(h):
    """m 枚を渡された人の手もとに、相手のない靴下は平均 m×(40−m)÷39 枚"""
    return sum(m * (40 - m) / 39 for m in sizes(h))


def measure(order, people):
    base = fold(order)["compare"]; out = {"one": mean_band(base)}; raw = {1: dict(total=base, finish=base)}
    for h in people:
        b = by_people(order, h); assert (b["after"] == 0).all()
        tot, fin = b["all"] + b["pool"], b["longest"] + b["pool"]; raw[h] = dict(total=tot, finish=fin, left=b["left"])
        out[h] = {"left": mean_band(b["left"]), "left_q": q3(b["left"]), "apart": mean_band(b["all"]), "pool": mean_band(b["pool"]), "total": mean_band(tot), "total_pct": [100 * v for v in ratio_band(tot, base)],
                  "total_more_runs_pct": 100 * (tot > base).mean(), "longest": mean_band(b["longest"]), "finish": mean_band(fin), "finish_pct": [100 * v for v in ratio_band(fin, base)]}
    return out, raw


def by_hand(order, h, runs=300):
    """机の靴下を並びで持ち、1枚ずつ見比べる別の作り。返り値は（別々のときの合計、持ち寄ってからの回数、残る枚数）"""
    who = np.arange(40) * h // 40; out = []
    def put(desk, s):
        for k, d in enumerate(desk):
            if d // 2 == s // 2:
                desk.pop(k); return k + 1
        desk.append(s); return len(desk) - 1
    for r in range(runs):
        desks = [[] for _ in range(h)]; apart = sum(put(desks[who[t]], int(order[r, t])) for t in range(40)); left = sum(map(len, desks))
        pool = sum(put(desks[0], s) for d in desks[1:] for s in list(d)); assert not desks[0]
        out.append((apart, pool, left))
    return out


def main():
    out = {"field_check": check_field()}; o = draw_order()
    out["main"], raw = measure(o, (*PEOPLE, 8)); out["left_formula"] = {h: left_formula(h) for h in (*PEOPLE, 8)}; out["sizes"] = {h: sizes(h) for h in (*PEOPLE, 8)}
    pair = lambda q: {"total_4-3": mean_band(q[4]["total"] - q[3]["total"]), "total_3-2": mean_band(q[3]["total"] - q[2]["total"]), "finish_3-2": mean_band(q[3]["finish"] - q[2]["finish"]), "finish_4-2": mean_band(q[4]["finish"] - q[2]["finish"])}
    out["pair"] = pair(raw); out["remake"] = []
    for s in REMAKE:
        m, q = measure(draw_order(s), PEOPLE); out["remake"].append({"seed": s, **{h: {"left": m[h]["left"][0], "total_pct": m[h]["total_pct"][0], "finish_pct": m[h]["finish_pct"][0]} for h in PEOPLE}, "pair": pair(q)})
    out["remake_span"] = {h: {k: span([q[h][k] for q in out["remake"]]) for k in ("left", "total_pct", "finish_pct")} for h in PEOPLE}
    out["rules"] = {n: out["main"] if not kw else measure(draw_order(**kw), PEOPLE)[0] for n, kw in RULES}
    same = {}
    for h in PEOPLE:
        b = by_people(o[:300], h); same[h] = by_hand(o, h) == list(zip(b["all"].tolist(), b["pool"].tolist(), b["left"].tolist()))
    assert all(same.values()); out["by_hand_300_runs_equal"] = same
    dump("a3795_main.json", out)

    B = lambda n: [n, f"{n}の幅の下", f"{n}の幅の上"]
    head = [*B("相手のない靴下_枚"), *B("別々のときの見比べる回数_全員分"), *B("持ち寄ってからの回数"), *B("合計"), *B("合計_1人のときの%"), *B("終わるまでの回数_1人のときの%")]
    row = lambda v: [*v["left"], *v["apart"], *v["pool"], *v["total"], *v["total_pct"], *v["finish_pct"]]
    wcsv(RES / "people.csv", ["人数", *head, "相手のない靴下の式の値_枚"], [[h, *row(out["main"][h]), out["left_formula"][h]] for h in (*PEOPLE, 8)])
    wcsv(RES / "rules.csv", ["置き方", "人数", "1人のときの回数", *head], [[n, h, v["one"][0], *row(v[h])] for n, v in out["rules"].items() for h in PEOPLE])
    wcsv(RES / "remake.csv", ["乱数の種", *[f"相手のない靴下_{h}人" for h in PEOPLE], *[f"合計の%_{h}人" for h in PEOPLE], *[f"終わるまでの%_{h}人" for h in PEOPLE], *B("4人−3人の合計"), *B("3人−2人の終わるまで")],
         [[q["seed"], *[q[h][k] for k in ("left", "total_pct", "finish_pct") for h in PEOPLE], *q["pair"]["total_4-3"], *q["pair"]["finish_3-2"]] for q in out["remake"]])
    cnt = {h: np.bincount(raw[h]["left"], minlength=41) for h in PEOPLE}
    wcsv(DATA / "left_by_run.csv", ["相手のない靴下の枚数", *[f"回の数_{h}人" for h in PEOPLE]], [[n, *[int(cnt[h][n]) for h in PEOPLE]] for n in range(0, 41, 2)])

    M = out["main"]
    # 図1：残る枚数と、合計
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for i, h in enumerate(PEOPLE):
        v = M[h]["left"]; ax[0].bar(i, v[0], .55, color=GREEN); whisker(ax[0], i, v); ax[0].hlines(out["left_formula"][h], i - .38, i + .38, color=INK, ls=":", lw=1.4); ax[0].text(i, v[0] + .9, fix(v[0]) + "枚", ha="center")
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f"{h}人" for h in PEOPLE]); ax[0].set_ylim(0, 40); ax[0].set_ylabel("手もとに相手のない靴下（枚）"); ax[0].set_title("別々に組を作り終えたとき（40枚中）")
    ax[0].legend(handles=[Patch(color=GREEN, label="数えた平均"), Line2D([], [], color=INK, ls=":", label="式の値")], frameon=False, loc="upper left")
    for i, h in enumerate((1, *PEOPLE)):
        if h == 1: ax[1].bar(0, 100, .55, color=BLUE); ax[1].text(0, 102, "100%", ha="center"); continue
        v = M[h]["total_pct"]; ax[1].bar(i, v[0], .55, color=ORANGE); whisker(ax[1], i, v); ax[1].text(i, v[2] + 2, fix(v[0]) + "%", ha="center")
    ax[1].axhline(100, color=INK, ls=":", lw=1); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["1人", *[f"{h}人" for h in PEOPLE]]); ax[1].set_ylim(0, 150); ax[1].set_ylabel("見比べる回数の合計（1人のときの%）"); ax[1].set_title("持ち寄って組にし終えるまでの合計")
    save(fig, "a3795_answer.png", SRC + "。20,000回の平均。黒い細い線は平均の幅")

    # 図2：合計の内わけ
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); ax.bar(0, M["one"][0], .55, color=BLUE); ax.text(0, M["one"][0] + 5, fix(M["one"][0]) + "回", ha="center")
    for i, h in enumerate(PEOPLE, 1):
        a, p = M[h]["apart"][0], M[h]["pool"][0]; ax.bar(i, a, .55, color=ORANGE); ax.bar(i, p, .55, bottom=a, facecolor="white", edgecolor=ORANGE, hatch="///", lw=1.2)
        ax.text(i, a / 2, fix(a), ha="center", va="center", color="white"); ax.text(i, a + p / 2, fix(p), ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.5)); ax.text(i, a + p + 5, fix(M[h]["total"][0]) + "回", ha="center")
    ax.set_xticks(range(4)); ax.set_xticklabels(["1人", *[f"{h}人" for h in PEOPLE]]); ax.set_ylim(0, 345); ax.set_ylabel("見比べる回数（全員の合計）")
    ax.legend(handles=[Patch(color=BLUE, label="1人で全部"), Patch(color=ORANGE, label="別々に組を作る間"), Patch(facecolor="white", edgecolor=ORANGE, hatch="///", label="持ち寄ってから")], frameon=False, ncol=3, loc="upper center", fontsize=9.5)
    ax.set_title("人数が増えると別々の間の回数は減り、持ち寄ってからの回数が増える")
    save(fig, "a3795_inside.png", SRC + "。20,000回の平均")

    # 図3：取り出す順の決まりを変える
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for i, (n, _) in enumerate(RULES):
        for d, h, al in ((-.26, 2, 1), (0, 3, .7), (.26, 4, .45)):
            v = out["rules"][n][h]; c = BROWN if i == 3 else None
            ax[0].barh(i + d, v["left"][0], .24, color=c or GREEN, alpha=al); ax[0].text(v["left"][0] + .4, i + d, f"{h}人 {fix(v['left'][0])}", va="center", fontsize=8.5)
            ax[1].barh(i + d, v["total_pct"][0], .24, color=c or ORANGE, alpha=al); ax[1].text(v["total_pct"][0] + 1.5, i + d, f"{h}人 {fix(v['total_pct'][0])}", va="center", fontsize=8.5)
    ax[0].set_yticks(range(4)); ax[0].set_yticklabels([n for n, _ in RULES]); ax[0].invert_yaxis(); ax[0].set_xlim(0, 47); ax[0].set_xlabel("手もとに相手のない靴下（枚）")
    ax[1].axvline(100, color=INK, ls=":", lw=1); ax[1].set_xlim(0, 192); ax[1].set_xlabel("見比べる回数の合計（同じ決まりで1人のときの%）")
    fig.legend(handles=[Patch(color=GREEN, label="相手のない靴下"), Patch(color=ORANGE, label="見比べる回数の合計"), Patch(color=BROWN, label="3人のときがいちばん少ない例"), Line2D([], [], color=INK, ls=":", label="100%")], frameon=False, ncol=4, loc="lower center", fontsize=9.5, bbox_to_anchor=(.5, -.07))
    fig.suptitle("数えた4通りの取り出す順では、どれも合計は1人より多い", y=.98)
    save(fig, "a3795_rules.png", SRC + "。20,000回の平均。色の濃い順に2人・3人・4人", y=-.09)


if __name__ == "__main__":
    main()
