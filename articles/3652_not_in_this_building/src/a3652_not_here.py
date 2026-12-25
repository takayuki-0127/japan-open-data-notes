"""3652 建物の中にない見込みが2割のとき、全部の部屋を1回ずつ見て出なかったら、「ここにはない」見込みは何%になるか（なくし物の探し方）

答えは計算で決まる：ない見込み÷（ない見込み＋ある見込み×見落とす割合）。途中まで見たときと、見つけやすさが物ごとに違うときも並べ、20,000回で照らす。
"""
import csv, json
from common import *

REMAKE = (364501, 364502, 364503, 364504, 364505)      # 場を作り直す5通りの種
KINDS = (("主な場", "base"), ("弱い偏り", "flat"), ("強い偏り", "steep"), ("ありそうな部屋が近くに集まる", "cluster"),
         ("1回で5割", "find50"), ("20部屋が1列", "row"), ("40部屋", "rooms40"))


class Field:
    """共通の場と、置き方を1つだけ変えた場。p＝ありそうな割合、room＝物のある部屋、v＝見つかるかを決める値"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.seed, self.redo = seed, 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS)); self.n = self.cols * self.rows
        self.find = .5 if kind == "find50" else FIND; self.walk = walk_seconds(self.cols, self.rows)
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        if kind == "cluster":          # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely, self.edge = likely_order(self.p), edge_order(RUNS, self.n)

    def rng(self, art):
        """場面で引く乱数（作り直しでは別の並びを使う）"""
        return np.random.default_rng([art, 0] if not self.redo else [art, self.redo, 0])


def mins(x):
    """秒の列の平均と幅を、分で"""
    return mean_band(np.asarray(x) / 60)


def pc(x):
    """当てはまる回の割合と幅（%）"""
    return mean_band(np.asarray(x, float) * 100)


def span(rows, i=0):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    v = [r[i] if isinstance(r, (tuple, list)) else r for r in rows]; return [float(min(v)), float(max(v))]


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp); w.writerow(head)
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, (float, np.floating)) else x for x in r])


def finish(out, art):
    got = rounded(field_check()); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    json.dump(out, open(RES / f"a{art}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("field_check", out["field_check"]["all_equal"])


OUT = .2                       # 物が建物にない見込み（探す前）
MIXES = (("9割と5割が半々", ((.5, .9), (.5, .5))), ("必ず見つかる物が7割、決して見つからない物が3割", ((.7, 1.), (.3, 0.))))    # 物ごとの見つけやすさ。平均はどちらも70%


def post(miss, out=OUT):
    """探して出なかったあとの「ここにはない」見込み（%）。miss＝建物にあるのに、まだ見つかっていない見込み"""
    return 100 * out / (out + (1 - out) * miss)


def count(f):
    """20,000回で数える。建物にある回だけ、物が見つかりうる"""
    r = f.rng(3652); inside = r.random(RUNS) >= OUT; mix = r.random(RUNS); k = found_try(f.v, f.find); s = -np.sort(-f.p, 1)
    o = {"start": {"count": pc(~inside)}, "laps": {}, "mix": {n: {} for n, _ in MIXES}, "part": {"likely": {}, "edge": {}}}
    for lap in (1, 2, 3):
        none = ~((k <= lap) & inside); o["laps"][str(lap)] = {"count": pc(~inside[none]), "runs_not_found": int(none.sum()), "formula": post((1 - f.find) ** lap)}
        for n, parts in MIXES:
            find = np.where(mix < parts[0][0], parts[0][1], parts[1][1]); none = ~((f.v[:, :lap] < find[:, None]).any(1) & inside)
            o["mix"][n][str(lap)] = {"count": pc(~inside[none]), "formula": post(sum(w * (1 - d) ** lap for w, d in parts))}
    at = {"likely": (f.likely == f.room[:, None]).argmax(1), "edge": f.room}
    for top in range(1, f.n + 1):
        share = {"likely": s[:, :top].sum(1), "edge": f.p[:, :top].sum(1)}
        for n in at:
            none = ~(inside & (at[n] < top) & (f.v[:, 0] < f.find)); each = post(1 - f.find * share[n])
            o["part"][n][str(top)] = {"count": pc(~inside[none]), "runs_not_found": int(none.sum()), "formula": post(1 - f.find * share[n].mean()), "share_seen_pct": float(100 * share[n].mean())}
            if n == "likely":           # 割合の偏り方は回ごとに違う。その回の割合で計算した見込みの広がり
                o["part"][n][str(top)]["each_p10_p90"] = [float(q_inv(each, .1)), float(q_inv(each, .9))]
    return o


def main():
    f = Field(); out = count(f); inside = f.rng(3652).random(RUNS) >= OUT
    # 別の作り：1回分ずつ、1部屋ずつ見て、1回りで出なかった回の「ない」を数える
    lost = none = 0
    for i in range(RUNS):
        hit = False
        for r in f.likely[i]:
            if inside[i] and r == f.room[i] and f.v[i, 0] < f.find:
                hit = True
        none += not hit; lost += not hit and not inside[i]
    out["one_by_one_equal"] = none == out["laps"]["1"]["runs_not_found"] and abs(100 * lost / none - out["laps"]["1"]["count"][0]) < 1e-9; out["one_by_one"] = [int(none), int(lost)]
    out["by_start"] = {str(a): [post((1 - FIND) ** n, a) for n in (1, 2, 3)] for a in (.05, .1, .2, .3, .5)}
    out["by_find"] = {str(d): [post((1 - d) ** n) for n in (1, 2, 3)] for d in (.3, .5, .7, .9)}
    out["kinds"] = {n: {"lap1": g["laps"]["1"], **{f"{w}{t}": g["part"][w][t] for w in ("likely", "edge") for t in ("5", "10")}} for n, kd in KINDS for g in [count(Field(kd))]}
    re = [count(Field(seed=s)) for s in REMAKE]
    out["remake"] = {**{f"lap{n}": span([r["laps"][n]["count"] for r in re]) for n in "123"}, **{f"{w}{t}": span([r["part"][w][t]["count"] for r in re]) for w in ("likely", "edge") for t in ("5", "10", "15")},
                     **{f"{m}・{n}回り": span([r["mix"][m][n]["count"] for r in re]) for m, _ in MIXES for n in "123"}}
    P = out["part"]; write_csv(DATA / "by_rooms_seen.csv", ["rooms_seen", *(f"{w}_{k}" for w in P for k in ("count_pct", "count_low", "count_high", "formula_pct"))], [[t, *(x for w in P for x in (*P[w][str(t)]["count"], P[w][str(t)]["formula"]))] for t in range(1, 21)])
    write_csv(DATA / "by_start_and_find.csv", ["changed", "value_pct", "lap1_pct", "lap2_pct", "lap3_pct"], [["ない見込み", float(a) * 100, *v] for a, v in out["by_start"].items()] + [["見つかる割合", float(a) * 100, *v] for a, v in out["by_find"].items()])
    write_csv(RES / "cases.csv", ["case", "measure", "count_pct", "low", "high", "formula_pct"], [[n, k, *v["count"], v["formula"]] for n, d in out["kinds"].items() for k, v in d.items()])

    src = "出典：作成者が置いた架空のデータ（記事3652）。架空の20部屋、20,000回。"
    # 図1：回った数と「ここにはない」見込み
    fig, ax = plt.subplots(figsize=(8.2, 4.7)); v = [out["start"]["count"], *(out["laps"][n]["count"] for n in "123")]; y = [100 * OUT, *(out["laps"][n]["formula"] for n in "123")]
    ax.bar(range(4), [r[0] for r in v], .6, color=[GRAY] + [BLUE] * 3); ax.errorbar(range(4), [r[0] for r in v], yerr=[[r[0] - r[1] for r in v], [r[2] - r[0] for r in v]], fmt="none", ecolor=INK, capsize=4, lw=1)
    for i, (a, b) in enumerate(zip(y, v)):
        ax.plot([i - .4, i + .4], [a, a], ":", color=INK, lw=2); ax.text(i, max(a, b[2]) + 2, f"計算 {round_half_up(a, 2):.2f}%\n数えた {round_half_up(b[0], 2):.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(4), ["探す前", "1回り見て\n出なかった", "2回り見て\n出なかった", "3回り見て\n出なかった"]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("「ここにはない」見込み（%）")
    ax.set_title("ない見込み2割の場では、1回り見ても半分に届かない"); ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Line2D([], [], ls=":", color=INK, lw=2)], ["数えた値", "計算の値"], frameon=False, loc="upper left"); save(fig, "a3652_by_laps.png", src + "ない見込み2割、1回見て見つかる割合70%。線は、数えた値の幅")
    # 図2：途中まで見たとき
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); x = range(1, 21); L = [P["likely"][str(t)] for t in x]
    ax.fill_between(x, [r["each_p10_p90"][0] for r in L], [r["each_p10_p90"][1] for r in L], color=LIGHT, alpha=.55, lw=0, label="ありそうな順：回ごとの計算の値の10〜90%点")
    for w, c, n, mk in (("likely", BLUE, "ありそうな順に見る（数えた値）", "o"), ("edge", GREEN, "端から順に見る（数えた値）", "s")):
        ax.plot(x, [P[w][str(t)]["count"][0] for t in x], mk, color=c, ms=5.5, label=n); ax.plot(x, [P[w][str(t)]["formula"] for t in x], ":", color=INK, lw=1.3, label="計算の値" if w == "edge" else None)
    ax.set(xlim=(0, 20.6), ylim=(0, 60), xlabel="見て出なかった部屋の数", ylabel="「ここにはない」見込み（%）"); ax.set_xticks([1, 5, 10, 15, 20]); ax.axhline(20, color=GRAY, lw=1, ls="--"); ax.text(20.5, 17, "探す前 20%", ha="right", fontsize=9.5)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5); ax.set_title("同じ数でも、ありそうな所から見たほうが早く上がる"); save(fig, "a3652_part_way.png", src)
    # 図3：見つけやすさが物ごとに違うとき
    fig, ax = plt.subplots(figsize=(8.4, 4.7)); S = [("どの物も7割", out["laps"], BLUE, None), *((n, out["mix"][n], ORANGE, h) for (n, _), h in zip(MIXES, (None, "///")))]
    for j, (n, d, c, h) in enumerate(S):
        for i, lap in enumerate("123"):
            a = i + (j - 1) * .27; r = d[lap]["count"]; ax.bar(a, r[0], .25, facecolor="white" if h else c, edgecolor=c, hatch=h, lw=1.2, label=n if i == 0 else None); q = d[lap]["formula"]
            ax.plot([a - .125, a + .125], [q, q], ":", color=INK, lw=1.8); ax.text(a, max(r[0], q) + 1.5, f"{round_half_up(q, 2):.2f}", ha="center", fontsize=9)
    ax.plot([], [], ":", color=INK, lw=1.8, label="計算の値（数字も計算の値）"); ax.set_xticks(range(3), ["1回り", "2回り", "3回り"]); ax.set_ylim(0, 132); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("「ここにはない」見込み（%）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=1)
    ax.set_title("平均が同じ7割でも、見落とす物が決まっていると上がらない"); save(fig, "a3652_uneven_items.png", src + "棒は数えた値。1回見て見つかる割合は、平均ではどれも70%")
    finish(out, 3652)


if __name__ == "__main__":
    main()
