"""3245 板のない角でも7割が道を分かる会場では、6割の会場にくらべて、同じ16枚で縮む歩数は何割減るか（案内板の置き場所）

置き方は6割の会場と7割の会場で同じものを使い、歩数の平均は連立の式で出す。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_net, turn, know_with, mean_steps, mean_passes, walk, busy_order, make_field, mean_band, ratio_boot, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, SIDE, KNOW, BOARD, BOARDS, PLACES, START, GOAL, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE)

NO = 3245
NONE = np.empty((1, 0), int)                # 板を置かない置き方
REMAKE = (323701, 323702, 323703, 323704, 323705)      # 場を作り直すときの種
SRC = "出典：作成者が置いた架空の会場（乱数の種 3237）。"


def show(v, nd=2, sign=False):
    """図の数字（四捨五入）"""
    s = f"{round_half_up(abs(v), nd):.{nd}f}"
    return ("−" if v < 0 and float(s) else "+" if sign and float(s) else "") + s


def band(v):
    """値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def span(v):
    """［いちばん小さい, いちばん大きい］"""
    return [float(min(v)), float(max(v))]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def steps_of(net, corners, start=START, base=KNOW, board=BOARD):
    """板を置いた角ごとの、入口 start から出た人の歩数の平均［置き方］。連立の式で解く"""
    return mean_steps(net, turn(net, know_with(corners, board, base, len(net["far"]))))[:, start]


def order_of(seed):
    """でたらめな置き方ごとの角の順［置き方×63］"""
    return np.random.default_rng([seed, 0]).random((PLACES, SIDE * SIDE - 1)).argsort(1)


def nearest(frm, m):
    """角 frm に近い順に m か所を取る選び方を全部並べる（最後の歩数の角は一部しか取れないので、その取り方の全部）"""
    a = np.arange(SIDE * SIDE); d = abs(a % SIDE - frm % SIDE) + abs(a // SIDE - frm // SIDE); d[GOAL] = 99
    line = np.sort(d)[m - 1]; first = np.nonzero(d < line)[0].tolist()
    return np.array([first + list(t) for t in itertools.combinations(np.nonzero(d == line)[0].tolist(), m - len(first))])


CLEAR = 0.70                                # もともと分かりやすい会場で、板のない角の道が分かる割合
BASES = (.4, .5, .6, .7, .8, .9)


def gains(net, corners, start=START, board=BOARD, bases=(KNOW, CLEAR)):
    """縮む歩数［もとの割合×置き方］"""
    return np.array([steps_of(net, NONE, start, b, board)[0] - steps_of(net, corners, start, b, board) for b in bases])


def less(g):
    """縮む歩数が何%減るか。平均どうしで比べる"""
    return float(100 * (1 - g[1].mean() / g[0].mean()))


def by_rise(board=BOARD, bases=(KNOW, CLEAR)):
    """板で上がる割合だけで見込む減り（%）"""
    return 100 * (1 - (board - bases[1]) / (board - bases[0]))


def split_gain(net, corners, base):
    """縮む歩数を3つの積に分ける：板で上がる割合×板のある角を通る回数×1回分の差。
    1回分の差＝板のない会場で、その角から先の歩数が、道が分からないときに分かるときより何歩多いか。3つの積は縮む歩数にぴったり等しい"""
    E = mean_steps(net, turn(net, know_with(NONE, base=base)))[0]; lost = ((net["any"] - net["near"]) * E[net["to"]]).sum(1)
    v = np.take_along_axis(mean_passes(net, turn(net, know_with(corners, base=base))), corners, 1)
    return {"rise": BOARD - base, "passes": float(v.sum(1).mean()), "steps_per_pass": float((v * lost[corners]).sum(1).mean() / v.sum(1).mean()), "gain": float(((BOARD - base) * v * lost[corners]).sum(1).mean())}


def one_board(board=BOARD, side=SIDE, goals=None):
    """目的の所・板1枚の角・入口を総当たりにして、減りがいちばん小さい組を出す（1枚で縮む歩数が0の組は比べられないので外す）"""
    n = side * side; low, count, under = None, 0, 0
    for goal in range(n) if goals is None else goals:
        net = make_net(goal, side); c = np.array([k for k in range(n) if k != goal])[:, None]; g = []
        for b in (KNOW, CLEAR):
            g.append(mean_steps(net, turn(net, know_with(NONE, board, b, n))) - mean_steps(net, turn(net, know_with(c, board, b, n))))
        ok = g[0] > 1e-9; r = np.where(ok, 100 * (1 - g[1] / np.where(ok, g[0], 1)), np.nan); count += int(ok.sum()); under += int((r[ok] < by_rise(board)).sum())
        i, s = np.argwhere(r <= np.nanmin(r) + 1e-9)[0]      # 折り返しで同じ値になる組は、番号の小さい方を取る
        if low is None or r[i, s] < low["less_pct"] - 1e-9:
            low = {"less_pct": float(r[i, s]), "goal": goal, "board": int(c[i, 0]), "start": int(s), "gain60": float(g[0][i, s]), "gain70": float(g[1][i, s])}
    return {"by_rise": by_rise(board), "cases": count, "cases_under_by_rise": under, "low": low}


def swap_search(net):
    """減りが小さくなるように、16枚を1枚ずつ別の角と入れかえ、これ以上小さくならない所まで進める（入口側の置き方から始める）"""
    c = nearest(START, BOARDS)[0].tolist(); best = less(gains(net, np.array([c])))
    while True:
        C = np.array([c[:i] + [k] + c[i + 1:] for i in range(BOARDS) for k in range(GOAL) if k not in c]); g = gains(net, C); r = 100 * (1 - g[1] / g[0]); j = int(r.argmin())
        if r[j] >= best - 1e-9:
            return {"corners": sorted(int(k) for k in c), "less_pct": best}
        best = float(r[j]); c = C[j].tolist()


def main():
    out = {"field_check": check_field()}; net = make_net(); order = order_of(FIELD_SEED); o = order[:, :BOARDS]
    g = gains(net, o); r = ratio_boot(g[1], g[0]); each = 100 * (1 - g[1] / g[0])
    out["main"] = {"steps0": {"60": float(steps_of(net, NONE)[0]), "70": float(steps_of(net, NONE, base=CLEAR)[0])}, "gain60": band(g[0]), "gain70": band(g[1]), "less_pct": [100 * (1 - x) for x in (r[0], r[2], r[1])], "by_rise_pct": by_rise(), "gain70_by_rise": float(g[0].mean() * (BOARD - CLEAR) / (BOARD - KNOW)),
                   "each_place_less_pct": {"min": float(each.min()), "p10": float(q_inv(each, .1)), "p90": float(q_inv(each, .9)), "max": float(each.max())}}
    a, b = split_gain(net, o, KNOW), split_gain(net, o, CLEAR); out["split"] = {"60": a, "70": b, "ratio": {k: b[k] / a[k] for k in a}}
    out["by_know"] = []
    for k in BASES:
        z = float(steps_of(net, NONE, base=k)[0]); v = z - steps_of(net, o, base=k); m = float(v.mean()); out["by_know"].append({"know": k, "steps0": z, "gain": m, "gain_lo": band(v)[1], "gain_hi": band(v)[2], "pct_of_all": 100 * m / z, "pct_of_over14": 100 * m / (z - 14)})
    top = busy_order(make_field(places=1)["seen"][0])
    out["placing"] = {}
    for name, c in (("random", o), ("busy", top[:, :BOARDS]), ("near_goal", nearest(GOAL, BOARDS)), ("near_entrance", nearest(START, BOARDS)), ("least_busy", top[:, ::-1][:, :BOARDS])):
        v = gains(net, c); out["placing"][name] = {"gain60": float(v[0].mean()), "gain70": float(v[1].mean()), "less_pct": less(v)}
    out["board_know"] = {str(int(round(100 * b))): {"gain60": float(v[0].mean()), "gain70": float(v[1].mean()), "less_pct": less(v), "by_rise_pct": by_rise(b)} for b in (.8, .95, 1.) for v in [gains(net, o, board=b)]}
    out["counts"] = {str(m): less(gains(net, order[:, :m])) for m in (1, 2, 4, 8, 16, 32, 48)}; out["counts"]["63"] = less(gains(net, np.arange(GOAL)[None]))
    out["other_pairs"] = {f"{int(round(100 * a))}_{int(round(100 * b))}": {"less_pct": less(gains(net, o, bases=(a, b))), "less_pct_near_entrance": less(gains(net, nearest(START, BOARDS), bases=(a, b))), "by_rise_pct": by_rise(bases=(a, b))} for a, b in ((.4, .5), (.5, .6), (.7, .8), (.8, .9))}
    away = net["away"].copy(); no = away.sum(1) == 0; away = np.where(no[:, None], net["near"], away); v = []
    for b in (KNOW, CLEAR):
        f = lambda c: mean_steps(net, (lambda k: k * net["near"] + (1 - k) * away)(know_with(c, base=b)[..., None]))[:, START]; v.append(f(NONE)[0] - f(o))
    out["always_away"] = {"gain60": float(v[0].mean()), "gain70": float(v[1].mean()), "less_pct": less(np.array(v))}
    out["one_board"] = {str(int(round(100 * b))): one_board(b) for b in (.8, .95, 1.)}
    out["one_board_side"] = {str(n): one_board(side=n, goals=(n * n - 1,)) for n in (5, 10)}
    out["swap_search"] = swap_search(net)
    out["remake"] = [{"seed": s, "gain60": float(v[0].mean()), "gain70": float(v[1].mean()), "less_pct": less(v)} for s in REMAKE for v in [gains(net, order_of(s)[:, :BOARDS])]]
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in ("gain60", "gain70", "less_pct")}
    out["walk_check"] = {}
    for i, (name, c) in enumerate((("none", NONE), ("busy", top[:, :BOARDS]))):
        x, _ = walk(net, turn(net, know_with(c, base=CLEAR)), 20000, np.random.default_rng([NO, i])); out["walk_check"][name] = {"walk": band(x), "formula": float(steps_of(net, c, base=CLEAR)[0])}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "placing.csv", [{"placing": k, **v} for k, v in out["placing"].items()]); write_csv(DATA / "by_know.csv", out["by_know"])

    # ---- 図1：縮む歩数 ----
    M = out["main"]; fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (v, col, ec) in enumerate(((M["gain60"], BLUE, None), (M["gain70"], BLUE, None), ([M["gain70_by_rise"]], LIGHT, INK))):
        ax.bar(i, v[0], width=.56, color=col, edgecolor=ec, lw=.9, label={0: "でたらめに16枚（10,000通りの平均）", 2: "板で上がる割合だけで出す見込み"}.get(i)); ax.text(i, v[-1] + .05, show(v[0]) + "歩", ha="center", fontsize=11.5)
        if len(v) > 1: ax.plot([i, i], v[1:], color=INK, lw=1.4)
    ax.set_xticks(range(3)); ax.set_xticklabels(("6割が分かる会場", "7割が分かる会場", "7割が分かる会場\n（見込み）")); ax.set_ylim(0, 3.4); ax.set_ylabel("16枚で縮む歩数（歩）"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title(f"16枚で縮む歩数は、この場では{show(M['less_pct'][0], 1)}%減る（見込みは{show(M['by_rise_pct'], 1)}%減）")
    save(fig, f"a{NO}_gain_60_70.png", SRC + "細い縦線は平均の95%の幅", y=-.05)

    # ---- 図2：置き方ごとの減り ----
    rows = [("上がる割合での見込み", M["by_rise_pct"], LIGHT, INK), ("入口の近くにまとめる", out["placing"]["near_entrance"]["less_pct"], GREEN, GREEN), ("人の多く通る角から", out["placing"]["busy"]["less_pct"], ORANGE, ORANGE), ("目的の所の手前にまとめる", out["placing"]["near_goal"]["less_pct"], PURPLE, PURPLE), ("でたらめな角", out["placing"]["random"]["less_pct"], BLUE, BLUE), ("人の少ない角から", out["placing"]["least_busy"]["less_pct"], "white", ORANGE)]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, (nm, v, col, ec) in enumerate(rows):
        y = len(rows) - 1 - i; ax.barh(y, v, height=.6, color=col, edgecolor=ec, lw=1.4 if col == "white" else .9); ax.text(v + .6, y, show(v, 1) + "%", va="center", fontsize=11)
    ax.axvline(M["by_rise_pct"], color=INK, ls=":", lw=1.2); ax.set_yticks(range(len(rows))); ax.set_yticklabels([q[0] for q in rows][::-1]); ax.set_xlim(0, 56); ax.set_xlabel("7割の会場で、縮む歩数が6割の会場より何%減るか（どれも16枚）")
    ax.set_title("5つの置き方とも、上がる割合での見込みより多く減る"); fig.subplots_adjust(left=.28)
    save(fig, f"a{NO}_by_placing.png", SRC + "点線は見込みの位置", y=-.04)

    # ---- 図3：もとの割合と、割合の物差し ----
    K = out["by_know"]; x = [100 * e["know"] for e in K]; fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.5))
    ax[0].plot(x, [e["gain"] for e in K], "-o", color=BLUE, label="でたらめに16枚")
    for a, e in zip(x, K): ax[0].text(a + 1, e["gain"] + .2, show(e["gain"]), fontsize=10)
    ax[0].set_ylim(0, 9); ax[0].set_ylabel("16枚で縮む歩数（歩）"); ax[0].set_title("縮む歩数", fontsize=12); ax[0].legend(frameon=False, fontsize=10)
    ax[1].plot(x, [e["pct_of_over14"] for e in K], "--^", color=BLUE, label="最短14歩を超えた分に対して"); ax[1].plot(x, [e["pct_of_all"] for e in K], "-o", color=BLUE, label="板なしの歩数に対して")
    for k in ("pct_of_over14", "pct_of_all"):
        for a, e in zip(x, K): ax[1].text(a + 1, e[k] + 1, show(e[k], 1), fontsize=9.5)
    ax[1].set_ylim(0, 56); ax[1].set_ylabel("縮む割合（%）"); ax[1].set_title("縮む割合", fontsize=12); ax[1].legend(frameon=False, fontsize=10, loc="upper right")
    for q in ax: q.set_xlim(37, 97); q.set_xticks(x); q.set_xlabel("板のない角で道が分かる割合（%）")
    fig.suptitle("6割から7割への減りは、歩数で見ると大きく、超えた分の割合で見ると小さい", fontsize=13, y=1.0); fig.tight_layout()
    save(fig, f"a{NO}_by_know.png", SRC + "10,000通りの平均")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
