"""3248 道が分かる割合を全部の角で平均して歩数を見込むと、人の多い角に16枚を置いた会場の本当の平均とは何歩ずれるか（案内板の置き場所）

見込みも本当の側も、角ごとの割合を決めたあとは連立の式で出す。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_net, turn, know_with, mean_steps, mean_passes, walk, busy_order, make_field, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, SIDE, KNOW, BOARD, BOARDS, PLACES, START, GOAL, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE)

NO = 3248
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


COUNTS2 = (4, 8, 16, 32, 48)                # 板の枚数


def even_steps(net, share):
    """どの角でも道が分かる割合が share の会場の、歩数の平均［割合の数］"""
    share = np.atleast_1d(share)
    return mean_steps(net, turn(net, np.repeat(share[:, None], SIDE * SIDE, 1)))[:, START]


def plain(m):
    """63か所の角の割合を、そのまま平均した値"""
    return (m * BOARD + (GOAL - m) * KNOW) / GOAL


def ways(net, corners, seen):
    """1つの置き方（たくさんあれば平均）の、本当の歩数と3通りの見込み"""
    k = know_with(corners); real = steps_of(net, corners); a = plain(corners.shape[1]); e = float(even_steps(net, a)[0])
    w = {"by_record": np.broadcast_to(seen, k.shape), "by_passes_after": mean_passes(net, turn(net, k))}; r = {"real": float(real.mean()), "plain_share_pct": 100 * a, "plain": e, "plain_minus_real": e - float(real.mean())}
    for nm, v in w.items():
        s = (v * k).sum(1) / v.sum(1); q = even_steps(net, s); r.update({nm + "_share_pct": float(100 * s.mean()), nm: float(q.mean()), nm + "_minus_real": float((q - real).mean())})
    return r, real


def main():
    out = {"field_check": check_field()}; net = make_net(); F = make_field(); seen = F["seen"][0]; top = busy_order(seen); z = float(steps_of(net, NONE)[0])
    sets = {"busy": top[:, :BOARDS], "near_goal": nearest(GOAL, BOARDS), "random": F["order"][:, :BOARDS], "near_entrance": nearest(START, BOARDS), "least_busy": top[:, ::-1][:, :BOARDS]}
    out["placing"] = {}; real = {}
    for nm, c in sets.items():
        out["placing"][nm], real[nm] = ways(net, c, seen)
    R = out["placing"]; e = R["busy"]["plain"]; m = band(real["random"])
    out["main"] = {**R["busy"], "steps0": z, "cut_real": z - R["busy"]["real"], "cut_plain": z - e}
    out["random"] = {"real": m, "plain_minus_real": [e - m[0], e - m[2], e - m[1]], "p10": float(q_inv(real["random"], .1)), "p90": float(q_inv(real["random"], .9)), "plain_over_real_pct": float(100 * (e > real["random"]).mean())}
    out["counts"] = []
    for n in COUNTS2:
        q = float(even_steps(net, plain(n))[0]); b = float(steps_of(net, top[:, :n])[0]); r = band(steps_of(net, F["order"][:, :n]))
        out["counts"].append({"boards": n, "plain_share_pct": 100 * plain(n), "plain": q, "busy": b, "busy_diff": q - b, "random": r[0], "random_diff": q - r[0], "random_diff_lo": q - r[2], "random_diff_hi": q - r[1]})
    out["remake"] = []
    for s in REMAKE:
        G = make_field(s); v, _ = ways(net, busy_order(G["seen"][0])[:, :BOARDS], G["seen"][0]); out["remake"].append({"seed": s, **{k: v[k] for k in ("real", "plain_minus_real", "by_record_minus_real", "by_passes_after_minus_real")}, "random_diff": e - float(steps_of(net, G["order"][:, :BOARDS]).mean())})
    out["remake_range"] = {k: span([q[k] for q in out["remake"]]) for k in out["remake"][0] if k != "seed"}
    x, _ = walk(net, turn(net, know_with(top[:, :BOARDS])), 20000, np.random.default_rng([NO])); out["walk_check"] = {"walk": band(x), "formula": R["busy"]["real"]}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "placing.csv", [{"placing": k, **v} for k, v in R.items()]); write_csv(DATA / "by_boards.csv", out["counts"])

    # ---- 図1：置き方ごとの本当の平均と見込み ----
    look = {"busy": ("人の多く通る\n角から", ORANGE, ORANGE), "near_goal": ("目的の所の手前\nにまとめる", PURPLE, PURPLE), "random": ("でたらめな角", BLUE, BLUE), "near_entrance": ("入口の近くに\nまとめる", GREEN, GREEN), "least_busy": ("人の少ない\n角から", "white", ORANGE)}
    fig, ax = plt.subplots(figsize=(9.4, 5)); ax.bar(0, e, width=.6, color=LIGHT, edgecolor=INK, lw=.9); ax.text(0, e + .4, show(e), ha="center", fontsize=11)
    for i, (k, (nm, col, ec)) in enumerate(look.items()):
        v = R[k]["real"]; ax.bar(i + 1, v, width=.6, color=col, edgecolor=ec, lw=1.4 if col == "white" else .9); ax.text(i + 1, max(v, e) + .4, f"{show(v)}\n（ずれ {show(R[k]['plain_minus_real'], sign=True)}）", ha="center", fontsize=10.5)
    ax.axhline(e, color=INK, ls=":", lw=1.2); ax.set_xticks(range(6)); ax.set_xticklabels(["割合を平均した\n見込み"] + [q[0] for q in look.values()]); ax.set_ylim(0, 27); ax.set_ylabel("平均の歩数（歩）")
    ax.set_title("同じ16枚でも、見込みより少ない置き方と多い置き方がある")
    save(fig, f"a{NO}_by_placing.png", SRC + "点線は見込みの高さ。ずれ＝見込み−本当の平均", y=-.05)

    # ---- 図2：枚数ごとのずれ ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True)
    for ax, k, tt in zip(axs, ("busy", "random"), ("人の多く通る角から置く", "でたらめな角に置く（10,000通りの平均）")):
        for i, q in enumerate(out["counts"]):
            d = q[k + "_diff"]; ax.bar(i, d, width=.58, facecolor="white", edgecolor=INK, lw=1.2); ax.text(i, d + (.05 if d > 0 else -.14), show(d, sign=True), ha="center", fontsize=11)
        ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(range(5)); ax.set_xticklabels([f"{n}枚" for n in COUNTS2]); ax.set_title(tt, fontsize=12); ax.set_xlabel("板の枚数")
    axs[0].set_ylim(-.55, 1.65); axs[0].set_ylabel("ずれ（見込み−本当の平均、歩）"); fig.suptitle("人の多い角に置いても、4枚なら見込みの方が少ない", fontsize=13, y=1.0); fig.tight_layout()
    save(fig, f"a{NO}_by_boards.png", SRC + "プラスは、見込みの方が歩数が多い")

    # ---- 図3：平均の取り方 ----
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.6), sharey=True); nm3 = (("plain", "63か所を\nそのまま平均"), ("by_record", "板を置く前の記録\nの回数で重み"), ("by_passes_after", "板を置いた後の\n回数で重み"))
    for ax, k, col, tt in zip(axs, ("busy", "near_entrance"), (ORANGE, GREEN), ("人の多く通る角に16枚", "入口の近くにまとめて16枚")):
        ax.bar(0, R[k]["real"], width=.6, color=col); ax.text(0, R[k]["real"] + .4, show(R[k]["real"]), ha="center", fontsize=11)
        for i, (q, _) in enumerate(nm3):
            ax.bar(i + 1, R[k][q], width=.6, color=LIGHT, edgecolor=INK, lw=.9); ax.text(i + 1, max(R[k][q], R[k]["real"]) + .4, f"{show(R[k][q])}\n（{show(R[k][q + '_minus_real'], sign=True)}）", ha="center", fontsize=10.5)
        ax.axhline(R[k]["real"], color=INK, ls=":", lw=1.2); ax.set_xticks(range(4)); ax.set_xticklabels(["本当の平均"] + [q[1] for q in nm3], fontsize=9.5); ax.set_title(tt, fontsize=12)
    axs[0].set_ylim(0, 28); axs[0].set_ylabel("平均の歩数（歩）")
    fig.legend(handles=[Patch(color=ORANGE, label="人の多く通る角の本当の平均"), Patch(color=GREEN, label="入口側の本当の平均"), Patch(facecolor=LIGHT, edgecolor=INK, label="割合を平均した見込み")], frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(.5, .95))
    fig.suptitle("回数で重みを付けると、人の多い角では近づき、入口側では遠ざかる", fontsize=13, y=1.0); fig.tight_layout(rect=(0, 0, 1, .94))
    save(fig, f"a{NO}_ways_to_average.png", SRC + "かっこの中は、見込み−本当の平均。点線は本当の平均の高さ")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
