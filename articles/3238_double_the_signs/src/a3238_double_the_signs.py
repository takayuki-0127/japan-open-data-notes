"""3238 でたらめな角に置く板を8枚・16枚・32枚と倍にしていくと、縮む歩数も倍ずつになるか（案内板の置き場所）

1つの置き方の歩数は式で解く。でたらめな置き方10,000通りの散らばりと、置く順を変えたときの倍を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_net, know_with, turn, mean_steps, walk, busy_order, make_field, mean_band, ratio_boot, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, KNOW, BOARD, START, COUNTS, PLACES, DATA, RES, BLUE, ORANGE, INK)

NO = 3238
REMAKE = (323701, 323702, 323703, 323704, 323705)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
FEW, CURVE, MANY = 3000, 1000, 20000                    # 置き方を変える確かめ・枚数の曲線の置き方の数、歩かせる人数
NONE = np.empty((1, 0), int)                            # 板なし
NET = make_net()


def show(v, nd=2):
    """図の数字（四捨五入。割合の計算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3237）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def steps_at(corners, net=NET, start=START, base=KNOW, board=BOARD):
    """板を corners［置き方×枚数］に置いたときの、入口から着くまでの歩数の平均［置き方］（式で解く）"""
    return mean_steps(net, turn(net, know_with(corners, board, base, len(net["far"]))))[:, start]


def orders(seed):
    """でたらめな置き方の角の順（共通の場と同じ引き方）"""
    return np.random.default_rng([seed, 0]).random((PLACES, 63)).argsort(1)


def cuts(order, e0, **k):
    """8・16・32枚で縮む歩数［置き方］"""
    return {m: e0 - steps_at(order[:, :m], **k) for m in COUNTS}


def look(d):
    """縮む歩数の平均・倍・置き方ごとの違い"""
    r = d[16] / d[8]
    return {"cut": {str(m): mean_band(d[m]) for m in COUNTS}, "cut_10_90": {str(m): [float(q_inv(d[m], q)) for q in (.1, .9)] for m in COUNTS},
            "times_8_16": ratio_boot(d[16], d[8]), "times_16_32": ratio_boot(d[32], d[16]), "times_8_32": ratio_boot(d[32], d[8]),
            "under2_8_16_pct": [100 * v for v in mean_band(d[16] < 2 * d[8])], "under2_16_32_pct": [100 * v for v in mean_band(d[32] < 2 * d[16])],
            "each_times_8_16_10_50_90": [float(q_inv(r, q)) for q in (.1, .5, .9)], "each_times_16_32_10_50_90": [float(q_inv(d[32] / d[16], q)) for q in (.1, .5, .9)]}


def three(c):
    """縮む歩数3つ（8・16・32枚）と倍2つ"""
    return {"cut8": float(c[0]), "cut16": float(c[1]), "cut32": float(c[2]), "times_8_16": float(c[1] / c[0]), "times_16_32": float(c[2] / c[1])}


def away_cut(o):
    """道が分からない人が必ず遠ざかる置き方での、縮む歩数の平均"""
    a = NET["away"]; other = np.where((a.sum(1) == 0)[:, None], NET["near"], a)
    f = lambda c: (lambda k: mean_steps(NET, k * NET["near"] + (1 - k) * other)[:, START].mean())(know_with(c)[..., None])
    z = f(NONE); return [z - f(o[:, :m]) for m in COUNTS]


def main():
    out = {"field_check": check_field()}; e0 = float(steps_at(NONE)[0]); F = make_field(places=PLACES); o = F["order"]; d = cuts(o, e0)
    out["steps0"] = e0; out["cut_all63"] = float(e0 - steps_at(np.arange(63)[None])[0]); out["random"] = look(d)
    top = busy_order(F["seen"][0]); low = top[:, ::-1]
    out["busy"] = three([e0 - steps_at(top[:, :m])[0] for m in COUNTS]); out["least"] = {**three([e0 - steps_at(low[:, :m])[0] for m in COUNTS]), "corners32": low[0, :32].tolist()}
    out["remake"] = []
    for s in REMAKE:
        r = look(cuts(orders(s), e0)); t = busy_order(make_field(s, places=2)["seen"][0]); lo = three([e0 - steps_at(t[:, ::-1][:, :m])[0] for m in COUNTS]); bu = three([e0 - steps_at(t[:, :m])[0] for m in COUNTS])
        out["remake"].append({"seed": s, **{f"cut{m}": r["cut"][str(m)][0] for m in COUNTS}, "times_8_16": r["times_8_16"][0], "times_16_32": r["times_16_32"][0], "times_8_32": r["times_8_32"][0], "under2_8_16_pct": r["under2_8_16_pct"][0],
                              "least_8_16": lo["times_8_16"], "least_16_32": lo["times_16_32"], "busy_8_16": bu["times_8_16"], "busy_16_32": bu["times_16_32"]})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in out["remake"][0] if k != "seed"}
    q = o[:FEW]; out["cases"] = [{"case": "主な置き方（でたらめ）", **three([d[m].mean() for m in COUNTS])}]
    for kn in (.4, .7, .8):
        z = float(steps_at(NONE, base=kn)[0]); out["cases"].append({"case": f"道が分かる割合{round(100 * kn)}%", **three([z - steps_at(q[:, :m], base=kn).mean() for m in COUNTS])})
    out["cases"].append({"case": "分からない人は必ず遠ざかる", **three(away_cut(q))})
    out["cases"] += [{"case": "人の多い角から置く", **out["busy"]}, {"case": "人の少ない角から置く", **{k: v for k, v in out["least"].items() if k != "corners32"}}]
    x = walk(NET, turn(NET, know_with(low[:, :16])), MANY, np.random.default_rng([NO]))[0]; out["walk_least16"] = {"walk": mean_band(x), "formula": float(steps_at(low[:, :16])[0])}
    ms = [m for m in range(0, 64)]; rnd = [e0 - steps_at(o[:CURVE, :m]) for m in ms]
    curve = [{"boards": m, "random": float(rnd[m].mean()), "random_q10": float(q_inv(rnd[m], .1)), "random_q90": float(q_inv(rnd[m], .9)), "busy": float(e0 - steps_at(top[:, :m])[0]), "least": float(e0 - steps_at(low[:, :m])[0])} for m in ms]
    curve[0].update(random=0.0, random_q10=0.0, random_q90=0.0, busy=0.0, least=0.0)
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", out["cases"]); write_csv(DATA / "cut_by_boards.csv", curve)
    each = d[16] / d[8]; edges = np.arange(1, 4.51, .1); h = np.histogram(np.clip(each, 1, 4.499), edges)[0] / 100
    write_csv(DATA / "each_times.csv", [{"from": float(a), "to": float(b), "pct": float(p)} for a, b, p in zip(edges[:-1], edges[1:], h)])

    # 図1：枚数と縮む歩数
    fig, ax = plt.subplots(figsize=(8.8, 5)); g = lambda k: [r[k] for r in curve]
    ax.fill_between(ms, g("random_q10"), g("random_q90"), color=BLUE, alpha=.15, lw=0, label="でたらめな置き方ごとの違い（10%点〜90%点）")
    ax.plot(ms, g("busy"), color=ORANGE, lw=2, label="人の多い角から置く"); ax.plot(ms, g("random"), color=BLUE, lw=2, label="でたらめな角に置く（平均）")
    ax.plot(ms, g("least"), color=ORANGE, lw=1.2, label="人の少ない角から置く")
    for m in COUNTS:
        ax.plot(m, out["busy"][f"cut{m}"], "o", color=ORANGE, ms=8); ax.plot(m, out["random"]["cut"][str(m)][0], "o", color=BLUE, ms=8); ax.plot(m, out["least"][f"cut{m}"], "o", mfc="white", mec=ORANGE, mew=1.6, ms=8)
        for v, dx, dy in ((out["busy"][f"cut{m}"], -.6, .32), (out["random"]["cut"][str(m)][0], .9, -.3), (out["least"][f"cut{m}"], .9, -.17 if m > 8 else .36)):
            ax.text(m + dx, v + dy, show(v), fontsize=9, ha="right" if dx < 0 else "left", va="center")
    ax.axhline(out["cut_all63"], color=INK, lw=1, ls=":"); ax.text(0, out["cut_all63"] + .1, f"63枚全部で{show(out['cut_all63'], 4)}歩", fontsize=9, va="bottom")
    ax.set_xlim(-1, 64); ax.set_ylim(0, 9.2); ax.set_xticks([0, 8, 16, 24, 32, 40, 48, 56, 63]); ax.set_xlabel("板の枚数"); ax.set_ylabel("板なしより縮む歩数"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("板を倍にしたときの縮み方は、置く順で形が変わる", fontsize=12); save(fig, f"a{NO}_cut_by_boards.png", SRC + "丸は8・16・32枚。でたらめの線と帯は1,000通り、丸は10,000通り")

    # 図2：置き方ごとの8→16枚の倍
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); ax.bar(edges[:-1], h, width=.092, align="edge", color=BLUE, label="でたらめな置き方10,000通り"); ax.axvline(2, color=INK, lw=1.2, ls=":")
    u = out["random"]["under2_8_16_pct"][0]; t = h.max() * 1.18; ax.set_ylim(0, t); ax.text(1.96, t * .97, f"2倍に届かない\n{show(u)}%", ha="right", va="top", fontsize=10); ax.text(2.04, t * .97, f"2倍以上\n{show(100 - u)}%", va="top", fontsize=10)
    ax.set_xlabel("16枚で縮む歩数は、同じ置き方の前から8枚の何倍か（右の端は4.4倍以上をまとめた）"); ax.set_ylabel("置き方の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("8枚から16枚に倍にしたときの倍は、置き方ごとに散らばる", fontsize=12); save(fig, f"a{NO}_each_times.png", SRC + "16枚の前半は8枚のときと同じ角")

    # 図3：置き方を変えたときの倍
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True); y = np.arange(len(out["cases"]))[::-1]
    for ax, k, ttl in ((axs[0], "times_8_16", "8枚→16枚"), (axs[1], "times_16_32", "16枚→32枚")):
        for yy, r in zip(y, out["cases"]):
            st = dict(color="white", edgecolor=ORANGE, lw=1.6) if "少ない" in r["case"] else dict(color=ORANGE if "多い" in r["case"] else BLUE)
            ax.barh(yy, r[k], height=.6, **st); ax.text(r[k] + .05 if r[k] > 2 else 2.06, yy, show(r[k], 4), va="center", fontsize=9)
        ax.axvline(2, color=INK, lw=1.2, ls=":"); ax.set_xlim(0, 4.2); ax.set_title(ttl, fontsize=11); ax.set_xlabel("縮む歩数は何倍か（点線は2倍）")
    axs[0].set_yticks(y); axs[0].set_yticklabels([r["case"] for r in out["cases"]], fontsize=9)
    axs[1].legend(handles=[Patch(color=BLUE, label="でたらめな角"), Patch(color=ORANGE, label="人の多い角から"), Patch(facecolor="white", edgecolor=ORANGE, label="人の少ない角から")], frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); save(fig, f"a{NO}_cases.png", SRC + "割合・動き方を変えた4つは3,000通りの平均どうしの倍")


if __name__ == "__main__":
    main()
