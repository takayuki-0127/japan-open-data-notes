"""3247 20人の歩いた記録で人の多い角を選んで16枚を置くと、2,000人の記録で選んだときより、平均の歩数は何歩多いか（案内板の置き場所）

記録を何回も取り直し、記録ごとに角を選ぶ。選んだあとの歩数の平均は連立の式で出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_net, turn, know_with, mean_steps, mean_passes, walk, busy_order, make_field, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, SIDE, KNOW, BOARD, BOARDS, PLACES, START, GOAL, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3247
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



FEW, MANY = 20, 2000                        # 比べる記録の人数
TIMES = {5: 2000, 20: 2000, 50: 2000, 200: 2000, 2000: 200}      # 記録の人数ごとの、取り直す回数
COUNTS2 = (4, 8, 16, 32)                    # 板の枚数


def records(net, people, seed):
    """板のない会場を people 人が歩く記録を取り直し、通った回数の多い順の角を返す［記録×63］"""
    n = TIMES[people]; P = turn(net, know_with(NONE))
    return busy_order(walk(net, P, people * n, np.random.default_rng([seed, people]), START, n)[1])


def gap(a, b):
    """別々に取った2組の平均の差［差, 幅の下, 幅の上］"""
    p, q = band(a), band(b); d = p[0] - q[0]; h = float(np.hypot(p[2] - p[0], q[2] - q[0]))
    return [d, d - h, d + h]


def main():
    out = {"field_check": check_field()}; net = make_net(); F = make_field(); own = busy_order(F["seen"][0]); rec = {n: records(net, n, NO) for n in TIMES}
    exact = busy_order(np.round(mean_passes(net, turn(net, know_with(NONE))), 9)); out["exact_corners"] = exact[0, :BOARDS].tolist()
    v = {n: steps_of(net, o[:, :BOARDS]) for n, o in rec.items()}; big = v[MANY]; rnd = steps_of(net, F["order"][:, :BOARDS])
    same = {n: np.isin(o[:, :BOARDS], exact[0, :BOARDS]).sum(1) for n, o in rec.items()}
    out["by_people"] = [{"people": n, "times": TIMES[n], "steps": band(x), "minus_2000": gap(x, big) if n != MANY else None, "p10": float(q_inv(x, .1)), "p90": float(q_inv(x, .9)), "min": float(x.min()), "max": float(x.max()), "at_or_below_2000_mean_pct": float(100 * (x <= big.mean()).mean()),
                          "same_as_exact": band(same[n]), "worse_than_random_mean_pct": float(100 * (x > rnd.mean()).mean())} for n, x in v.items()]
    out["main"] = {"few": band(v[FEW]), "many": band(big), "diff": gap(v[FEW], big), "not_same_corners": float(BOARDS - same[FEW].mean())}
    out["one_record"] = {"field_2000": float(steps_of(net, own[:, :BOARDS])[0]), "exact": float(steps_of(net, exact[:, :BOARDS])[0]), "same_set": sorted(own[0, :BOARDS].tolist()) == sorted(exact[0, :BOARDS].tolist()), "remade_2000_same_set_pct": float(100 * (same[MANY] == BOARDS).mean())}
    out["random16"] = band(rnd); out["random_minus"] = {str(n): float(rnd.mean() - x.mean()) for n, x in v.items()}
    first4 = set(exact[0, :4].tolist()); out["counts"] = {}
    for m in COUNTS2:
        a, b = steps_of(net, rec[FEW][:, :m]), steps_of(net, rec[MANY][:, :m]); out["counts"][str(m)] = {"few": band(a), "many": band(b), "diff": gap(a, b), "random": band(steps_of(net, F["order"][:, :m]))}
    hit = lambda o: float(100 * np.mean([set(r) == first4 for r in o[:, :4].tolist()])); far = lambda o: float((net["far"][START] - net["far"][o[:, :4]]).mean())
    out["first4"] = {"exact": sorted(first4), "same_set_pct": {str(n): hit(o) for n, o in rec.items()}, "steps_from_entrance": {str(n): far(o) for n, o in rec.items()}}
    out["remake"] = []
    for s in REMAKE:
        r = {n: records(net, n, s) for n in (FEW, MANY)}; e = {"seed": s}
        for m in (4, 16):
            a, b = (float(steps_of(net, r[n][:, :m]).mean()) for n in (FEW, MANY)); e.update({f"few_{m}": a, f"many_{m}": b, f"diff_{m}": a - b})
        out["remake"].append(e)
    out["remake_range"] = {k: span([e[k] for e in out["remake"]]) for k in out["remake"][0] if k != "seed"}
    c = rec[FEW][:1, :BOARDS]; out["walk_check"] = {"corners": sorted(c[0].tolist()), "formula": float(v[FEW][0]), **{f"walk_{n}": band(walk(net, turn(net, know_with(c)), n, np.random.default_rng(k))[0]) for n, k in ((20000, [NO]), (200000, [NO, 1]))}}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_people.csv", [{"people": e["people"], "times": e["times"], "steps": e["steps"][0], "lo": e["steps"][1], "hi": e["steps"][2], "p10": e["p10"], "p90": e["p90"]} for e in out["by_people"]])
    write_csv(DATA / "steps_by_record.csv", [{"people": n, "record": i + 1, "steps": float(t)} for n in (FEW, MANY) for i, t in enumerate(v[n])])

    # ---- 図1：記録の人数ごとの歩数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.9)); B = out["by_people"]
    for i, e in enumerate(B):
        ax.plot([i, i], [e["p10"], e["p90"]], color=INK, lw=1.4, zorder=1, label="記録ごとの違い（10%点〜90%点）" if i == 0 else None); ax.plot(i, e["steps"][0], "o", ms=10, color=ORANGE, zorder=3, label="記録で選んだ角に16枚（取り直した平均）" if i == 0 else None); ax.text(i + .1, e["steps"][0], show(e["steps"][0]), va="center", fontsize=11)
    ax.axhline(out["random16"][0], color=BLUE, lw=1.8, label=f"でたらめな角に16枚（{show(out['random16'][0])}歩）")
    ax.set_xticks(range(len(B))); ax.set_xticklabels([f"{e['people']:,}人" for e in B]); ax.set_xlim(-.4, 4.6); ax.set_ylim(18.5, 21.3); ax.set_xlabel("記録の人数"); ax.set_ylabel("平均の歩数（歩）"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title(f"20人の記録で選ぶと、2,000人の記録より平均{show(out['main']['diff'][0])}歩多い（16枚）")
    save(fig, f"a{NO}_by_people.png", SRC + "記録の取り直しの種は 3247。記録は5〜200人が2,000回、2,000人が200回。縦の目盛りは18.5歩から", y=-.04)

    # ---- 図2：枚数ごとの差 ----
    fig, ax = plt.subplots(figsize=(8, 4.7)); C = out["counts"]
    for i, m in enumerate(COUNTS2):
        d = C[str(m)]["diff"]; ax.bar(i, d[0], width=.55, facecolor="white", edgecolor=INK, lw=1.2); ax.plot([i, i], d[1:], color=INK, lw=1.6); ax.text(i, d[2] + .025 if d[0] > 0 else d[1] - .065, show(d[0], sign=True), ha="center", fontsize=11.5)
    ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(range(4)); ax.set_xticklabels([f"{m}枚" for m in COUNTS2]); ax.set_ylim(-.42, .55); ax.set_xlabel("板の枚数"); ax.set_ylabel("歩数の差（20人の記録−2,000人の記録、歩）")
    ax.set_title("4枚だけなら、20人の記録で選ぶ方が少ない")
    save(fig, f"a{NO}_by_boards.png", SRC + "記録の取り直しの種は 3247。細い縦線は差の平均の95%の幅", y=-.04)

    # ---- 図3：20人の記録ごとの歩数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); ax.hist(v[FEW], bins=np.arange(18.7, 20.61, .05), color=ORANGE, edgecolor="white", lw=.4, label="20人の記録2,000回")
    ax.axvline(big.mean(), color=INK, lw=1.6, ls="--", label=f"2,000人の記録200回の平均（{show(big.mean())}歩）"); ax.axvline(v[FEW].mean(), color=INK, lw=1.6, label=f"20人の記録2,000回の平均（{show(v[FEW].mean())}歩）"); ax.axvline(rnd.mean(), color=BLUE, lw=1.8, label=f"でたらめな角の平均（{show(rnd.mean())}歩）")
    ax.set_xlabel("その記録で選んだ角に16枚を置いた会場の、平均の歩数（歩）"); ax.set_ylabel("記録の数（回）"); ax.set_xlim(18.65, 20.65); ax.legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    fig.suptitle("20人の記録では、記録ごとに歩数がちらばる", fontsize=13, y=1.06)
    save(fig, f"a{NO}_record_spread.png", SRC + "記録の取り直しの種は 3247", y=-.04)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
