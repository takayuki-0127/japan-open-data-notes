"""3475 ほぼ60秒ごとにくり返す行動を60秒ごとの「その瞬間」で記録すると、1日の割合は本当の25%から何ポイント振れ、くり返しが1回ごとに3秒・5秒乱れるとどれだけ縮むのか？（行動の記録の刻み）

60秒ごとに15秒ずつくり返す行動を2,000日分作り、1日ごとの記録の割合が、その日の本当の割合からどれだけずれるかを数える。
乱れは、次の回へ積み重なるものと、もとの時刻のまわりで乱れるだけのもの（積み重ならない）を分ける。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SEED = 3475
STEP, EVERY, ON = 60, 60.0, 15.0
REMAKES = tuple(range(346501, 346506))
SRC = "出典：作成者が置いた架空の行動の記録（乱数の種 3475）"


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pct(b):
    """割合の［値・幅の下・幅の上］を%にする。幅は0〜100で止める"""
    return [100 * b[0], max(100 * b[1], 0.0), min(100 * b[2], 100.0)]


def pts(b):
    """割合の差の［値・幅の下・幅の上］をポイントにする"""
    return [100 * v for v in b]


def lab(x, nd=2):
    """図に書く数（四捨五入）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def edge(ax, x, t):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5)


def span(v):
    return [float(min(v)), float(max(v))]


def clock(wobble=0.0, carry=True, seed=SEED, every=EVERY):
    return make_clock(seed=seed, every=every, on=every / 4, wobble=wobble, carry=carry)


def rms(d):
    """ずれを二乗して平均し、平方根を取る"""
    return float(np.sqrt(np.mean(np.asarray(d) ** 2)))


def line(F, step=STEP, at=None):
    """1日の記録の割合と、その日の本当の割合からのずれ。at：刻みの終わりでなく、決めた時刻で見るとき"""
    T = truth(F); x = shown(F, step, "moment") if at is None else is_on(F, at).mean(1)
    return {"swing": pts(boot_band(rms, x - T)), "shown_mean": pct(mean_band(x)), "true_mean": 100 * float(T.mean()), "days_0": pct(mean_band(x == 0)), "days_100": pct(mean_band(x == 1)),
            "p10": 100 * float(q_inv(x, .1)), "p90": 100 * float(q_inv(x, .9))}, x


def near(wobble=0.0, carry=True, waves=400):
    """近い式（刻みとくり返しが同じ間のとき）：くり返しの中の位置を波の重ね合わせで表し、合図どうしの似かたを足し合わせた、1日の割合の振れ（ポイント）。
    乱れなしは、1日が0%か100%のどちらかなので √（25%×75%）"""
    n = int(DAY // (STEP * SEC)); p = ON / EVERY
    if wobble == 0:
        return 100 * float(np.sqrt(p * (1 - p)))
    k = np.arange(1, waves + 1); c = 2 * (np.sin(np.pi * k * p) / (np.pi * k)) ** 2; fade = 2 * (np.pi * k * wobble / EVERY) ** 2
    if carry:
        lag = np.arange(1, n)[:, None]; return 100 * float(np.sqrt((c * (1 + (2 * (1 - lag / n) * np.exp(-fade * lag)).sum(0))).sum() / n))
    same = (c * np.exp(-2 * fade)).sum(); return 100 * float(np.sqrt(same + (p * (1 - p) - same) / n))


def main():
    out = checked(); rows = []

    def add(kind, name, F, step=STEP, at=None, formula=None):
        r, x = line(F, step, at); r |= {} if formula is None else {"near": formula}
        rows.append({"kind": kind, "name": name, "swing": r["swing"][0], "swing_low": r["swing"][1], "swing_high": r["swing"][2], "near_formula": "" if formula is None else formula, "shown_mean": r["shown_mean"][0], "true_mean": r["true_mean"], "days_0": r["days_0"][0], "days_100": r["days_100"][0], "p10": r["p10"], "p90": r["p90"]})
        return r, x

    F, G = clock(), clock(3); keep = {}
    out["none"], keep["none"] = add("乱れ", "なし", F, formula=near())
    out["carry"] = {}; out["stay"] = {}
    for w in (1, 3, 5, 8): out["carry"][str(w)], keep[f"carry_{w}"] = add("乱れ", f"積み重なる{w}秒", clock(w), formula=near(w))
    for w in (3, 5): out["stay"][str(w)], keep[f"stay_{w}"] = add("乱れ", f"積み重ならない{w}秒", clock(w, False), formula=near(w, False))
    out["by_step"] = {str(s): {"none": add("刻み・乱れなし", f"{s}秒", F, s)[0], "carry_3": add("刻み・積み重なる3秒", f"{s}秒", G, s)[0]} for s in (15, 20, 30, 45, 50, 60, 120)}
    out["shifted_step"] = {str(s): add("刻み・乱れなし", f"{s}秒（1日の端数は切る）", dict(F, day=DAY // (s * SEC) * s * SEC), s)[0] for s in (57, 59, 61, 63)}
    t = np.arange(600) * 6000 + np.random.default_rng([SEED, 9]).integers(0, 6000, (DAYS, 600))
    out["free_time"] = {k: add("刻みの中のでたらめな時刻", l, H, at=t)[0] for k, l, H in (("none", "乱れなし", F), ("carry_3", "積み重なる3秒", G))}
    out["no_cycle"] = add("くり返さない", "1回平均15秒・割合25%", make_field(seed=SEED, bout=15))[0]
    out["other_cycle"] = {str(e): add("くり返しの間・乱れなし", f"{e}秒", clock(every=e))[0] for e in (55, 58, 59, 62)}
    out["days_mean_5"] = {k: 100 * float(np.std(keep[k].reshape(-1, 5).mean(1) - .25, ddof=1)) for k in ("none", "carry_3")}
    re = []
    for s in REMAKES:
        one = lambda *a: 100 * rms((lambda H: shown(H, STEP, "moment") - truth(H))(clock(*a, seed=s)))
        re.append({"seed": s, "none": one(), "carry_3": one(3), "carry_5": one(5), "stay_3": one(3, False), "stay_5": one(5, False)})
    out["remake"] = re; out["remake_span"] = {k: span([r[k] for r in re]) for k in re[0] if k != "seed"}
    dump(out, "a3475_main.json"); write(RES / "a3475_conditions.csv", rows)
    write(DATA / "a3475_daily_share.csv", [{"day": i + 1, **{f"{k}_pct": 100 * float(v[i]) for k, v in keep.items()}} for i in range(DAYS)])

    # 図1：1日目の、くり返しの中の始まりの位置
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for ax, (l, H, mfc, k) in zip(axs, (("乱れなし", F, BLUE, "none"), ("1回ごとに3秒、積み重なる", G, BLUE, "carry_3"), ("1回ごとに3秒、積み重ならない", clock(3, False), "white", "stay_3"))):
        b = H["begin"][0]; b = b[(b >= 0) & (b < DAY)] / SEC; ax.axhspan(45, 60, color=LIGHT, alpha=.7, lw=0, label="ここで始まると、合図の瞬間にしている")
        ax.plot(b / 3600, b % 60, "o", ms=3.2, color=BLUE, mfc=mfc, mew=.7, label="1回ごとの始まり"); ax.set_title(f"{l}\n1日目の記録の割合 {lab(100 * keep[k][0])}%", fontsize=11.5)
        ax.set(xlim=(0, 10), ylim=(0, 60), xlabel="記録の始まりからの時間（時間）"); ax.set_yticks((0, 15, 30, 45, 60))
    axs[0].set_ylabel("前の合図から数えた、行動の始まり（秒）"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.07), fontsize=10)
    fig.suptitle("乱れが積み重なると始まりの位置が動いていき、積み重ならないと同じ所にとどまる", fontsize=13); fig.tight_layout()
    save(fig, "a3475_start_position.png", SRC + "。1日目だけ。60秒ごとに15秒ずつする行動、合図は60秒ごと", y=-.08)

    # 図2：乱れの種類と大きさ
    fig, ax = plt.subplots(figsize=(9.4, 4.7))
    items = [("なし", out["none"], "n")] + [(f"{w}秒", out["carry"][str(w)], "c") for w in (1, 3, 5, 8)] + [(f"{w}秒", out["stay"][str(w)], "s") for w in (3, 5)]; xs = [0, 1.4, 2.4, 3.4, 4.4, 5.8, 6.8]
    sty = {"n": dict(color=BLUE, edgecolor=BLUE), "c": dict(color=BLUE, edgecolor="white", hatch="///"), "s": dict(color="white", edgecolor=BLUE, lw=2)}; nm = {"n": "乱れなし", "c": "積み重なる乱れ", "s": "積み重ならない乱れ"}; done = set()
    for x, (l, r, k) in zip(xs, items):
        ax.bar(x, r["swing"][0], .62, label=None if k in done else nm[k], **sty[k]); done.add(k); edge(ax, x, r["swing"]); ax.text(x, r["swing"][2] + 1, lab(r["swing"][0]), ha="center", fontsize=10.5)
        ax.plot([x - .42, x + .42], [r["near"]] * 2, color=GRAY, lw=2.2, zorder=4, label="近い式の値（乱れなしは式どおり）" if k == "n" else None)
    ax.set_xticks(xs, [l for l, _, _ in items]); ax.set(ylim=(0, 58), xlabel="1回ごとの乱れ（標準偏差）", ylabel="1日の割合の振れ（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    ax.set_title("同じ3秒の乱れでも、積み重なるかどうかで、振れの縮み方が大きく違う"); save(fig, "a3475_by_wobble.png", SRC + "。60秒ごとの「その瞬間」、2,000日。細い縦の線は95%の幅")

    # 図3：刻み
    fig, ax = plt.subplots(figsize=(9.4, 4.6)); st = (15, 20, 30, 45, 50, 60, 120); x = np.arange(len(st))
    for k, l, dx, kw in (("none", "乱れなし", -.2, sty["n"]), ("carry_3", "積み重なる乱れ3秒", .2, sty["c"])):
        v = [out["by_step"][str(s)][k]["swing"] for s in st]; ax.bar(x + dx, [q[0] for q in v], .38, label=l, **kw)
        for i, q in enumerate(v): edge(ax, i + dx, q); ax.text(i + dx, q[2] + .8, lab(q[0]), ha="center", fontsize=9)
    ax.set_xticks(x, [f"{s}秒" for s in st]); ax.set(ylim=(0, 52), xlabel="刻み（くり返しは60秒ごと）", ylabel="1日の割合の振れ（ポイント）"); ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("60秒より回数の多い30秒の刻みでも、乱れがなければ25ポイント振れる"); save(fig, "a3475_by_step.png", SRC + "。「その瞬間」の記録、2,000日。細い縦の線は95%の幅")


if __name__ == "__main__":
    main()
