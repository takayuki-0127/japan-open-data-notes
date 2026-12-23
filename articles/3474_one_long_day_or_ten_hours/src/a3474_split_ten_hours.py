"""3474 割合が日ごとに標準偏差6ポイント違う行動を、1日に10時間続けて見るのと、10日に1時間ずつ分けて見るのとで、割合の見込みの振れは何倍違うのか？（行動の記録の刻み）

どちらも合計10時間を、時間で計る。3,000回くり返し、見込みの振れ（見込みどうしの標準偏差）と、25%からの外れを比べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SEED = 3474
TRIES = 3000                  # くり返し
MEAN, SPREAD, BOUT, PARTS = .25, .06, 60, 10
HOUR = 360_000                # 1時間（単位は0.01秒）
REMAKES = tuple(range(346501, 346506))
SRC = "出典：作成者が置いた架空の行動の記録（乱数の種 3474）"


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


def clip(x):
    """日ごとの割合を3〜60%で止める"""
    return np.clip(x, .03, .6)


def split(seed=SEED, spread=SPREAD, bout=BOUT, parts=PARTS, tilt=None, how="same"):
    """1日に10時間続けて見た割合と、parts 日に分けて合計10時間見た割合（くり返しごと）。
    tilt：1日の中で割合が +tilt から −tilt へまっすぐ下がる（1時間ごとの段）。how：分けて見る時刻（same＝どの日も最初の1時間、turn＝1日ごとに1時間ずつ後ろへ、free＝でたらめ）"""
    rng = np.random.default_rng([seed, 0]); per = 10 // parts
    one = clip(MEAN + spread * rng.standard_normal(TRIES)); many = clip(MEAN + spread * rng.standard_normal((TRIES, parts)))
    if tilt is None:
        a = truth(make_field(seed=seed, days=TRIES, share=one, bout=bout, day=DAY, who=0))
        b = truth(make_field(seed=seed, days=TRIES * parts, share=many.ravel(), bout=bout, day=HOUR * per, who=1)).reshape(TRIES, parts).mean(1)
        return a, b
    up = np.linspace(tilt, -tilt, 10); s = clip(one[:, None] + up)
    a = truth(make_field(seed=seed, days=TRIES * 10, share=s.ravel(), bout=bout, day=HOUR, who=0)).reshape(TRIES, 10).mean(1)
    h = {"same": lambda: np.zeros((TRIES, 10), int), "turn": lambda: np.tile(np.arange(10), (TRIES, 1)), "free": lambda: rng.integers(0, 10, (TRIES, 10))}[how]()
    b = truth(make_field(seed=seed, days=TRIES * 10, share=clip(many + up[h]).ravel(), bout=bout, day=HOUR, who=1)).reshape(TRIES, 10).mean(1)
    return a, b


def sd(x):
    return float(np.std(x, ddof=1))


def off(x):
    """25%からの外れ（二乗して平均し、平方根を取る）"""
    return float(np.sqrt(np.mean((np.asarray(x) - MEAN) ** 2)))


def near(spread=SPREAD, bout=BOUT, parts=PARTS):
    """近い式：日ごとの違いの振れと、見る時間が短いための振れを、二乗で足す（ポイント）"""
    tau = bout * (1 - MEAN); v = lambda sec: MEAN * (1 - MEAN) * 2 * tau / sec
    a, b = np.sqrt(spread ** 2 + v(36000)), np.sqrt((spread ** 2 + v(36000 / parts)) / parts)
    return {"one": 100 * float(a), "many": 100 * float(b), "times": float(a / b)}


def line(a, b):
    r = {}
    for k, x in (("one", a), ("many", b)):
        r[k] = {"mean": pct(mean_band(x)), "sd": pts(boot_band(sd, x)), "off": pts(boot_band(off, x)), "within3": pct(mean_band(abs(x - MEAN) <= .03))}
    r["times"] = list(boot_band(lambda x, y: sd(x) / sd(y), a, b, paired=False)); r["off_gap"] = pts(boot_band(lambda x, y: off(y) - off(x), a, b, paired=False))
    return r


def main():
    out = checked(); a, b = split(); out["main"] = line(a, b); out["main"]["near"] = near()
    write(DATA / "a3474_estimates.csv", [{"try": i + 1, "one_day_pct": 100 * float(p), "ten_days_pct": 100 * float(q)} for i, (p, q) in enumerate(zip(a, b))])
    out["by_spread"] = {str(s): line(*split(spread=s / 100)) | {"near": near(spread=s / 100)} for s in (0, 1, 2, 3, 6, 9)}
    out["by_parts"] = {str(p): line(*split(parts=p)) | {"near": near(parts=p)} for p in (2, 5, 10)}
    out["by_bout"] = {str(q): line(*split(bout=q)) | {"near": near(bout=q)} for q in (10, 60, 300, 600)}
    out["by_tilt"] = {str(t): {h: line(*split(tilt=t / 100, how=h)) for h in ("same", "turn", "free")} for t in (5, 10)}
    re = [{"seed": s, "one": 100 * sd(p), "many": 100 * sd(q), "times": sd(p) / sd(q)} for s in REMAKES for p, q in [split(s)]]
    out["remake"] = re; out["remake_span"] = {k: span([r[k] for r in re]) for k in ("one", "many", "times")}
    dump(out, "a3474_main.json"); rows = []
    for g, l in (("by_spread", "日ごとの違い（ポイント）"), ("by_parts", "分ける日数"), ("by_bout", "1回の長さ（秒）")):
        rows += [(l, k, r) for k, r in out[g].items()]
    rows += [(f"1日の中で±{t}ポイント下がる", {"same": "どの日も最初の1時間", "turn": "1時間ずつずらす", "free": "でたらめな時刻"}[h], r) for t, g in out["by_tilt"].items() for h, r in g.items()]
    write(RES / "a3474_conditions.csv", [{"condition": l, "value": k, **{f"{w}_{q}": r[w][q][0] for w in ("one", "many") for q in ("mean", "sd", "off", "within3")}, "times": r["times"][0], "times_low": r["times"][1], "times_high": r["times"][2]} for l, k, r in rows])
    M = out["main"]

    # 図1：見込みの広がり
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); bins = np.arange(0, 56, 1.0)
    ax.hist(100 * a, bins, color=GREEN, alpha=.85, label=f"1日に10時間続けて（振れ {lab(M['one']['sd'][0])}ポイント）")
    ax.hist(100 * b, bins, histtype="step", color=GREEN, lw=2, label=f"10日に1時間ずつ（振れ {lab(M['many']['sd'][0])}ポイント）")
    ax.axvline(25, color=INK, ls=":", lw=1); ax.set(xlim=(0, 52), xlabel="見込んだ割合（%、1%ごと）", ylabel="3,000回のうちの回数"); ax.text(24.6, ax.get_ylim()[1] * 1.04, "25%", fontsize=10, ha="right")
    ax.legend(frameon=False, fontsize=10, loc="upper right"); ax.set_title("合計は同じ10時間でも、日ごとに割合が違うと、1日だけの見込みは広がる"); ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    save(fig, "a3474_estimates.png", SRC + "。日ごとの違い6ポイント・1回平均60秒、時間で計った割合")

    # 図2：日ごとの違いの大きさ
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.5)); s = (0, 1, 2, 3, 6, 9); v = [out["by_spread"][str(k)] for k in s]
    for w, l, mfc, ls in (("one", "1日に10時間続けて", GREEN, "-"), ("many", "10日に1時間ずつ", "white", "--")):
        axs[0].plot(s, [r[w]["sd"][0] for r in v], ls + "o", color=GREEN, mfc=mfc, ms=7, label=l); axs[0].plot(s, [r["near"][w] for r in v], "_", color=GRAY, ms=16, mew=2, label="近い式の値" if w == "many" else None, zorder=1)
        for k, r in zip(s, v): edge(axs[0], k, r[w]["sd"])
    axs[1].plot(s, [r["times"][0] for r in v], "-D", color=GREEN, ms=7)
    for k, r in zip(s, v): edge(axs[1], k, r["times"]); axs[1].text(k + .15, r["times"][0] - .2, lab(r["times"][0]), fontsize=9.5)
    axs[1].axhline(1, color=INK, ls=":", lw=1); axs[1].text(9.6, 1.05, "1倍（同じ）", fontsize=9.5, ha="right")
    axs[0].set(ylim=(0, 10.5), xlabel="日ごとの割合の違い（標準偏差、ポイント）", ylabel="見込みの振れ（ポイント）", title="見込みの振れ"); axs[0].legend(frameon=False, fontsize=9.5)
    axs[1].set(ylim=(0, 3.1), xlim=(-.4, 9.8), xlabel="日ごとの割合の違い（標準偏差、ポイント）", ylabel="何倍か（1日続けて÷10日に分けて）", title="1日続けて見た振れは、分けた振れの何倍か")
    fig.suptitle("日ごとの違いがなければ、分けても振れは縮まない", fontsize=13); fig.tight_layout(); save(fig, "a3474_by_day_spread.png", SRC + "。3,000回、合計はどれも10時間。細い線は95%の幅")

    # 図3：1日の中で割合が下がるとき
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True); T = out["by_tilt"]["10"]
    items = [("1日に10時間続けて", T["same"]["one"], GREEN), ("10日とも\n最初の1時間", T["same"]["many"], "white"), ("1時間ずつ\nずらす", T["turn"]["many"], "white"), ("でたらめな\n時刻", T["free"]["many"], "white")]
    for ax, q, t in zip(axs, ("sd", "off"), ("振れ（見込みどうしの散らばり）", "外れ（25%からの離れ）")):
        for i, (l, r, c) in enumerate(items):
            ax.bar(i, r[q][0], .55, color=c, edgecolor=GREEN, lw=2); edge(ax, i, r[q]); ax.text(i, r[q][2] + .25, lab(r[q][0]), ha="center", fontsize=10.5)
        ax.set_xticks(range(4), [("1日に\n10時間続けて" if i == 0 else x[0]) for i, x in enumerate(items)]); ax.set_title(t)
    axs[0].set(ylim=(0, 12), ylabel="ポイント")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=GREEN, ec=GREEN), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREEN, lw=2)], labels=["1日に10時間続けて", "10日に1時間ずつ"], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.suptitle("1日の中で割合が+10から−10ポイントへ下がるとき、同じ時刻だけを見ると、振れは小さいまま25%から大きく外れる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3474_same_hour.png", SRC + "。日ごとの違い6ポイント・1回平均60秒、3,000回。細い線は95%の幅", y=-.06)


if __name__ == "__main__":
    main()
