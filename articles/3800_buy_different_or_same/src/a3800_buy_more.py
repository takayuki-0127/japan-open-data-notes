"""3800 組が14組を切るたびに6組買い足すとき、毎回違う柄と全部同じ柄とで、3年間に買い足す回数とたまる片割れは何倍違うか（靴下の片割れ）

片割れは捨てずに取っておく。始めの20組は、どちらの買い方でも全部違う柄。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (buy_more, mean_band, q_inv, field_check, rounded, FIELD_EXPECTED, WEEK_RUNS, PAIRS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK)

NO = 3800
SRC = "出典：作成者が置いた架空のデータ（記事3800）。始めは架空の靴下20組、20,000回、乱数の種 3800"
REMAKE = (1, 2, 3, 4, 5)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0])
        w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in x.values()] for x in rows])


def qs(v):
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


WAYS = ("diff", "batch", "same")
NAMES = {"diff": "毎回違う柄", "batch": "1回の6組だけ同じ柄", "same": "いつも同じ柄"}
PLACES = {"1週に2%なくなる": dict(lose=.02), "10組を切ったら買う": dict(line=10), "3組ずつ買う": dict(buy=3), "12組ずつ買う": dict(buy=12), "始めの20組も、買う柄と同じ": dict(start_same=True)}
STEPS = {"半週ずつ": dict(per_week=2), "4分の1週ずつ": dict(per_week=4)}
YEARS = (.5, 1, 2, 3, 4, 5, 6)


def seed(k=0):
    return NO * 100 + k if k else NO


def ratio(a, b):
    """平均どうしの割り算 a÷b と幅（a・b は別々の乱数の回なので組にしない）"""
    r = a.mean() / b.mean(); h = 1.96 * r * np.sqrt(sum(x.var(ddof=1) / len(x) / x.mean() ** 2 for x in (a, b))); return float(r), float(r - h), float(r + h)


def ways(k=0, **kw):
    r = {s: buy_more(s, seed(k), **kw) for s in WAYS}
    out = {s: {"times": mean_band(x[0]), "single": mean_band(x[1]), "pairs": mean_band(x[2]), "times_q": qs(x[0]), "single_q": qs(x[1])} for s, x in r.items()}
    for i, q in enumerate(("times", "single")):
        out[q + "_ratio"], out[q + "_batch_ratio"] = ratio(r["diff"][i], r["same"][i]), ratio(r["batch"][i], r["same"][i])
    return out, r


def split_single(kind, lose=.01, weeks=156, line=14, buy=6):
    """片割れを、始めの20組の分と買った分に分けて数える（決まりは同じ、乱数は別）。kind："diff" か "same" """
    rng = np.random.default_rng([NO, 2, WAYS.index(kind)]); one, two = 1 - (1 - lose) ** 2, lose / (2 - lose)     # 組がくずれる割合と、くずれたうち2枚ともなくなる割合
    old = np.full(WEEK_RUNS, PAIRS); new = np.zeros(WEEK_RUNS, np.int64); s_old, s_new, both = np.zeros((3, WEEK_RUNS), np.int64); times = np.zeros(WEEK_RUNS, np.int64)
    for _ in range(weeks):
        b = rng.binomial(old, one); c = rng.binomial(b, two); old -= b; s_old += b - c
        if kind == "diff":                                    # new は、買った組のうちそろっている組の数
            b = rng.binomial(new, one); c = rng.binomial(b, two); new -= b; s_new += b - c; both += c; good = new
        else:                                                 # new は、買った同じ柄の靴下の枚数
            new -= rng.binomial(new // 2 * 2, lose); good = new // 2
        need = old + good < line; times += need; new += need * buy * (1 if kind == "diff" else 2)
    s_new = s_new if kind == "diff" else new % 2
    return {"times": mean_band(times), "start": mean_band(s_old), "bought": mean_band(s_new), "all": mean_band(s_old + s_new)}


def main():
    out = {"field_check": checked()}; m, r = ways(); out["main"] = m; a = .01
    out["start_single_formula"] = 20 * (1 - (1 - a) ** 312) * (1 - a / (2 - a))   # 始めの20組のうち、3年で片方だけになる組の平均（式）
    out["split"] = {s: split_single(s) for s in ("diff", "same")}
    out["remake"] = {str(k): ways(k)[0] for k in REMAKE}
    out["years"] = {f"{y:g}年": ways(weeks=int(52 * y))[0] for y in YEARS}
    out["places"] = {n: ways(**kw)[0] for n, kw in PLACES.items()}; out["steps"] = {n: ways(**kw)[0] for n, kw in STEPS.items()}
    dump(out, "a3800_main.json")
    rows = [("主な場（3年）", m)] + list(out["years"].items()) + list(out["places"].items()) + list(out["steps"].items()) + [("作り直し" + k, x) for k, x in out["remake"].items()]
    wcsv(RES / "places.csv", [{"rule": n, **{f"times_{s}": x[s]["times"][0] for s in WAYS}, "times_ratio": x["times_ratio"][0], **{f"single_{s}": x[s]["single"][0] for s in WAYS}, "single_ratio": x["single_ratio"][0], **{f"pairs_{s}": x[s]["pairs"][0] for s in WAYS}} for n, x in rows])
    wcsv(DATA / "times_spread.csv", [{"times": t, **{f"runs_{s}": int((r[s][0] == t).sum()) for s in WAYS}} for t in range(0, 16)])
    look = {"diff": dict(color=BLUE), "batch": dict(color="white", edgecolor=ORANGE, lw=2), "same": dict(color=ORANGE)}
    # ---- 図1 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    for i, s in enumerate(WAYS):
        b = m[s]["times"]; axes[0].bar(i, b[0], width=.6, **look[s]); axes[0].errorbar(i, b[0], yerr=err(b), color=INK, lw=1.2, capsize=4); axes[0].text(i, b[0] + .2, f"{b[0]:.2f}回", ha="center")
    axes[0].set_xticks(range(3)); axes[0].set_xticklabels([NAMES[s].replace("6組だけ", "6組だけ\n") for s in WAYS]); axes[0].set_ylim(0, 9.4); axes[0].set_ylabel("3年間に買い足す回数（回）"); axes[0].set_title("買い足す回数")
    for i, s in enumerate(("diff", "same")):
        x = out["split"][s]; u, w = x["start"][0], x["bought"][0]
        axes[1].bar(i, u, width=.55, color=GREEN, label="始めの20組の分" if i == 0 else None); axes[1].bar(i, w, width=.55, bottom=u, color="white", edgecolor=GREEN, hatch="///", lw=1.5, label="買い足した分" if i == 0 else None)
        axes[1].text(i, u / 2, f"{u:.1f}枚", ha="center", va="center", color="white"); axes[1].text(i, u + (w / 2 if i == 0 else w + 1.2), f"{w:.1f}枚", ha="center", va="center" if i == 0 else "bottom", bbox=dict(fc="white", ec="none", pad=2) if i == 0 else None)
    axes[1].set_xticks(range(2)); axes[1].set_xticklabels(["毎回違う柄", "いつも同じ柄"]); axes[1].set_xlim(-.6, 1.6); axes[1].set_ylim(0, 62); axes[1].set_ylabel("3年後にたまっている片割れ（枚）"); axes[1].set_title("片割れの内わけ"); axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout(); save(fig, "a3800_times_and_singles.png", SRC + "。細い縦線は平均の幅。右の内わけは、同じ決まりで別の乱数を使って数えた値")
    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    for ax, q, u, t, top in ((axes[0], "times", "回", "買い足した回数", 19), (axes[1], "single", "枚", "たまった片割れ", 116)):
        for s, kw in (("diff", dict(color=BLUE)), ("batch", dict(color=ORANGE, mfc="white", mew=1.6, ls="--", lw=1.2)), ("same", dict(color=ORANGE))):
            ax.plot((0,) + YEARS, [0] + [x[s][q][0] for x in out["years"].values()], "o-", ms=6, label=NAMES[s], **{"lw": 2} | kw)
        for y in (1, 3, 6):
            x = out["years"][f"{y}年"]; ax.text(y - .08, x["diff"][q][0] + top * .025, f"{x[q + '_ratio'][0]:.2f}倍", ha="right", fontsize=10)
        ax.set_xlim(0, 6.2); ax.set_ylim(0, top); ax.set_xlabel("始めてからの年数（年）"); ax.set_ylabel(f"平均（{u}）"); ax.set_title(t); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); save(fig, "a3800_by_year.png", SRC + "。「倍」は、毎回違う柄÷いつも同じ柄")
    # ---- 図3 ----
    rs = [("主な場（3年）", m)] + [(n + "の時点", out["years"][n]) for n in ("1年", "6年")] + [(n, out["places"][n]) for n in list(PLACES)[:4]]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True)
    for ax, q, t, top in ((axes[0], "times_ratio", "買い足す回数", 2), (axes[1], "single_ratio", "たまる片割れ", 6)):
        for i, (n, x) in enumerate(rs):
            v = x[q][0]; ax.plot(v, i, "o", color=BLUE if i == 0 else GRAY, ms=9); ax.text(v + (top - 1) * .04, i, f"{v:.2f}倍", va="center", fontsize=10)
        ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xlim(.9 if top == 2 else .6, top); ax.set_title(t); ax.set_xlabel("毎回違う柄は、いつも同じ柄の何倍か")
    axes[0].set_yticks(range(len(rs))); axes[0].set_yticklabels([n for n, _ in rs]); axes[0].set_ylim(len(rs) - .5, -.6); fig.tight_layout(); save(fig, "a3800_places.png", SRC + "。点線は差がない所")


if __name__ == "__main__":
    main()
