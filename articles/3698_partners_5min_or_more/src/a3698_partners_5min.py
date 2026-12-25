"""3698 話した相手のうち、合わせて5分以上一緒にいた相手は何%で、輪を抜ける割合を2倍にすると、その人数は増えるのか減るのか？（立ち話の輪）

同じ乱数の会1,000回を、輪を抜ける割合だけを変えて動かし、同じ輪にいた分の合計が何分以上かで相手を数え分ける。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (hold_party, mean_met, alone_pct, circle_size, mean_band, ratio_band, field_check, rounded, FIELD_EXPECTED,
                    FIELD_SEED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3698）。架空の立ち話の会1,000回、乱数の種 3693"
PLACES = {"声をかける割合を30%に": dict(act=.3), "声をかける割合を80%に": dict(act=.8),
          "人数によらず、輪と1人の人を同じ確率で選ぶ": dict(choose="any"), "輪が分かれない（8人まで）": dict(split_at=None),
          "分かれる割合を60%に": dict(split_p=.6), "大きい輪ほど抜けやすい": dict(leave_by_size=True)}


def party(k=0, **kw):
    """k=0 は主な場（種3693）、1〜5 は作り直し（種369301〜369305）"""
    return hold_party(seed=FIELD_SEED * 100 + k if k else FIELD_SEED, **kw)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def signed(x):
    """符号を付けた小数2桁（図の文字）"""
    return ("＋" if x > 0 else "−") + f"{abs(x):.2f}"


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]
LINES = (1, 2, 3, 4, 5, 6, 8, 10, 15)


def values(p):
    return {x: mean_met(p, x) for x in LINES}


def change(a, b, x=5):
    """a＝8%の会、b＝16%の会。x 分以上の相手の数と差"""
    return {"8pct": float(a[x].mean()), "16pct": float(b[x].mean()), "diff": mean_band(b[x] - a[x])}


def main():
    out = {"field_check": checked()}
    rates = (2, 4, 6, 8, 10, 12, 16, 32); v, out["by_rate"] = {}, {}
    for r in rates:
        p = party(leave=r / 100); v[r] = values(p)
        out["by_rate"][str(r)] = {**{f"ge{x}": mean_band(v[r][x]) for x in LINES}, "share5_pct": [100 * i for i in ratio_band(v[r][5], v[r][1])],
                                  "alone_pct": mean_band(alone_pct(p)), "speak": mean_band(p["speak"].mean(1)), "circle_size": ratio_band(*circle_size(p))}
    a, b = v[8], v[16]; d = b[5] - a[5]
    out["double"] = {**change(a, b), "runs_fewer": int((d < 0).sum()), "runs_same": int((d == 0).sum()), "runs_more": int((d > 0).sum())}
    out["half"] = mean_band(v[4][5] - a[5])
    out["near_top"] = {"10-8": mean_band(v[10][5] - a[5]), "12-10": mean_band(v[12][5] - v[10][5]), "10-6": mean_band(v[10][5] - v[6][5])}
    out["by_line"] = {str(x): change(a, b, x) for x in LINES}
    # ---- 作り直し・置き方 ----
    out["remake"] = {}
    for k in range(1, 6):
        w = {r: values(party(k, leave=r / 100)) for r in (4, 8, 10, 12, 16)}
        out["remake"][str(k)] = {**change(w[8], w[16]), "share5_pct": 100 * float(w[8][5].mean() / w[8][1].mean()),
                                 "ge5": {str(r): float(w[r][5].mean()) for r in w}, "diff3": float((w[16][3] - w[8][3]).mean()), "diff10": float((w[16][10] - w[8][10]).mean())}
    out["places"] = {}
    for n, kw in PLACES.items():
        w = {r: values(party(leave=r / 100, **kw)) for r in (4, 8, 16)}
        out["places"][n] = {**change(w[8], w[16]), "share5_pct": 100 * float(w[8][5].mean() / w[8][1].mean()), "4pct": float(w[4][5].mean())}
    dump(out, "a3698_main.json")
    wcsv(RES / "by_rate.csv", [{"leave_pct": r, **{q: float(x[0]) for q, x in out["by_rate"][str(r)].items()}} for r in rates])
    wcsv(RES / "by_line.csv", [{"at_least_min": x, "leave8": r["8pct"], "leave16": r["16pct"], "diff": r["diff"][0], "low": r["diff"][1], "high": r["diff"][2]}
                               for x, r in ((x, out["by_line"][str(x)]) for x in LINES)])
    wcsv(RES / "places.csv", [{"rule": n, "leave8": r["8pct"], "leave16": r["16pct"], "diff": r["diff"][0], "low": r["diff"][1], "high": r["diff"][2], "share5_pct": r["share5_pct"]}
                              for n, r in list(out["places"].items()) + [("作り直し" + k, r) for k, r in out["remake"].items()]])
    wcsv(DATA / "per_party.csv", [{"party": i + 1, "met_leave8": float(a[1][i]), "met5_leave8": float(a[5][i]), "met_leave16": float(b[1][i]), "met5_leave16": float(b[5][i])}
                                  for i in range(len(d))])
    # ---- 図1 ----
    B = out["by_rate"]; fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, q, t in [(axes[0], "ge1", "この場では、相手（1分でも）は増える"), (axes[1], "ge5", "この場では、5分以上の相手は減る")]:
        for i, (r, c) in enumerate([("8", BLUE), ("16", ORANGE)]):
            x = B[r][q]; ax.bar(i, x[0], width=.55, color=c); ax.errorbar(i, x[0], yerr=err(x), color=INK, lw=1.2, capsize=4)
            ax.text(i, x[0] + .7, f"{x[0]:.2f}人", ha="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["1分に8%で抜ける\n（共通の場）", "1分に16%で抜ける\n（2倍）"], fontsize=10); ax.set_ylim(0, 35); ax.set_title(t); ax.set_ylabel("1人あたりの相手（人）")
    fig.tight_layout(); save(fig, "a3698_all_vs_5min.png", SRC + "。細い縦線は平均の幅")
    # ---- 図2 ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True); xs = range(len(rates))
    for ax, x in zip(axes, (3, 5, 10)):
        y = [B[str(r)][f"ge{x}"][0] for r in rates]; ax.plot(xs, y, color=ORANGE, lw=1.2)
        for i, r in enumerate(rates):
            ax.plot(i, y[i], "o", color=BLUE if r == 8 else ORANGE, ms=8, label={8: "8%（共通の場）", 16: "割合を変えた会"}.get(r)); ax.text(i, y[i] + .95, f"{y[i]:.1f}", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.4))
        ax.set_xticks(xs); ax.set_xticklabels([f"{r}%" for r in rates], fontsize=9.5); ax.set_ylim(0, 26); ax.set_title(f"合わせて{x}分以上の相手"); ax.set_xlabel("1分に輪を抜ける割合")
    axes[0].set_ylabel("1人あたりの相手（人）"); axes[2].legend(frameon=False, loc="upper right", fontsize=10); fig.tight_layout()
    save(fig, "a3698_by_rate.png", SRC + "。横軸の間は等間隔ではない")
    # ---- 図3 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1]}); ax = axes[0]
    for i, x in enumerate(LINES):
        y = out["by_line"][str(x)]["diff"]; ax.bar(i, y[0], color=BROWN if y[0] > 0 else ORANGE, width=.65); ax.errorbar(i, y[0], yerr=err(y), color=INK, lw=1, capsize=3)
        ax.text(i, y[0] + (.18 if y[0] > 0 else -.18), signed(y[0]), ha="center", va="bottom" if y[0] > 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=.9); ax.set_xticks(range(len(LINES))); ax.set_xticklabels([f"{x}分" for x in LINES], fontsize=9.5); ax.set_ylim(-4.6, 5.4)
    ax.set_xlabel("合わせて何分以上を数えるか"); ax.set_ylabel("8%から16%にしたときの増減（人）"); ax.set_title("何分で線を引くか")
    ax = axes[1]; rows = [("主な場", out["double"], ORANGE)] + [(n, r, BROWN if r["diff"][0] > 0 else GRAY) for n, r in out["places"].items()]
    for i, (n, r, c) in enumerate(rows):
        y = r["diff"]; ax.plot(y[0], i, "o", color=c, ms=9); ax.text(y[0], i - .25, signed(y[0]), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
    ax.axvline(0, color=INK, lw=.9, ls=":"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0].replace("人数によらず、", "人数によらず、\n") for r in rows], fontsize=9.5); ax.set_ylim(len(rows) - .5, -.7); ax.set_xlim(-3, 1.6)
    ax.set_xlabel("5分以上の相手の増減（人）"); ax.set_title("ほかの決まりを1つ変える")
    fig.suptitle("茶色は、抜ける割合を2倍にすると増える例", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3698_line_and_places.png", SRC)


if __name__ == "__main__":
    main()
