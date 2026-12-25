"""3699 輪を抜ける割合を半分・2倍・4倍にすると、話した相手の数と1人でいる時間はどう入れかわるのか？（立ち話の輪）

同じ乱数の会1,000回を、輪を抜ける割合だけを変えて動かし、話した相手の数・1人でいる時間・1人が話せる時間を並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (hold_party, mean_met, alone_pct, circle_size, mean_band, ratio_band, field_check, rounded, FIELD_EXPECTED,
                    FIELD_SEED, PEOPLE, MINUTES, RES, DATA, save, BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3699）。架空の立ち話の会1,000回、乱数の種 3693"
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

def values(p):
    return {"met": mean_met(p), "alone": alone_pct(p), "speak": p["speak"].mean(1), "size": circle_size(p), "moves": p["moves"].mean(1)}


def ratios(v, rates=(4, 16, 32)):
    """8%の会に対する倍率"""
    return {str(r): {q: ratio_band(v[r][q], v[8][q]) for q in ("met", "alone")} for r in rates}


def main():
    out = {"field_check": checked()}
    rates = (2, 4, 8, 16, 32, 64); v = {r: values(party(leave=r / 100)) for r in rates}
    out["by_rate"] = {str(r): {**{q: mean_band(x[q]) for q in ("met", "alone", "speak", "moves")}, "alone_min": mean_band(x["alone"] * MINUTES / 100),
                               "circle_size": ratio_band(*x["size"])} for r, x in v.items()}
    out["ratio_to_8"] = ratios(v, (2, 4, 16, 32, 64))
    out["steps"] = {}
    for a, b in zip(rates[:-1], rates[1:]):
        m = v[b]["met"] - v[a]["met"]; w = (v[b]["alone"] - v[a]["alone"]) * MINUTES / 100
        out["steps"][f"{a}→{b}"] = {"met": mean_band(m), "alone_min": mean_band(w), "met_per_alone_min": ratio_band(m, w), "runs_fewer_met": int((m < 0).sum()), "runs_same_met": int((m == 0).sum()),
                                    "runs_less_alone": int((w < 0).sum())}
    # ---- 作り直し・置き方 ----
    out["remake"], out["places"] = {}, {}
    for name, sets in (("remake", {str(k): dict(k=k) for k in range(1, 6)}), ("places", PLACES)):
        for n, kw in sets.items():
            w = {r: values(party(leave=r / 100, **kw)) for r in (4, 8, 16, 32, 64)}
            out[name][n] = {"by_rate": {str(r): {"met": float(x["met"].mean()), "alone": float(x["alone"].mean())} for r, x in w.items()}, "ratio_to_8": ratios(w), "diff_64_32": mean_band(w[64]["met"] - w[32]["met"])}
    dump(out, "a3699_main.json")
    wcsv(RES / "by_rate.csv", [{"leave_pct": r, **{q: float(x[0]) for q, x in out["by_rate"][str(r)].items()}} for r in rates])
    wcsv(RES / "steps.csv", [{"step": s, **{q: (float(x[q][0]) if isinstance(x[q], tuple) else x[q]) for q in x}} for s, x in out["steps"].items()])
    wcsv(RES / "places.csv", [{"rule": n, **{f"{q}_{r}": x["ratio_to_8"][str(r)][q][0] for q in ("met", "alone") for r in (4, 16, 32)}, "met_64_minus_32": x["diff_64_32"][0]}
                              for n, x in [("主な場", {"ratio_to_8": ratios(v), "diff_64_32": out["steps"]["32→64"]["met"]})] + list(out["places"].items()) + [("作り直し" + k, x) for k, x in out["remake"].items()]])
    wcsv(DATA / "per_party.csv", [{"party": i + 1, **{f"{q}_{r}": float(v[r][q][i]) for r in (4, 8, 16, 32) for q in ("met", "alone")}} for i in range(len(v[8]["met"]))])
    # ---- 図1 ----
    B = out["by_rate"]; fig, axes = plt.subplots(1, 2, figsize=(11, 4.6)); xs = range(len(rates)); lab = [f"{r}%" for r in rates]
    for ax, q, t, yl, top, u in [(axes[0], "met", "この場では、頭打ちのあとわずかに減る", "話した相手（人）", 43, "人"), (axes[1], "alone", "この場では、1人でいる時間は増え続ける", "90分のうち1人でいる時間（%）", 60, "%")]:
        y = [B[str(r)][q][0] for r in rates]; ax.plot(xs, y, color=ORANGE, lw=1.2)
        for i, r in enumerate(rates):
            c = BLUE if r == 8 else BROWN if (r == 64 and q == "met") else ORANGE
            ax.plot(i, y[i], "o", color=c, ms=9, label={8: "8%（共通の場）", 16: "割合を変えた会"}.get(r) if c != BROWN else "32%より減る例"); ax.text(i + (0 if q == "met" else -.1), y[i] + top * .035, f"{y[i]:.2f}", ha="center" if q == "met" else "right", fontsize=9.5)
        ax.set_xticks(xs); ax.set_xticklabels(lab); ax.set_xlim(-.6, 5.4); ax.set_xlabel("1分に輪を抜ける割合（1目盛りで2倍）"); ax.set_ylabel(yl); ax.set_ylim(0, top); ax.set_title(t)
    axes[0].axhline(PEOPLE - 1, color=INK, ls=":", lw=1.2); axes[0].text(-.5, PEOPLE - .6, "上限の39人", fontsize=9.5, va="bottom"); axes[0].legend(frameon=False, loc="lower right", fontsize=10); axes[1].legend(frameon=False, loc="upper left", fontsize=10)
    fig.tight_layout(); save(fig, "a3699_met_and_alone.png", SRC)
    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4)); st = list(out["steps"])
    for ax, q, t, yl in [(axes[0], "met", "話した相手の増え", "人"), (axes[1], "alone_min", "1人でいる時間の増え", "分")]:
        for i, s in enumerate(st):
            y = out["steps"][s][q]; ax.bar(i, y[0], width=.6, color=BROWN if y[0] < 0 else ORANGE); ax.errorbar(i, y[0], yerr=err(y), color=INK, lw=1, capsize=3)
            ax.text(i, max(y[2], 0) + .2, signed(y[0]), ha="center", fontsize=9.5)
        ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(len(st))); ax.set_xticklabels([s + "%" for s in st], fontsize=9.5); ax.set_ylim(-1.5, 14.5); ax.set_title(t); ax.set_ylabel(f"1段で増えた分（{yl}）"); ax.set_xlabel("輪を抜ける割合を2倍にした段")
    fig.tight_layout(); save(fig, "a3699_steps.png", SRC + "。茶色は減った段、細い縦線は平均の幅")
    # ---- 図3 ----
    rows = [("主な場", {"ratio_to_8": ratios(v)}, None)] + [(n, x, GRAY) for n, x in out["places"].items()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); mk = {4: "v", 16: "o", 32: "s"}; nm = {4: "半分（4%）", 16: "2倍（16%）", 32: "4倍（32%）"}
    for ax, q, t in [(axes[0], "met", "話した相手"), (axes[1], "alone", "1人でいる時間")]:
        for i, (n, x, c) in enumerate(rows):
            for r in (4, 16, 32):
                ax.plot(x["ratio_to_8"][str(r)][q][0], i, mk[r], color=c or ORANGE, ms=8, label=nm[r] if i == 0 else None)
        ax.axvline(1, color=INK, ls=":", lw=1); ax.set_title(t); ax.set_xlabel("8%の会の何倍か")
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[0] for r in rows], fontsize=9.5); axes[0].set_ylim(len(rows) - .5, -.6); axes[0].set_xlim(.5, 1.5); axes[1].set_xlim(.4, 3.1)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.6, -.07)); fig.suptitle("決まりを1つ変えても、2倍・4倍で両方が増え、半分で両方が減る", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3699_places.png", SRC, y=-.08)


if __name__ == "__main__":
    main()
