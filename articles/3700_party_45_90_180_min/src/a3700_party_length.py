"""3700 会を45分から90分、180分へ延ばすと、話した相手の数は何倍ずつになるのか？（立ち話の輪）

180分の会を1,000回動かし、同じ会の途中（45分・90分など）でも話した相手の数を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (hold_party, met_count, mean_band, ratio_band, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, PEOPLE,
                    RES, DATA, save, BLUE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3700）。架空の立ち話の会1,000回、乱数の種 3693"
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


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]
MAIN = (45, 90, 180)


def met_at(marks=MAIN, k=0, **kw):
    """分ごとの、会1回ずつの話した相手の平均"""
    p = party(k, minutes=180, marks=marks, **kw)
    return {t: x.mean(1) for t, x in p["met_mark"].items()}, p


def ratios(m, others=PEOPLE - 1):
    return {"met45": float(m[45].mean()), "met90": float(m[90].mean()), "met180": float(m[180].mean()), "r90_45": ratio_band(m[90], m[45]), "r180_90": ratio_band(m[180], m[90]),
            "met180_pct": 100 * float(m[180].mean()) / others}


def main():
    out = {"field_check": checked()}
    marks = tuple(range(5, 181, 5)); m, p = met_at(marks); top = PEOPLE - 1
    out["by_minute"] = {str(t): mean_band(m[t]) for t in marks}
    out["main"] = {**ratios(m), "r180_45": ratio_band(m[180], m[45]), "r30_15": ratio_band(m[30], m[15]), "r60_30": ratio_band(m[60], m[30]), "r120_60": ratio_band(m[120], m[60])}
    q90, q45 = m[90] / m[45], m[180] / m[90]
    out["each_party"] = {"r90_45_max": float(q90.max()), "r90_45_min": float(q90.min()), "r180_90_max": float(q45.max()), "r180_90_min": float(q45.min()), "r90_45_ge2": int((q90 >= 2).sum()), "r180_90_ge2": int((q45 >= 2).sum())}
    out["new_by_45"] = {f"{a + 1}〜{a + 45}分": mean_band(m[a + 45] - (m[a] if a else 0)) for a in (0, 45, 90, 135)}
    out["new_last90"] = mean_band(m[180] - m[90]); out["last90_minus_46_90"] = mean_band((m[180] - m[90]) - (m[90] - m[45]))
    c = m[45].mean() / top       # どの相手とも同じ見込みで出会うと置いた式（45分の値から）
    out["formula_from_45"] = {str(t): float(top * (1 - (1 - c) ** (t / 45))) for t in (15, 30, 60, 90, 120, 135, 180)}
    full = met_count(p["together"]); out["met_all_pct"] = 100 * float((full == top).mean())
    # 1人でいた時間の割合と、1人が話せる時間（輪の数×分÷40。式どおり）も、同じ会の途中で読む
    out["others"] = {str(t): {"alone_pct": mean_band((PEOPLE - p["inside"][:, :t]).mean(1) * 100 / PEOPLE), "speak": mean_band(p["circles"][:, :t].sum(1) / PEOPLE)} for t in MAIN}
    # ---- 会の人数を変える ----
    out["people"] = {str(n): ratios(met_at(people=n)[0], n - 1) for n in (20, 80)}
    out["remake"] = {str(k): ratios(met_at(k=k)[0]) for k in range(1, 6)}
    out["places"] = {n: ratios(met_at(**kw)[0]) for n, kw in PLACES.items()}
    dump(out, "a3700_main.json")
    wcsv(RES / "by_minute.csv", [{"minute": t, "met": x[0], "low": x[1], "high": x[2]} for t, x in ((t, out["by_minute"][str(t)]) for t in marks)])
    wcsv(RES / "places.csv", [{"rule": n, **{q: (float(x[q][0]) if isinstance(x[q], tuple) else x[q]) for q in ("met45", "met90", "met180", "r90_45", "r180_90", "met180_pct")}}
                              for n, x in [("主な場", out["main"])] + list(out["places"].items()) + [(f"{n}人の会", x) for n, x in out["people"].items()] + [("作り直し" + k, x) for k, x in out["remake"].items()]])
    wcsv(DATA / "per_party.csv", [{"party": i + 1, **{f"met_{t}min": float(m[t][i]) for t in (45, 90, 135, 180)}} for i in range(len(m[45]))])
    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); xs = [0] + list(marks); ax.plot(xs, [0] + [m[t].mean() for t in marks], color=BLUE, lw=2.2, label="数えた値（1,000回の平均）")
    a = float(m[45].mean()); ax.plot([0, 108], [0, a * 108 / 45], color=INK, ls="--", lw=1, label="45分の値から、時間に比例させた見込み")
    ax.axhline(top, color=INK, ls=":", lw=1.2); ax.text(2, top + .5, "上限の39人", fontsize=10)
    for t in MAIN:
        y = m[t].mean(); ax.plot(t, y, "o", color=BLUE, ms=9); ax.text(t + 2, y - (1 if t < 180 else 2.6), f"{t}分　{y:.2f}人", va="top", ha="left" if t < 180 else "right", fontsize=10.5)
    ax.set_xticks(range(0, 181, 15)); ax.set_xlim(0, 184); ax.set_ylim(0, 44); ax.set_xlabel("会の始まりからの時間（分）"); ax.set_ylabel("話した相手（人）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("この場では、会を2倍に延ばしても話した相手は2倍にならない"); save(fig, "a3700_by_minute.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, (n, x) in enumerate(out["new_by_45"].items()):
        ax.bar(i, x[0], width=.6, color=BLUE); ax.errorbar(i, x[0], yerr=err(x), color=INK, lw=1.2, capsize=4); ax.text(i, x[0] + .4, f"{x[0]:.2f}人", ha="center")
    ax.set_xticks(range(4)); ax.set_xticklabels(list(out["new_by_45"])); ax.set_ylim(0, 19); ax.set_ylabel("初めて話した相手（人）"); ax.set_title("45分ごとの新しい相手は、後ろへ行くほど減る（この場）"); save(fig, "a3700_new_by_45.png", SRC + "。細い縦線は平均の幅")
    # ---- 図3 ----
    rows = [("主な場（40人）", out["main"], BLUE)] + [(n, x, GRAY) for n, x in out["places"].items()] + [(f"会の人数を{n}人に", out["people"][n], GRAY) for n in ("20", "80")]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), sharey=True)
    for ax, q, t in [(axes[0], "r90_45", "45分から90分へ"), (axes[1], "r180_90", "90分から180分へ")]:
        for i, (n, x, c) in enumerate(rows):
            ax.plot(x[q][0], i, "o", color=c, ms=9); ax.text(x[q][0], i - .27, f"{x[q][0]:.3f}", ha="center", fontsize=9)
        ax.axvline(2, color=INK, ls=":", lw=1.3); ax.text(1.985, len(rows) - .65, "2倍", ha="right", fontsize=10); ax.set_xlim(1, 2.08); ax.set_title(t); ax.set_xlabel("話した相手の数は何倍か")
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[0] for r in rows], fontsize=9.5); axes[0].set_ylim(len(rows) - .4, -.7)
    fig.suptitle("試した置き方では、どれも2倍に届かない", y=1.0, fontsize=13); fig.tight_layout(); save(fig, "a3700_places.png", SRC)


if __name__ == "__main__":
    main()
