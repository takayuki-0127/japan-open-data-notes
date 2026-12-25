"""3697 4人から輪が分かれる決まりと、上限の8人まで分かれない決まりとで、話した相手の数と、1人が話せる時間はそれぞれ何%違うのか？（立ち話の輪）

同じ乱数の会1,000回を、輪が分かれ始める人数だけを変えて動かし、会ごとの値を比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (hold_party, mean_met, alone_pct, circle_size, mean_band, ratio_band, field_check, rounded, FIELD_EXPECTED,
                    FIELD_SEED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3697）。架空の立ち話の会1,000回、乱数の種 3693"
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
    a, b = circle_size(p)
    return {"met": mean_met(p), "speak": p["speak"].mean(1), "met5": mean_met(p, 5), "alone": alone_pct(p), "size": (a, b)}


def table(v, first):
    """会ごとの値から、平均・幅と、4人から分かれる決まりに対する倍率"""
    r = {"circle_size": ratio_band(*v["size"])}
    for q in ("met", "speak", "met5", "alone"):
        r[q] = mean_band(v[q]); r[q + "_ratio"] = ratio_band(v[q], first[q])
    return r


def two(k=0, **kw):
    """4人から分かれる決まりと、分かれない決まりを、同じ場で比べる"""
    a, b = values(party(k, **{**kw, "split_at": 4})), values(party(k, **{**kw, "split_at": None}))
    return {"met_4": float(a["met"].mean()), "met_never": float(b["met"].mean()), "met_ratio": ratio_band(b["met"], a["met"]),
            "speak_4": float(a["speak"].mean()), "speak_never": float(b["speak"].mean()), "speak_ratio": ratio_band(b["speak"], a["speak"])}


def main():
    out = {"field_check": checked()}
    # ---- 分かれ始める人数 ----
    starts = {"4人から": 4, "5人から": 5, "6人から（共通の場）": 6, "7人から": 7, "8人から": 8, "分かれない": None}
    v = {n: values(party(split_at=s)) for n, s in starts.items()}
    first, never = v["4人から"], v["分かれない"]
    out["by_start"] = {n: table(x, first) for n, x in v.items()}
    d = never["met"] - first["met"]; e = never["speak"] - first["speak"]
    out["runs"] = {"met_diff": mean_band(d), "speak_diff": mean_band(e), "never_fewer_met": int((d < 0).sum()), "same_met": int((d == 0).sum()),
                   "never_longer_speak": int((e > 0).sum())}
    # ---- 入れる人数の上限を変える（上限をそろえた比べ） ----
    out["caps"] = {str(c): (two(cap=c)) for c in (6, 8, 12)}
    out["remake"] = {str(k): two(k) for k in range(1, 6)}
    out["places"] = {n: two(**kw) for n, kw in PLACES.items() if "split_at" not in kw}
    dump(out, "a3697_main.json")
    wcsv(RES / "by_start.csv", [{"start": n, **{q: x[q][0] for q in x}} for n, x in out["by_start"].items()])
    wcsv(RES / "places.csv", [{"rule": n, **{q: (x[q][0] if isinstance(x[q], tuple) else x[q]) for q in x}}
                              for n, x in [("主な場", out["caps"]["8"])] + list(out["places"].items()) + [("作り直し" + k, x) for k, x in out["remake"].items()]
                              + [(f"上限{c}人", out["caps"][c]) for c in ("6", "12")]])
    wcsv(DATA / "per_party.csv", [{"party": i + 1, "met_split4": float(first["met"][i]), "met_never": float(never["met"][i]),
                                   "speak_split4": float(first["speak"][i]), "speak_never": float(never["speak"][i])} for i in range(len(d))])
    # ---- 図1 ----
    b = out["by_start"]; names = ["4人から", "6人から（共通の場）", "分かれない"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, q, yl, u in [(axes[0], "met", "話した相手（人）", "人"), (axes[1], "speak", "1人が話せる時間（分）", "分")]:
        for i, n in enumerate(names):
            x = b[n][q]
            ax.bar(i, x[0], width=.58, color=["white", BLUE, ORANGE][i], edgecolor=[ORANGE, BLUE, ORANGE][i], linewidth=2)
            ax.errorbar(i, x[0], yerr=err(x), color=INK, lw=1.2, capsize=4)
            ax.text(i, x[0] + .7, f"{x[0]:.2f}{u}", ha="center", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels(["4人から\n分かれる", "6人から\n（共通の場）", "8人まで\n分かれない"], fontsize=10)
        ax.set_ylim(0, 33); ax.set_ylabel(yl)
    axes[0].set_title("この場では、分かれないほうが相手は多い"); axes[1].set_title("この場では、分かれないほうが時間は短い")
    fig.tight_layout()
    save(fig, "a3697_two_values.png", SRC + "。細い縦線は平均の幅")
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = range(6); lab = ["4人から", "5人から", "6人から\n（共通の場）", "7人から", "8人から", "分かれない"]
    for q, mk, ls, n in [("met5_ratio", "s", "--", "合わせて5分以上の相手"), ("met_ratio", "o", "-", "話した相手"), ("speak_ratio", "^", ":", "1人が話せる時間")]:
        y = [(r[q][0] - 1) * 100 for r in b.values()]
        ax.plot(x, y, ls=ls, color=ORANGE, lw=1.6, marker=mk, ms=7, label=n)
        ax.plot([2], [y[2]], marker=mk, ms=9, color=BLUE, ls="none")
        ax.text(5.12, y[-1], signed(y[-1]) + "%", va="center", fontsize=10)
    ax.axhline(0, color=INK, lw=.8); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=10); ax.set_xlim(-.3, 5.8)
    ax.set_ylabel("4人から分かれる会との違い（%）"); ax.legend(frameon=False, loc="upper left", title="青い印は共通の場")
    ax.set_title("長く一緒の相手と話せる時間のほうが、大きく動く（この場）")
    save(fig, "a3697_by_start.png", SRC)
    # ---- 図3 ----
    rows = [("主な場", out["caps"]["8"], ORANGE)] + [(n, r, BROWN if n.startswith("人数によらず") else GRAY) for n, r in out["places"].items()]
    rows += [("上限を6人に（どちらの決まりも）", out["caps"]["6"], GRAY), ("上限を12人に（どちらの決まりも）", out["caps"]["12"], GRAY)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, q, t in [(axes[0], "met_ratio", "話した相手"), (axes[1], "speak_ratio", "1人が話せる時間")]:
        for i, (n, r, c) in enumerate(rows):
            y = (r[q][0] - 1) * 100; ax.plot(y, i, "o", color=c, ms=9); ax.text(y, i - .27, signed(y) + "%", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
        ax.axvline(0, color=INK, lw=.9, ls=":"); ax.set_title(t); ax.set_xlabel("分かれない会の、4人から分かれる会との違い（%）", fontsize=10)
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[0] for r in rows], fontsize=9.5); axes[0].set_ylim(len(rows) - .5, -.8)
    axes[0].set_xlim(-3, 26); axes[1].set_xlim(-37, 3)
    fig.suptitle("行き先を人数によらず選ぶ決まり（茶）では、相手の差がほとんど消える", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3697_places.png", SRC + "。どの行も、変えた決まりは1つだけ")


if __name__ == "__main__":
    main()
