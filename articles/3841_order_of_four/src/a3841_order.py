"""3841 20組の札を、同じだけ覚えられる4人が順にめくるとき、始めの人から4番目の人までの取る組の平均は、
全部覚えられる4人と8枚だけ覚えられる4人とで、どう並ぶのか？（札合わせ）

始める人を回ごとに順に入れかえ、取った組を「始めた人から何番目か」で並べ直して平均する。
"""
import csv, json, sys, time
from common import *


def clean(v):
    """json に書く形にする（小数は四捨五入で6桁）"""
    if isinstance(v, dict):
        return {str(k): clean(t) for k, t in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(t) for t in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 6)
    return v


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head); w.writerows([[clean(v) for v in r] for r in rows])


def checked_field():
    """共通の場の確かめの値と照らし、違えば止める"""
    got = rounded(field_check())
    if got != FIELD_EXPECTED:
        raise RuntimeError("共通の場の確かめの値と違う")
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": True}


def remake_range(main, values):
    """作り直しの範囲と、主な値がその中か"""
    v = [float(x) for x in values]
    return {"main": float(main), "low": min(v), "high": max(v), "inside": bool(min(v) <= main <= max(v)), "each": v}


def show(v, nd):
    """四捨五入して、桁をそろえた字にする"""
    return f"{round_half_up(v, nd):.{nd}f}"


def step(name):
    print(name, "CPU", round(time.process_time(), 1), flush=True)

SEED = 3841
SRC = "出典：作成者が置いた架空の絵札（乱数の種 3841）"
GAMES = 50_000                 # 主な値と作り直しの回数（差が小さいため多くする）
AGAIN = range(384101, 384106)  # 作り直し5通りの種
NAMES = ["1番目", "2番目", "3番目", "4番目", "5番目"]


def turns(m, people=4, seed=SEED, runs=RUNS, **kw):
    """始めた人からの番の順に並べた、取った組［回×番］"""
    return by_turn(play((m,) * people, seed=seed, runs=runs, **kw))


def row(x):
    return {"runs": len(x), "turns": [mean_band(x[:, j]) for j in range(x.shape[1])], "gap": float(np.ptp(x.mean(0))),
            "order": [int(j) + 1 for j in np.argsort(-x.mean(0))]}


def pair_gap(x, a, b):
    """a番目と b番目の差。同じ回の中の差の平均と幅"""
    return mean_band(x[:, a - 1] - x[:, b - 1])


def top_alone(x):
    """1人だけで1位になった回の割合と、1位が2人以上いた回の割合"""
    top = x == x.max(1)[:, None]; alone = top.sum(1) == 1
    return {"alone_pct": [share_band(alone & top[:, j]) for j in range(x.shape[1])], "shared_pct": share_band(~alone)}


def together(w):
    """作り直し5通りを1つに合わせた、番ごとの平均と、1番目と4番目の差"""
    x = np.concatenate(w); return {**row(x), "first_minus_fourth": pair_gap(x, 1, 4)}


def main():
    out = {"field_check": checked_field()}; step("場の確かめ")
    big = {"all": turns(ALL, runs=GAMES), "m8": turns(8, runs=GAMES)}
    out["main"] = {k: {**row(x), **top_alone(x), "first_minus_fourth": pair_gap(x, 1, 4), "second_minus_third": pair_gap(x, 2, 3),
                       "ends_minus_middle": mean_band((x[:, 0] + x[:, 3] - x[:, 1] - x[:, 2]) / 2)} for k, x in big.items()}
    step("主な値")
    out["remakes"] = {}
    for k, m in (("all", ALL), ("m8", 8)):
        w = [turns(m, seed=s, runs=GAMES) for s in AGAIN]; z = [x.mean(0) for x in w]
        out["remakes"][k] = {"turns": [remake_range(big[k][:, j].mean(), [v[j] for v in z]) for j in range(4)],
                             "first_minus_fourth": remake_range((big[k][:, 0] - big[k][:, 3]).mean(), [v[0] - v[3] for v in z]),
                             "together": together(w)}
    step("作り直し")
    # 組の数を変える（全部覚える4人。20組は主な値）
    out["pairs"] = []
    for n in (10, *range(16, 25), 30, 40):
        r = out["main"]["all"] if n == PAIRS else row(turns(ALL, pairs=n))
        r = {"pairs": n, **{a: r[a] for a in ("runs", "turns", "gap", "order")}}
        if 16 <= n <= 24 and n != PAIRS:            # いちばん多い番が、作り直し3通りでも同じか
            r["remake_order"] = [row(turns(ALL, pairs=n, seed=s))["order"] for s in AGAIN[:3]]
        out["pairs"].append(r)
    out["pairs_m8"] = [{"pairs": n, **row(turns(8, pairs=n))} for n in (10, 40)]
    step("組の数")
    out["memory"] = [{"keep": m, **row(turns(m))} for m in (10, 12, 16)]
    out["memory_remakes"] = {}
    for i, m in ((0, 10), (1, 12)):
        w = [turns(m, seed=s) for s in AGAIN]; z = [x.mean(0) for x in w]
        out["memory_remakes"][f"m{m}"] = {"turns": [remake_range(out["memory"][i]["turns"][j][0], [v[j] for v in z]) for j in range(4)], "together": together(w)}
    step("覚える枚数")
    out["people"] = [{"people": p, **row(turns(ALL, people=p))} for p in (2, 3, 5)]
    out["rules"] = [{"name": name, **row(turns(ALL, **kw))} for name, kw in
                    (("2枚目に、4人とも見たことのある札をめくる", {"second": "seen"}), ("分かった組を後回しにする", {"hold": True}),
                     ("取っても続けてめくれない", {"again": False}))]
    step("決まり")
    (RES / "a3841_main.json").write_text(json.dumps(clean(out), ensure_ascii=False, indent=1), encoding="utf-8")

    flat = lambda r: [r["runs"]] + [r["turns"][j][i] if j < len(r["turns"]) else "" for j in range(5) for i in range(3)]
    head = ["回数"] + [f"{n}{a}" for n in NAMES for a in ("の組", "の幅の下", "の幅の上")]
    rows = [["主な場", "全部", 4, 20, *flat(out["main"]["all"])], ["主な場", "8枚", 4, 20, *flat(out["main"]["m8"])]]
    rows += [["組の数", "全部", 4, r["pairs"], *flat(r)] for r in out["pairs"] if r["pairs"] != 20]
    rows += [["組の数", "8枚", 4, r["pairs"], *flat(r)] for r in out["pairs_m8"]]
    rows += [["覚える枚数", f"{r['keep']}枚", 4, 20, *flat(r)] for r in out["memory"]]
    rows += [["人の数", "全部", r["people"], 20, *flat(r)] for r in out["people"]]
    rows += [[r["name"], "全部", 4, 20, *flat(r)] for r in out["rules"]]
    write_csv(RES / "places.csv", ["変えた所", "覚える枚数", "人の数", "組の数", *head], rows)
    write_csv(DATA / "taken_counts.csv", ["取った組"] + [f"{a}・{n}の回の数" for a in ("全部", "8枚") for n in NAMES[:4]],
              [[i] + [int((big[k][:, j] == i).sum()) for k in ("all", "m8") for j in range(4)] for i in range(21)])

    # ---- 図1：主な場 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, k, c, t in ((axes[0], "all", BLUE, "全部覚える4人"), (axes[1], "m8", ORANGE, "8枚覚える4人")):
        for j, (m, lo, hi) in enumerate(out["main"][k]["turns"]):
            ax.bar(j, m, color=c, width=.6); ax.plot([j, j], [lo, hi], color=INK, lw=1.6)
            ax.scatter([j + .2] * 5, out["remakes"][k]["turns"][j]["each"], s=14, color=GRAY, edgecolor="white", lw=.4, zorder=3)
            ax.text(j, m + .25, show(m, 2), ha="center", fontsize=11, bbox=dict(fc="white", ec="none", pad=.6))
        ax.axhline(5, color=INK, ls=":", lw=1.2); ax.set_xticks(range(4)); ax.set_xticklabels(NAMES[:4]); ax.set_title(t); ax.set_ylim(0, 7.6)
    axes[0].set_ylabel("取る組の平均（20組のうち）")
    axes[1].legend([plt.Line2D([], [], color=INK, lw=1.6), plt.Line2D([], [], color=GRAY, marker="o", ls="", ms=5), plt.Line2D([], [], color=INK, ls=":")],
                   ["平均の幅", "作り直し5通り", "4人が同じなら5組"], frameon=False, fontsize=9, loc="upper right", ncol=3, columnspacing=1, handlelength=1.4)
    fig.suptitle("20組の札：全部覚える4人では差が出て、8枚の4人ではほぼ並ぶ", y=1.0); fig.tight_layout()
    save(fig, "a3841_main.png", SRC + "。50,000回の平均")

    # ---- 図2：組の数を1組ずつ変える ----
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 7.6), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, [r for r in out["pairs"] if 16 <= r["pairs"] <= 24]):
        v = [t[0] for t in r["turns"]]; ax.bar(range(4), v, color=BLUE, width=.62); ax.axhline(r["pairs"] / 4, color=INK, ls=":", lw=1.2)
        for j, y in enumerate(v): ax.text(j, y + .22, show(y, 2), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6), fontweight="bold" if y == max(v) else "normal")
        ax.set_title(f"{r['pairs']}組" + ("（主な場）" if r["pairs"] == 20 else ""), fontsize=11); ax.set_ylim(0, 8.4); ax.set_xticks(range(4)); ax.set_xticklabels(NAMES[:4], fontsize=9)
    for ax in axes[:, 0]: ax.set_ylabel("取る組の平均")
    fig.suptitle("全部覚える4人：組の数を変えると、いちばん多い番が入れかわる", y=.99); fig.tight_layout()
    save(fig, "a3841_pairs.png", SRC + "。20,000回（20組は50,000回）の平均。点線は4人が同じときの組、太字はいちばん多い番")

    # ---- 図3：覚える枚数 ----
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 3.6), sharey=True)
    seq = [("8枚", out["main"]["m8"])] + [(f"{r['keep']}枚", r) for r in out["memory"]] + [("全部", out["main"]["all"])]
    for ax, (t, r) in zip(axes, seq):
        for j, (m, lo, hi) in enumerate(r["turns"]):
            ax.bar(j, m, color=BLUE if t == "全部" else ORANGE, width=.62); ax.plot([j, j], [lo, hi], color=INK, lw=1.4); ax.text(j, m + .24, show(m, 2), ha="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=.6))
        ax.axhline(5, color=INK, ls=":", lw=1.1); ax.set_title(f"{t}覚える4人", fontsize=11); ax.set_xticks(range(4)); ax.set_xticklabels(["1", "2", "3", "4"]); ax.set_xlabel("何番目の人か"); ax.set_ylim(0, 7)
    axes[0].set_ylabel("取る組の平均（20組のうち）")
    fig.suptitle("20組の札：番の順の差は、10枚の4人ではわずか、12枚の4人から大きくなる", y=1.0); fig.tight_layout()
    save(fig, "a3841_memory.png", SRC + "。20,000回（8枚と全部は50,000回）の平均。黒い線は平均の幅")


if __name__ == "__main__":
    main(); step("終わり")
