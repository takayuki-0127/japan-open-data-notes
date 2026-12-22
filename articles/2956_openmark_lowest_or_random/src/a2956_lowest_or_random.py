"""2956 運に頼るとき、印のありそうな割合がいちばん低いマスを選ぶのと、でたらめに選ぶのとで、最後まで開けられる割合はどれだけ違うのか？（マスを開けるパズル）

同じ盤を、運に頼る1手の選び方だけを変えて解く。印を開けたらそこで終わり。印を1つも開けずに最後まで開けた盤を数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2956）。作成者が置いた架空の場（乱数の種 2949）"
NAME = {SMALL: "9×9", LARGE: "30×16"}
MAIN_COLOR = {SMALL: COL["small"], LARGE: COL["large"]}


def share(flag):
    """割合（%）・標準誤差・95%の幅"""
    n = len(flag); p = 100 * int(np.sum(flag)) / n; se = se_pct(p, n)
    return {"value": p, "se": se, "low": p - 1.96 * se, "high": p + 1.96 * se, "boards": n}


def mean_of(x, k=1.0):
    """平均・標準誤差・95%の幅"""
    x = np.asarray(x, dtype=float); m = k * float(x.sum()) / len(x); se = k * se_mean(x)
    return {"value": m, "se": se, "low": m - 1.96 * se, "high": m + 1.96 * se, "boards": len(x)}


def diff_pt(a, b):
    """同じ盤どうしの差 a−b（ポイント）"""
    return mean_of(a.astype(float) - b.astype(float), 100)


def err(items):
    return 1.96 * np.array([i["se"] for i in items])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def flat(row):
    out = {}
    for k, v in row.items():
        if isinstance(v, dict):
            out.update({k if a == "value" else f"{k}_{a}": b for a, b in v.items()})
        else:
            out[k] = v
    return out


def write_csv(path, rows):
    rows = [flat(r) for r in rows]
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")


def start():
    got = field_check()
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


DENS = (.10, .15, .20)


def per_guess(r):
    """運に頼った1回あたりの、印だった割合（%）。盤を1つの単位にした標準誤差"""
    g, h = r["guesses"].astype(float), r["hits"].astype(float); p = h.sum() / g.sum()
    se = 100 * se_mean(h - p * g) / g.mean()
    return {"value": 100 * float(p), "se": se, "low": 100 * float(p) - 1.96 * se, "high": 100 * float(p) + 1.96 * se, "guesses": int(g.sum())}, (h - p * g) / g.mean()


def run(field, d, around=True):
    mk = place(field, d, around=around)
    a, b = (solve(mk, field, guess=g, stop="hit") for g in ("low", "random"))
    s = ~a["solved"]; assert (a["solved"] == b["solved"]).all()
    (pa, ra), (pb, rb) = per_guess(a), per_guess(b)
    se = 100 * se_mean(rb - ra); dv = pb["value"] - pa["value"]
    wa, wb = a["win"], b["win"]
    return {"size": NAME[field["size"]], "density": d, "marks": n_marks(d, field["size"]), "first_rule": "周りも" if around else "1マスだけ",
            "win_low": share(wa), "win_random": share(wb), "win_diff": diff_pt(wa, wb), "win_times": float(wa.sum() / wb.sum()),
            "hit_low": pa, "hit_random": pb, "hit_diff": {"value": dv, "se": se, "low": dv - 1.96 * se, "high": dv + 1.96 * se},
            "first_hit_low": share(a["first_hit"][s] == 1), "first_hit_random": share(b["first_hit"][s] == 1),
            "first_hit_diff": diff_pt(b["first_hit"][s] == 1, a["first_hit"][s] == 1),
            "guesses_low": float(a["guesses"][s].mean()), "guesses_random": float(b["guesses"][s].mean()),
            "no_luck": share(a["solved"]), "stopped_boards": int(s.sum()),
            "stopped_win_low": share(wa[s]), "stopped_win_random": share(wb[s]), "stopped_win_diff": diff_pt(wa[s], wb[s]),
            "both_win": int((wa & wb & s).sum()), "only_low_win": int((wa & ~wb).sum()), "only_random_win": int((~wa & wb).sum()), "neither_win": int((~wa & ~wb).sum())}


def main():
    t0 = time.time(); out = start(); rows = []
    for size, n in ((SMALL, N_BOARDS), (LARGE, 4000)):
        fd = make_field(size, n)
        for ar in ((True, False) if size == SMALL else (True,)):
            for d in DENS:
                rows.append(run(fd, d, ar)); print(NAME[size], ar, d, round(time.time() - t0, 1), flush=True)
    m = rows[2]; out["main"] = m; out["settings"] = rows; out["remake"] = []
    for k in range(1, 6):
        r = run(make_field(SMALL, seed=295600 + k), .20)
        out["remake"].append({"seed": 295600 + k, **{q: r[q] for q in ("win_low", "win_random", "win_diff", "hit_low", "hit_random")}})
    finish(out, "a2956_main.json")
    write_csv(RES / "settings.csv", rows); write_csv(RES / "remake.csv", out["remake"])
    pairs = [("どちらも最後まで開けた", m["both_win"]), ("低いマスを選ぶ時だけ", m["only_low_win"]), ("でたらめの時だけ", m["only_random_win"]), ("どちらも印を開けた", m["neither_win"])]
    write_csv(DATA / "pairs_9x9_20.csv", [{"kind": k, "boards": v} for k, v in pairs])

    # 図1：最後まで開けられる割合
    x = np.arange(3); wd = .38
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), sharey=True)
    for ax, size in zip(axes, (SMALL, LARGE)):
        rs = [r for r in rows if r["size"] == NAME[size] and r["first_rule"] == "周りも"]
        for off, key, c, lab in ((-wd / 2, "win_low", MAIN_COLOR[size], "見込みがいちばん低いマスを選ぶ"), (wd / 2, "win_random", COL["random_guess"], "でたらめに選ぶ")):
            v = [r[key] for r in rs]
            ax.bar(x + off, [i["value"] for i in v], wd, color=c, yerr=err(v), error_kw={"ecolor": INK, "lw": 1, "capsize": 3}, label=lab)
            for xi, i in zip(x + off, v):
                ax.text(xi, i["value"] + 1.96 * i["se"] + 1.2, t(i["value"]) + "%", ha="center", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{100 * r['density']:.0f}%\n（印{r['marks']}個）" for r in rs]); ax.set_xlabel("印の密度")
        ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_title(f"{NAME[size]}の盤（{rs[0]['win_low']['boards']:,}枚）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("印を開けずに最後まで開けた盤（%）"); fig.suptitle("全部の盤で見た差は、密度が高いほど大きい", y=1.0); fig.tight_layout()
    save(fig, "a2956_win_share.png", SRC + "。細い棒は95%の幅")

    # 図2：1手あたりと1枚あたり
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.5))
    for ax, keys, tt, yl in ((axes[0], ("hit_low", "hit_random"), "運に頼った1手", "印だった割合（%）"),
                             (axes[1], ("stopped_win_low", "stopped_win_random"), f"途中で止まった盤（{m['stopped_boards']:,}枚）", "最後まで開けた割合（%）"),
                             (axes[2], ("win_low", "win_random"), "全部の盤（10,000枚）", "最後まで開けた割合（%）")):
        v = [m[k] for k in keys]; top = 40 if ax is axes[0] else 90
        for i, (q, c, lab) in enumerate(zip(v, (COL["small"], COL["random_guess"]), ("見込みがいちばん低いマス", "でたらめ"))):
            ax.bar(i, q["value"], .55, color=c, yerr=1.96 * q["se"], error_kw={"ecolor": INK, "lw": 1, "capsize": 3}, label=lab)
            ax.text(i, q["value"] + 1.96 * q["se"] + top * .012, t(q["value"]) + "%", ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["低いマス", "でたらめ"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, top); ax.set_ylabel(yl)
        dd = abs(v[0]["value"] - v[1]["value"]); ax.set_title(f"{tt}\n差 {t(dd)}ポイント", fontsize=11.5)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("9×9・密度20%：1手の差と、盤1枚の差は同じではない", y=1.02); fig.tight_layout()
    save(fig, "a2956_move_and_board.png", SRC + "。細い棒は95%の幅")

    # 図3：同じ盤で並べる
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    face = ["white", COL["small"], COL["random_guess"], "white"]
    for i, ((k, v), c) in enumerate(zip(pairs, face)):
        ax.bar(i, v, .6, color=c, edgecolor=INK, lw=.8, label={1: "見込みがいちばん低いマスを選ぶ", 2: "でたらめに選ぶ", 0: "選び方で結果が変わらない"}.get(i))
        ax.text(i, v + 40, f"{v:,}枚", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(["どちらも\n最後まで開けた", "低いマスの時だけ\n最後まで開けた", "でたらめの時だけ\n最後まで開けた", "どちらも\n印を開けた"])
    ax.set_ylabel("盤の数"); ax.set_ylim(0, max(v for _, v in pairs) * 1.35); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"9×9・密度20%で途中で止まった{m['stopped_boards']:,}枚を、同じ盤どうしで比べる")
    save(fig, "a2956_same_boards.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
