"""3686 壁と天井ではね返る声を半分に減らすと、まわりの声は何デシベル下がり、聞こえる卓の割合は12卓と15卓の部屋でそれぞれ何ポイント増えるのか？（会場の話し声）

卓の場所は同じまま、はね返って部屋全体に広がる分の強さだけを半分にする。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, place_tables, reach, settle, heard, limit_around, field_check, rounded, mean_band, ratio_band,
                    to_db, to_power, round_half_up, FIELD_EXPECTED, FIELD_SEED, ROOMS, GAP, SIZE, SLOPE, START, EVEN_AT, LISTEN,
                    LINE, CAP, WALL, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, BROWN)

SRC = "出典：作成者が置いた架空の会場（乱数の種 3681、2,000通りの部屋。記事%d）"
MAIN = "主な場"
SETTINGS = {  # 1つだけ変えた置き方
    MAIN: {}, "上げ方4割": {"slope": 0.4}, "上げ方6割": {"slope": 0.6}, "上げ始め50デシベル": {"start": 50.0},
    "はね返る声2倍": {"even_at": EVEN_AT / 2 ** 0.5}, "はね返る声半分": {"even_at": EVEN_AT * 2 ** 0.5},
    "卓の間1.7m以上": {"gap": 1.7}, "相手まで0.7m": {"listen": 0.7}, "部屋18m×12m": {"size": (18.0, 12.0)}}
REMAKE = [368101, 368102, 368103, 368104, 368105]


class Hall:
    """1つの置き方の会場2,000通り。seed は場の種、extra は場面で引く乱数の2つ目の番号"""
    def __init__(self, seed=FIELD_SEED, extra=0, slope=SLOPE, start=START, even_at=EVEN_AT, gap=GAP, listen=LISTEN, size=SIZE):
        self.slope, self.start, self.even_at, self.gap, self.listen, self.size = slope, start, even_at, gap, listen, size
        self.extra, self.u = extra, draw_field(seed)

    def lay(self, n, half=False):
        return place_tables(self.u, n, self.gap, self.size, half=half)

    def run(self, xy, even_at=None, **kw):
        g = reach(xy, xy, self.even_at if even_at is None else even_at)
        return settle(g, **{"slope": self.slope, "start": self.start, **kw})

    def ok(self, a, v, line=LINE):
        """聞こえる卓の割合（%）、部屋ごと"""
        return heard(a, v, line, self.listen).mean(1) * 100


def band(x):
    m, lo, hi = mean_band(x)
    return {"mean": m, "lo": lo, "hi": hi}


def three(r):
    return {"mean": r[0], "lo": r[1], "hi": r[2]}


def collect(measure):
    """主な場、場の作り直し5通り、1つだけ変えた置き方8通りの値をまとめる"""
    halls = {k: Hall(**c) for k, c in SETTINGS.items()}
    main = measure(halls[MAIN]); again = [measure(Hall(s, 101 + i)) for i, s in enumerate(REMAKE)]
    remake = {}
    for k, x in main.items():
        y = [float(z[k].mean()) for z in again]; m = float(x.mean())
        remake[k] = {"main": m, "values": y, "min": min(y), "max": max(y), "main_inside": bool(min(y) <= m <= max(y))}
    settings = {n: {k: float(x.mean()) for k, x in measure(h).items()} for n, h in halls.items()}
    return halls[MAIN], main, {"main": {k: band(x) for k, x in main.items()}, "remake": remake, "settings": settings}


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in r) + "\n")


def write(no, out, rooms):
    """結果の json と、置き方・作り直しの表、部屋ごとの値を書き出す"""
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = list(out["main"])
    wcsv(RES / "settings.csv", ["setting"] + ks, [[n] + [d[k] for k in ks] for n, d in out["settings"].items()])
    wcsv(RES / "remake.csv", ["item", "main"] + [str(s) for s in REMAKE] + ["min", "max"],
         [[k, d["main"]] + d["values"] + [d["min"], d["max"]] for k, d in out["remake"].items()])
    rk = list(rooms)
    wcsv(DATA / "rooms.csv", ["room"] + rk, [[i + 1] + [rooms[k][i] for k in rk] for i in range(ROOMS)])


def txt(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"

HALF = 2 ** 0.5   # はね返る分の強さを半分にするときに EVEN_AT へ掛ける値


def measure(h, tables=(12, 15, 18)):
    o = {}
    for n in tables:
        xy = h.lay(18)[:, :n]; e = h.even_at * HALF; a, v = h.run(xy); b, w = h.run(xy, e)
        o[f"drop_{n}"] = (a - b).mean(1)
        o[f"drop_no_raise_{n}"] = (h.run(xy, slope=0.)[0] - h.run(xy, e, slope=0.)[0]).mean(1)
        for l in (3., 2., 4.):
            s, t = h.ok(a, v, l), h.ok(b, w, l)
            o[f"before_{n}_line{l:.0f}"], o[f"after_{n}_line{l:.0f}"], o[f"gain_{n}_line{l:.0f}"] = s, t, t - s
    return o


def main():
    t0 = time.time(); h, m, out = collect(measure); out = {"field_check": check(), **out}; xy = h.lay(24)
    out["raise_ratio"] = {str(n): three(ratio_band(m[f"drop_{n}"], m[f"drop_no_raise_{n}"])) for n in (12, 15, 18)}
    out["gain_15_minus_12"] = {n: d["gain_15_line3"] - d["gain_12_line3"] for n, d in out["settings"].items()}
    out["limit_around"] = float(limit_around())
    # もとのまわりの声が、式の線のどちら側にどれだけいるか
    lim = limit_around(); out["where_before"] = {}
    for n in (12, 15, 18):
        a = h.run(xy[:, :n])[0]; near = (a > lim) & (a <= lim + m[f"drop_{n}"].mean())
        out["where_before"][str(n)] = {"already_heard_pct": float((a <= lim).mean() * 100), "over_within_drop_pct": float(near.mean() * 100),
                                       "over_more_pct": float((a > lim + m[f"drop_{n}"].mean()).mean() * 100)}
    out["no_bounce"] = {}
    for n in (12, 15):
        a = h.run(xy[:, :n])[0]; c, z = h.run(xy[:, :n], 1e9)
        out["no_bounce"][str(n)] = {"drop": band((a - c).mean(1)), "heard": band(h.ok(c, z))}
    out["by_tables"] = []
    for n in range(6, 25):
        s, t = h.ok(*h.run(xy[:, :n])), h.ok(*h.run(xy[:, :n], EVEN_AT * HALF))
        out["by_tables"].append({"tables": n, "before": float(s.mean()), "after": float(t.mean()), "gain": float((t - s).mean())})
    write(3686, out, {f"{k}_{n}{s}": m[f"{k}_{n}{s}"] for n in (12, 15) for k, s in (("drop", ""), ("before", "_line3"), ("after", "_line3"))})
    wcsv(DATA / "by_tables.csv", ["tables", "before", "after", "gain"], [[d["tables"], d["before"], d["after"], d["gain"]] for d in out["by_tables"]])

    k = out["main"]
    # 図1：下がるデシベルと、聞こえる卓
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    for j, n in enumerate((12, 15, 18)):
        z = k[f"drop_{n}"]; ax[0].bar(j, z["mean"], 0.5, color=ORANGE); ax[0].text(j, z["mean"] + 0.05, txt(z["mean"]), ha="center", fontsize=9.5)
        ax[0].errorbar(j, z["mean"], [[z["mean"] - z["lo"]], [z["hi"] - z["mean"]]], color=INK, lw=1, capsize=2)
        for s, c, nm, lab in ((-0.19, BLUE, "before", "はね返る声がもとのまま"), (0.19, ORANGE, "after", "はね返る声が半分")):
            z = k[f"{nm}_{n}_line3"]; ax[1].bar(j + s, z["mean"], 0.36, color=c, label=lab if j == 0 else None); ax[1].text(j + s, z["mean"] + 2.5, txt(z["mean"], 1), ha="center", fontsize=9)
            ax[1].errorbar(j + s, z["mean"], [[z["mean"] - z["lo"]], [z["hi"] - z["mean"]]], color=INK, lw=1, capsize=2)
    for x in ax: x.set_xticks(range(3)); x.set_xticklabels(["12卓", "15卓", "18卓"])
    ax[0].set_ylim(0, 2.6); ax[0].set_ylabel("まわりの声の下がり（デシベル）"); ax[0].set_title("下がるデシベルは、ほぼ同じ", fontsize=12)
    ax[1].set_ylim(0, 114); ax[1].set_yticks(range(0, 101, 20)); ax[1].set_ylabel("聞こえる卓の割合（%、線3）"); ax[1].legend(frameon=False, fontsize=9, loc="upper right"); ax[1].set_title("聞こえる卓の増えは、主な場では15卓が大きい", fontsize=12)
    fig.tight_layout(); save(fig, "a3686_drop_and_heard.png", SRC % 3686 + "。線3＝まわりより3デシベル以上大きければ「聞こえる」")

    # 図2：置き方で、どちらが多く増えるかが変わる
    rows = [(n, out["settings"][n]["gain_12_line3"], out["settings"][n]["gain_15_line3"]) for n in SETTINGS]
    rows += [(f"「聞こえる」の線{l}", k[f"gain_12_line{l}"]["mean"], k[f"gain_15_line{l}"]["mean"]) for l in (2, 4)]
    fig, ax = plt.subplots(figsize=(8.8, 5.0)); y = np.arange(len(rows))[::-1]
    for yy, (n, g12, g15) in zip(y, rows):
        c = BROWN if g12 > g15 else ORANGE if n == MAIN else GRAY
        ax.plot([g12, g15], [yy, yy], color=c, lw=1.5, zorder=1); ax.scatter(g12, yy, marker="o", s=75, color=c, zorder=2); ax.scatter(g15, yy, marker="s", s=75, facecolor="white", edgecolor=c, lw=2, zorder=2)
        lo, hi = sorted((g12, g15)); ax.text(lo - 1.8, yy, txt(lo, 1), ha="right", va="center", fontsize=9); ax.text(hi + 1.8, yy, txt(hi, 1), ha="left", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(-9, 92); ax.set_xticks(range(0, 91, 20)); ax.set_xlabel("はね返る声を半分にしたときの、聞こえる卓の増え（ポイント）")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", color=INK, ms=8), Line2D([], [], marker="s", ls="", mfc="white", mec=INK, mew=1.6, ms=8)] + [Line2D([], [], color=c, lw=3) for c in (ORANGE, GRAY, BROWN)]
    ax.legend(hs, ["12卓", "15卓", "主な場", "15卓のほうが多く増える", "12卓のほうが多く増える"], frameon=False, fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(0.4, -0.13), columnspacing=1.2, handletextpad=0.5)
    ax.set_title("12卓と15卓のどちらが多く増えるかは、置き方で入れかわる")
    save(fig, "a3686_which_gains_more.png", SRC % 3686, y=-0.06)

    # 図3：卓の数ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); x = [d["tables"] for d in out["by_tables"]]
    ax.plot(x, [d["before"] for d in out["by_tables"]], "o-", color=BLUE, label="はね返る声がもとのまま"); ax.plot(x, [d["after"] for d in out["by_tables"]], "o-", color=ORANGE, label="はね返る声が半分")
    for n in (12, 15):
        d = out["by_tables"][n - 6]; ax.plot([n, n], [d["before"], d["after"]], color=INK, lw=1, ls=":"); ax.text(n + 0.12, (d["before"] + d["after"]) / 2, f"+{txt(d['gain'], 1)}", fontsize=9.5, ha="left", va="center")
    ax.set_xticks(range(6, 25, 3)); ax.set_ylim(0, 104); ax.set_xlabel("部屋の卓の数"); ax.set_ylabel("聞こえる卓の割合（%、線3）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("聞こえる卓が急に減る所が、卓の多いほうへずれる"); save(fig, "a3686_by_tables.png", SRC % 3686 + "。線3＝まわりより3デシベル以上大きければ「聞こえる」")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
