"""3687 65デシベルの曲を流すと、3卓の部屋と12卓の部屋とで、まわりの声は何デシベルずつ上がるのか？（会場の話し声）

曲は部屋のどこでも同じ大きさで、話し声に合わせて変わらない。話す人は、曲も入れたまわりの大きさを見て声を上げる。場面の乱数は使わない。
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

MUSIC = 65.0   # 曲の大きさ（部屋のどこでも同じ、デシベル）


def measure(h, tables=(3, 12), levels=(MUSIC,)):
    o = {}; xy = h.lay(18)
    for n in tables:
        a, v = h.run(xy[:, :n]); o[f"without_{n}"] = a.mean(1)
        for l in (3., 2., 4.): o[f"heard_without_{n}_line{l:.0f}"] = h.ok(a, v, l)
        for m in levels:
            b, w = h.run(xy[:, :n], music=m); s = "" if m == MUSIC else f"_music{m:.0f}"
            o[f"with_{n}{s}"] = b.mean(1); o[f"rise_{n}{s}"] = (b - a).mean(1); o[f"voice_rise_{n}{s}"] = (w - v).mean(1)
            o[f"sum_only_{n}{s}"] = (to_db(to_power(a) + to_power(m)) - a).mean(1)
            for l in (3., 2., 4.): o[f"heard_with_{n}_line{l:.0f}{s}"] = h.ok(b, w, l)
    return o


def main():
    t0 = time.time(); h, m, out = collect(measure); out = {"field_check": check(), **out}
    out["heard_drop_12"] = {f"line{l}": band(m[f"heard_without_12_line{l}"] - m[f"heard_with_12_line{l}"]) for l in (2, 3, 4)}
    out["voice_came_back"] = {str(n): band(m[f"rise_{n}"] - m[f"sum_only_{n}"]) for n in (3, 12)}
    out["rooms_12_rise_not_smaller"] = int((m["rise_12"] >= m["rise_3"]).sum())
    out["rise_3_min_max"] = [float(m["rise_3"].min()), float(m["rise_3"].max())]
    out["music_levels"] = {k: band(x) for k, x in measure(h, (3, 12), (60., 70.)).items() if "music" in k}
    out["by_tables"] = []; ns = (2, 3, 4, 5, 6, 8, 10, 12, 15, 18)
    more = measure(h, ns, (60., 65., 70.))
    for n in ns:
        out["by_tables"].append({"tables": n, "without": float(more[f"without_{n}"].mean()), "rise_60": float(more[f"rise_{n}_music60"].mean()), "rise_65": float(more[f"rise_{n}"].mean()),
                                 "rise_70": float(more[f"rise_{n}_music70"].mean()), "sum_only_65": float(more[f"sum_only_{n}"].mean()),
                                 "heard_without": float(more[f"heard_without_{n}_line3"].mean()), "heard_with_65": float(more[f"heard_with_{n}_line3"].mean())})
    write(3687, out, {f"{k}_{n}": m[f"{k}_{n}"] for n in (3, 12) for k in ("without", "with", "rise")} | {"heard_without_12": m["heard_without_12_line3"], "heard_with_12": m["heard_with_12_line3"]})
    wcsv(DATA / "by_tables.csv", list(out["by_tables"][0]), [list(d.values()) for d in out["by_tables"]])

    k = out["main"]
    # 図1：まわりの大きさと、聞こえる卓
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.3))
    for j, n in enumerate((3, 12)):
        p, q = k[f"without_{n}"]["mean"], k[f"with_{n}"]["mean"]
        ax[0].plot([j, j], [p, q], color=GRAY, lw=1.5, zorder=1); ax[0].scatter(j, p, s=90, color=BLUE, zorder=2, label="曲なし" if j == 0 else None); ax[0].scatter(j, q, s=90, color=ORANGE, zorder=2, label="65デシベルの曲あり" if j == 0 else None)
        ax[0].text(j - 0.07, p - (0.35 if n == 12 else 0), txt(p), ha="right", va="center", fontsize=9.5); ax[0].text(j - 0.07, q + (0.35 if n == 12 else 0), txt(q), ha="right", va="center", fontsize=9.5)
        ax[0].text(j + 0.07, (p + q) / 2 - (1.3 if n == 3 else 0), f"+{txt(k[f'rise_{n}']['mean'])}", va="center", fontsize=11)
        for s, c, nm in ((-0.19, BLUE, "without"), (0.19, ORANGE, "with")):
            z = k[f"heard_{nm}_{n}_line3"]; ax[1].bar(j + s, z["mean"], 0.36, color=c, label={"without": "曲なし", "with": "65デシベルの曲あり"}[nm] if j == 0 else None); ax[1].text(j + s, z["mean"] + 2.5, txt(z["mean"], 1), ha="center", fontsize=9.5)
            ax[1].errorbar(j + s, z["mean"], [[z["mean"] - z["lo"]], [z["hi"] - z["mean"]]], color=INK, lw=1, capsize=2)
    ax[0].axhline(MUSIC, color=INK, ls=":", lw=1.2); ax[0].text(1.45, MUSIC + 0.15, "曲の大きさ65", ha="right", va="bottom", fontsize=9)
    for x in ax: x.set_xticks([0, 1]); x.set_xticklabels(["3卓の部屋", "12卓の部屋"]); x.set_xlim(-0.5, 1.5)
    ax[0].set_ylim(59, 80); ax[0].set_ylabel("まわりの大きさ（デシベル）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); ax[0].set_title("上がるデシベルは、3卓のほうが大きい", fontsize=12)
    ax[1].set_ylim(0, 122); ax[1].set_yticks(range(0, 101, 20)); ax[1].set_ylabel("聞こえる卓の割合（%、線3）"); ax[1].legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2); ax[1].set_title("聞こえる卓が減るのは、主な場では12卓", fontsize=12)
    fig.tight_layout(); save(fig, "a3687_level_and_heard.png", SRC % 3687 + "。線3＝まわりより3デシベル以上大きければ「聞こえる」")

    # 図2：卓の数と曲の大きさ
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = [d["tables"] for d in out["by_tables"]]
    for key, ls, lab in (("rise_70", "--", "70デシベルの曲"), ("rise_65", "-", "65デシベルの曲（主）"), ("rise_60", "-.", "60デシベルの曲")):
        ax.plot(x, [d[key] for d in out["by_tables"]], marker="o", ls=ls, color=ORANGE, ms=5, label=lab)
    ax.plot(x, [d["sum_only_65"] for d in out["by_tables"]], ls=":", color=INK, label="65デシベルの曲を足し算しただけの分")
    ax.set_xticks([2, 3, 4, 6, 8, 10, 12, 15, 18]); ax.set_ylim(0, None); ax.set_xlabel("部屋の卓の数"); ax.set_ylabel("まわりの大きさの上がり（デシベル）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("卓が多い部屋ほど、同じ曲での上がりは小さい"); save(fig, "a3687_by_tables.png", SRC % 3687)

    # 図3：置き方を変える
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True); ns = list(SETTINGS); y = np.arange(len(ns))[::-1]
    for yy, n in zip(y, ns):
        d = out["settings"][n]; c = ORANGE if n == MAIN else GRAY; p, q = d["rise_12"], d["rise_3"]
        ax[0].plot([p, q], [yy, yy], color=c, lw=1.5, zorder=1); ax[0].scatter(q, yy, s=70, marker="o", color=c, zorder=2); ax[0].scatter(p, yy, s=70, marker="s", facecolor="white", edgecolor=c, lw=2, zorder=2)
        ax[0].text(p + 0.25, yy + 0.27, txt(p), fontsize=8.5, va="center"); ax[0].text(q + 0.3, yy, txt(q), fontsize=8.5, va="center")
        p, q = d["heard_without_12_line3"], d["heard_with_12_line3"]; ax[1].plot([p, q], [yy, yy], color=GRAY, lw=1.5, zorder=1); ax[1].scatter(p, yy, s=70, color=BLUE, zorder=2); ax[1].scatter(q, yy, s=36, color=ORANGE, zorder=3)
        ax[1].text(max(p, q) + 3, yy, f"{txt(p, 1)}→{txt(q, 1)}", fontsize=8.5, va="center")
    from matplotlib.lines import Line2D
    ax[0].legend([Line2D([], [], marker="o", ls="", color=INK, ms=7), Line2D([], [], marker="s", ls="", mfc="white", mec=INK, mew=1.6, ms=7)], ["3卓", "12卓"], frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax[1].legend([Line2D([], [], marker="o", ls="", color=BLUE, ms=8), Line2D([], [], marker="o", ls="", color=ORANGE, ms=6)], ["曲なし", "曲あり"], frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax[0].set_yticks(y); ax[0].set_yticklabels(ns); ax[0].set_xlim(0, 12); ax[0].set_xlabel("曲での上がり（デシベル）"); ax[1].set_xlim(-4, 130); ax[1].set_xticks(range(0, 101, 20)); ax[1].set_xlabel("12卓の部屋の、聞こえる卓の割合（%、線3）")
    fig.suptitle("上がりは3卓が大きいまま、聞こえる卓の減り方は置き方で違う", y=1.0); fig.tight_layout()
    save(fig, "a3687_settings.png", SRC % 3687, y=-0.03)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
