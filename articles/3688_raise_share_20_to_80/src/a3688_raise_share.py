"""3688 声の上げ方の平均が同じ5割でも、人によって2割から8割まで違うと、まわりの声は何デシベル高くなり、聞こえる卓は何ポイント減るのか？（会場の話し声）

上げ方は卓ごとに0.2〜0.8の同じ確率ででたらめに決める（場面の乱数の種 3688）。全員が5割の場と、同じ部屋どうしで比べる。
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

WIDTH = 0.3   # 上げ方の散らばりの片側（0.5±0.3＝2割から8割）


def draw(h):
    return np.random.default_rng([3688, h.extra]).random((ROOMS, 12)) * 2 - 1


def measure(h):
    xy = h.lay(12); u = draw(h); a, v = h.run(xy); b, w = h.run(xy, slope=h.slope + WIDTH * u)
    o = {"around_same": a.mean(1), "around_differ": b.mean(1), "rise": (b - a).mean(1), "at_cap_pct": (w >= CAP - 1e-9).mean(1) * 100}
    for l in (3., 2., 4.):
        s, t = h.ok(a, v, l), h.ok(b, w, l)
        o[f"heard_same_line{l:.0f}"], o[f"heard_differ_line{l:.0f}"], o[f"heard_change_line{l:.0f}"] = s, t, t - s
    return o


def main():
    t0 = time.time(); h, m, out = collect(measure); out = {"field_check": check(), **out}
    xy = h.lay(12); u = draw(h); a, v = h.run(xy); same = h.ok(a, v)
    out["rooms_not_higher_pct"] = float((m["rise"] <= 0).mean() * 100)
    c, x = h.run(xy, slope=SLOPE + WIDTH * (u - u.mean(1, keepdims=True)))   # 部屋ごとの平均をちょうど5割にそろえる
    out["room_mean_fixed"] = {"rise": band((c - a).mean(1)), "heard": band(h.ok(c, x)), "rooms_not_higher_pct": float(((c - a).mean(1) <= 0).mean() * 100)}
    b, w = h.run(xy, slope=SLOPE + WIDTH * u); ok = heard(b, w); rank = u.argsort(1).argsort(1)
    out["by_rank"] = [float(ok[rank == i].mean() * 100) for i in range(12)]
    out["by_group"] = {n: band(ok[rank // 4 == i].reshape(ROOMS, 4).mean(1) * 100) for i, n in enumerate(("low4", "mid4", "high4"))}
    out["group_slope_mean"] = {n: float((SLOPE + WIDTH * u)[rank // 4 == i].mean()) for i, n in enumerate(("low4", "mid4", "high4"))}
    out["voice_group"] = {n: float(w[rank // 4 == i].mean()) for i, n in enumerate(("low4", "mid4", "high4"))}
    out["voice_same"] = float(v.mean())
    out["by_cap"] = []
    for cap in (85., 90., 95., None):
        z = 1e3 if cap is None else cap; p, q = h.run(xy, slope=SLOPE + WIDTH * u, cap=z); p0, q0 = h.run(xy, cap=z)
        out["by_cap"].append({"cap": "なし" if cap is None else cap, "rise": band((p - a).mean(1)), "heard": band(h.ok(p, q)), "at_cap_pct": float((q >= z - 1e-9).mean() * 100),
                              "same_at_cap_pct": float((q0 >= z - 1e-9).mean() * 100), "same_heard": float(h.ok(p0, q0).mean())})
    out["by_width"] = [{"width": 0.0, "rise": band(np.zeros(ROOMS)), "heard": band(same)}]
    for d in (0.1, 0.2, 0.3):
        p, q = h.run(xy, slope=SLOPE + d * u); out["by_width"].append({"width": d, "rise": band((p - a).mean(1)), "heard": band(h.ok(p, q))})
    write(3688, out, {k: m[k] for k in ("around_same", "around_differ", "rise", "heard_same_line3", "heard_differ_line3", "at_cap_pct")})
    wcsv(DATA / "by_rank.csv", ["rank_from_low", "heard_pct"], [[i + 1, z] for i, z in enumerate(out["by_rank"])])

    k = out["main"]
    # 図1：聞こえる卓の割合（減る場と増える場）
    S = out["settings"]
    rows = [("主な場\n（線3）", k["heard_same_line3"]["mean"], k["heard_differ_line3"]["mean"]), ("線2", k["heard_same_line2"]["mean"], k["heard_differ_line2"]["mean"]),
            ("線4", k["heard_same_line4"]["mean"], k["heard_differ_line4"]["mean"])] + [(t, S[n]["heard_same_line3"], S[n]["heard_differ_line3"]) for t, n in (("相手まで\n0.7m", "相手まで0.7m"), ("はね返る声\n2倍", "はね返る声2倍"))]
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    for j, (n, p, q) in enumerate(rows):
        ax.bar(j - 0.19, p, 0.36, color=BLUE, label="全員が5割" if j == 0 else None); ax.bar(j + 0.19, q, 0.36, color=ORANGE, label="人によって2割〜8割" if j == 0 else None)
        ax.text(j - 0.19, p + 1.5, txt(p, 1), ha="center", fontsize=9); ax.text(j + 0.19, q + 1.5, txt(q, 1), ha="center", fontsize=9)
        ax.text(j, 111, "減る" if q < p else "増える", ha="center", fontsize=11, color=INK if q < p else BROWN, fontweight="bold" if q > p else None)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylim(0, 120); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("聞こえる卓の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1.0, 0.9)); ax.set_title("上げ方が違うと聞こえる卓が減る場と、増える場がある")
    save(fig, "a3688_heard_both_ways.png", SRC % 3688 + "。線は「聞こえる」とするデシベルの差", y=-0.03)

    # 図2：上げ方の低い順
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); y = out["by_rank"]
    ax.bar(range(1, 13), y, 0.65, color=ORANGE, label="人によって2割〜8割"); ax.axhline(same.mean(), color=BLUE, lw=2, label=f"全員が5割のとき（{txt(same.mean(), 1)}%）")
    for i, z in enumerate(y): ax.text(i + 1, z + 1.5, txt(z), ha="center", fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    ax.set_xticks(range(1, 13)); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("部屋の12卓のうち、上げ方の低いほうから何番目の卓か"); ax.set_ylabel("聞こえる卓の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("聞こえるのは、上げ方の高い側の卓に集まる"); save(fig, "a3688_by_rank.png", SRC % 3688 + "。3デシベル以上大きければ「聞こえる」")

    # 図3：違いの大きさ
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.1)); W = out["by_width"]; lab = ["全員5割", "4〜6割", "3〜7割", "2〜8割（主）"]
    for i, d in enumerate(W):
        c = BLUE if i == 0 else ORANGE
        for x, key, t, up in ((ax[0], "rise", f"{'+' if i else ''}{txt(d['rise']['mean'])}", 0.3), (ax[1], "heard", txt(d["heard"]["mean"], 1), 2.5)):
            z = d[key]; x.bar(i, z["mean"], 0.55, color=c); x.errorbar(i, z["mean"], [[z["mean"] - z["lo"]], [z["hi"] - z["mean"]]], color=INK, lw=1, capsize=2); x.text(i, z["mean"] + up, t, ha="center", fontsize=9.5)
    for x in ax: x.set_xticks(range(4)); x.set_xticklabels(lab); x.set_xlabel("上げ方の違いの幅")
    ax[0].set_ylim(0, 7.5); ax[0].set_ylabel("まわりの声の上がり（デシベル）"); ax[1].set_ylim(0, 100); ax[1].set_ylabel("聞こえる卓の割合（%、線3）")
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]; ax[1].legend(hs, ["全員が同じ", "人によって違う"], frameon=False, fontsize=9.5)
    fig.suptitle("違いが小さいうちは、デシベルより先に聞こえる卓が減る", y=1.0); fig.tight_layout(); save(fig, "a3688_by_width.png", SRC % 3688 + "。線3＝まわりより3デシベル以上大きければ「聞こえる」")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
