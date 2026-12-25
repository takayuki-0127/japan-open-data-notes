"""3685 同じ部屋で、12卓を部屋の半分に寄せて置くのと全体に散らすのとで、まわりの声は何デシベル違うのか？（会場の話し声）

寄せる側は、同じ場所の候補の横だけを部屋の左半分に縮めて、卓を置き直す。場面の乱数は使わない。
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


def measure(h):
    p, q = h.lay(12), h.lay(12, half=True); a, v = h.run(p); b, w = h.run(q)
    o = {"around_spread": a.mean(1), "around_half": b.mean(1), "around_diff": b.mean(1) - a.mean(1)}
    for l in (3., 2., 4.):
        s, t = h.ok(a, v, l), h.ok(b, w, l)
        o[f"heard_spread_line{l:.0f}"], o[f"heard_half_line{l:.0f}"], o[f"heard_drop_line{l:.0f}"] = s, t, s - t
    o["around_diff_no_raise"] = h.run(q, slope=0.)[0].mean(1) - h.run(p, slope=0.)[0].mean(1)
    return o


def main():
    t0 = time.time(); h, m, out = collect(measure); out = {"field_check": check(), **out}
    p, q = h.lay(12), h.lay(12, half=True); a, v = h.run(p); b, w = h.run(q); d = m["around_diff"]
    out["rooms_half_not_higher"] = int((d <= 0).sum())
    out["room_diff_min_max"] = [float(d.min()), float(d.max())]
    out["raise_ratio"] = three(ratio_band(d, m["around_diff_no_raise"]))
    # 内わけ：上げない声が、ほかの11卓から何倍で届くか（直接届く分・はね返る分）
    direct = lambda xy: (reach(xy, xy, 1e9)).sum(2).mean(1)
    out["reach_parts"] = {"direct_spread": band(direct(p)), "direct_half": band(direct(q)), "bounced_both": 11 / EVEN_AT ** 2}
    out["by_tables"] = []
    for n in (6, 9, 12):
        a1, v1 = h.run(p[:, :n]); b1, w1 = h.run(q[:, :n]); s, t = h.ok(a1, v1), h.ok(b1, w1)
        out["by_tables"].append({"tables": n, "around_diff": band(b1.mean(1) - a1.mean(1)), "heard_spread": band(s), "heard_half": band(t), "heard_drop": band(s - t)})
    write(3685, out, {k: m[k] for k in ("around_spread", "around_half", "around_diff", "heard_spread_line3", "heard_half_line3")})
    wcsv(DATA / "first_room.csv", ["table", "x_spread", "y_spread", "around_spread", "x_half", "y_half", "around_half"],
         [[i + 1, *p[0, i], a[0, i], *q[0, i], b[0, i]] for i in range(12)])

    # 図1：1つ目の部屋の見取り図
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.3))
    for x, xy, y, z, c, t in ((ax[0], p, a, v, BLUE, "全体に散らす"), (ax[1], q, b, w, ORANGE, "部屋の半分に寄せる")):
        ok = heard(y, z)[0]
        x.scatter(*xy[0, ok].T, s=190, color=c, label="聞こえる卓"); x.scatter(*xy[0, ~ok].T, s=190, facecolor="white", edgecolor=c, lw=2, label="聞こえない卓")
        for i in range(12):
            x.text(xy[0, i, 0], xy[0, i, 1] - 0.42, txt(y[0, i], 1), ha="center", va="top", fontsize=8.5)
        x.set_xlim(0, 15); x.set_ylim(0, 10); x.set_aspect("equal"); x.set_xticks([0, 5, 10, 15]); x.set_yticks([0, 5, 10])
        x.spines[["top", "right"]].set_visible(True); x.set_xlabel("横（m）"); x.set_title(f"{t}（12卓の平均{txt(y[0].mean(), 1)}）", fontsize=12)
        x.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax[0].set_ylabel("縦（m）")
    fig.suptitle("1つ目の部屋の、卓ごとのまわりの声（デシベル）", y=0.96)
    save(fig, "a3685_first_room.png", SRC % 3685 + "。「聞こえる」の線は3デシベル", y=-0.04)

    # 図2：部屋ごとの差と、聞こえる卓
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.2)); k = out["main"]
    ax[0].hist(d, bins=np.arange(-0.5, 6.01, 0.25), color=LIGHT, label="部屋2,000通り")
    ax[0].axvline(0, color=INK, ls=":", lw=1.2, label="差なし"); ax[0].axvline(d.mean(), color=ORANGE, lw=2, label=f"平均 +{txt(d.mean())}")
    ax[0].annotate(f"0以下は{int((d <= 0).sum())}通り", (-0.15, 4), (-0.2, 45), fontsize=9, ha="right", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8)); ax[0].set_xlim(-1.8, 6); ax[0].set_xlabel("寄せたときの上がり（デシベル）"); ax[0].set_ylabel("部屋の数"); ax[0].legend(frameon=False, fontsize=9); ax[0].set_title("まわりの声の差", fontsize=12)
    for j, l in enumerate((2, 3, 4)):
        for s, c, nm in ((-0.19, BLUE, "spread"), (0.19, ORANGE, "half")):
            z = k[f"heard_{nm}_line{l}"]; ax[1].bar(j + s, z["mean"], 0.36, color=c, label={"spread": "散らす", "half": "寄せる"}[nm] if j == 0 else None)
            ax[1].errorbar(j + s, z["mean"], [[z["mean"] - z["lo"]], [z["hi"] - z["mean"]]], color=INK, lw=1, capsize=2); ax[1].text(j + s, z["mean"] + 2.5, txt(z["mean"], 1), ha="center", fontsize=9)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["線2", "線3（主）", "線4"]); ax[1].set_ylim(0, 114); ax[1].set_yticks(range(0, 101, 20)); ax[1].set_ylabel("聞こえる卓の割合（%）")
    ax[1].set_xlabel("「聞こえる」の線（デシベル）"); ax[1].legend(frameon=False, fontsize=9, loc="upper right"); ax[1].set_title("聞こえる卓の割合", fontsize=12)
    fig.tight_layout(); save(fig, "a3685_diff_and_heard.png", SRC % 3685)

    # 図3：置き方を変える
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True); ns = list(SETTINGS); y = np.arange(len(ns))[::-1]
    for x, key, nd, t in ((ax[0], "around_diff", 2, "寄せたときの上がり（デシベル）"), (ax[1], "heard_drop_line3", 1, "聞こえる卓の減り（ポイント、線3）")):
        z = [out["settings"][n][key] for n in ns]
        c = [ORANGE if n == MAIN else BROWN if key != "around_diff" and e < 1 else GRAY for n, e in zip(ns, z)]
        x.barh(y, z, 0.6, color=c); x.set_xlabel(t); x.set_xlim(0, max(z) * 1.18)
        for yy, e, cc in zip(y, z, c): x.text(e + max(z) * 0.015, yy, txt(e, nd) + ("（どちらも0%）" if cc == BROWN else ""), va="center", fontsize=9, color=BROWN if cc == BROWN else INK)
    ax[0].set_yticks(y); ax[0].set_yticklabels(ns)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, GRAY)]
    fig.legend(hs, ["主な場", "1つだけ変えた置き方"], frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("上がる向きは同じでも、聞こえる卓の減り方は置き方で大きく違う", y=1.0); fig.tight_layout()
    save(fig, "a3685_settings.png", SRC % 3685 + "。線3＝まわりより3デシベル以上大きければ「聞こえる」", y=-0.07)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
