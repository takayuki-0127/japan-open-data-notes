"""3298 遅れ3刻みの装置で、1回に回す量を差の5%・15%・30%と増やすと、落ち着くまでの刻み数は減り続けるのか、どこから増えるのか？（遅れて効くつまみ）

共通の場のぶれのない装置を、回す割合を1%きざみで変えて1刻みずつ計算する（どの値も1通りに決まり、乱数を使わない）。
遅れ・値の近づく速さ・始めの値・落ち着いたとする幅を変えたときに、答えの向きがどう変わるかも並べる。場面の種は使わない。
"""
import json
import numpy as np
from common import (steer, overshoot, settle, edge_share, field_check, rounded, FIELD_EXPECTED, AIM, RES, DATA, save, plt,
                    BLUE, ORANGE, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3298。乱数は使わない）"
SHARES = [g / 100 for g in range(1, 41)]
MAIN = ((.05, GREEN), (.15, BLUE), (.3, ORANGE))


def one(**k):
    return steer(**k)["value"]


def many(shares, **k):
    """割合を何通りもまとめて計算する（ぶれは0。割合ごとに1列）［刻み＋1×割合］"""
    return steer(np.zeros((3000, len(shares))), share=np.array(shares), **k)["value"]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x[k] is None else f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def scan(shares=SHARES, near=1.0, **k):
    """割合ごとの落ち着くまでの刻みと、いちばん早い割合"""
    a = {g: int(v) if np.isfinite(v) else None for g, v in zip(shares, settle(many(shares, **k), near))}; m = min(v for v in a.values() if v is not None)
    return a, {"fastest": m, "shares_pct": [round(100 * g, 1) for g in a if a[g] == m], **{f"at{round(100 * g)}": a.get(g) for g in (.05, .15, .3)}}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rows = []; V = many(SHARES); S = settle(V)
    for i, g in enumerate(SHARES):
        v = V[:, i:i + 1]; s = int(S[i]) if np.isfinite(S[i]) else None; y = v[:, 0]; past = int(y.argmax())
        low = float(AIM - y[past:].min()) if s is not None and y[past] > AIM else None       # 行き過ぎた後の、下への戻りすぎ
        rows.append({"share_pct": round(100 * g), "settle": s, "over": float(overshoot(v)[0]) if s is not None else None, "back_below": low})
    out["by_share"] = rows; wcsv(RES / "by_share.csv", rows)
    out["edge_share_pct"] = {str(d): 100 * edge_share(d) for d in (0, 1, 2, 3, 4, 6)}
    fine, best = scan([g / 1000 for g in range(80, 181)]); out["fine_01pct"] = best; wcsv(DATA / "fine_share.csv", [{"share_pct": round(100 * g, 1), "settle": s} for g, s in fine.items()])
    # ---- 遅れ・速さ・幅・始め ----
    keep, out["by_delay"] = {}, []
    for d in (0, 1, 2, 3, 4, 6):
        keep[d], o = scan(delay=d); out["by_delay"].append({"delay": d, **o})
    wcsv(DATA / "by_delay_and_share.csv", [{"share_pct": round(100 * g), **{f"delay{d}": keep[d][g] for d in keep}} for g in SHARES])
    out["by_speed"] = [{"speed": s, **scan(speed=s)[1]} for s in (.1, .2, .5, .8, 1)]
    out["by_near"] = [{"near": n, **scan(near=n)[1]} for n in (.5, 1, 2, 3)]
    out["by_start"] = [{"start": a, **scan(start=a)[1]} for a in (0, 20, 30)]
    with open(RES / "a3298_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    path = {g: one(share=g)[:, 0] for g in (.05, .11, .15, .3)}
    wcsv(DATA / "first_100_ticks.csv", [{"tick": t, **{f"share{round(100 * g)}": float(path[g][t]) for g in path}} for t in range(101)])

    def dots(ax, a, hi):
        x = [100 * g for g in a if a[g] is not None and a[g] <= hi]; y = [a[g] for g in a if a[g] is not None and a[g] <= hi]
        ax.plot(x, y, "-", color=INK, lw=.9, zorder=1); ax.plot(x, y, "o", color="white", mec=INK, ms=5, zorder=2, label="ほかの割合")
        for g, c in MAIN:
            if a[g] is not None and a[g] <= hi: ax.plot([100 * g], [a[g]], "o", color=c, ms=9.5, zorder=3, label=f"差の{round(100 * g)}%ずつ")

    # ---- 図1：割合と落ち着くまで ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); dots(ax, keep[3], 200)
    for g, dx, dy, ha in ((.05, 1, 5, "left"), (.15, 0, -13, "center"), (.3, -1, 6, "right")): ax.text(100 * g + dx, keep[3][g] + dy, f"{keep[3][g]}刻み", ha=ha, fontsize=10.5)
    ax.annotate(f"いちばん早い11%：{keep[3][.11]}刻み", (11, keep[3][.11]), (12, 88), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    e = out["edge_share_pct"]["3"]; ax.axvline(e, color=INK, ls=":", lw=1); ax.text(e - .4, 196, "これより右は\n落ち着かない", ha="right", va="top", fontsize=9.5)
    ax.set_xlim(0, 41); ax.set_ylim(0, 200); ax.set_xlabel("1刻みに回す量（差の何%か）"); ax.set_ylabel("落ち着くまでの刻み"); ax.legend(frameon=False, fontsize=10, loc="upper center")
    ax.set_title("遅れ3刻みの装置では、回す量を増やすと早くなり、その先で長くなる", fontsize=12.5)
    save(fig, "a3298_by_share.png", SRC + "。落ち着くまで＝狙いの±1に入って、その後ずっと出ない最初の刻み。200刻みを超える割合は描いていない")

    # ---- 図2：値の道 ----
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.6), sharex=True, sharey=True)
    for ax, (g, c) in zip(axes, MAIN):
        ax.axhspan(39, 41, color=LIGHT, alpha=.45, lw=0, label="狙いの±1の範囲"); ax.axhline(AIM, color=INK, lw=.9); ax.plot(range(101), path[g][:101], color=c, lw=2.2, label=f"差の{round(100 * g)}%ずつ")
        s = keep[3][g]; ax.axvline(s, color=INK, ls=":", lw=1); ax.text(s + .8, 21, f"{s}刻みで落ち着く", fontsize=10); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_ylabel("装置の値")
    axes[0].set_ylim(18, 56); axes[0].set_xlim(0, 100); axes[-1].set_xlabel("刻み"); axes[0].set_title("小さく回すと届くのが遅く、大きく回すと行ったり来たりが長い（遅れ3刻み）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3298_paths.png", SRC + "。始めの値20、測りのぶれなし")

    # ---- 図3：遅れごと ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.3), sharey=True)
    for ax, d in zip(axes, (0, 3, 6)):
        dots(ax, keep[d], 120); b = next(o for o in out["by_delay"] if o["delay"] == d); p = b["shares_pct"]
        ax.set_title(f"遅れ{d}刻み", fontsize=12); ax.text(20, 112, f"いちばん早いのは{p[0]:g}{'〜%g' % p[-1] if len(p) > 1 else ''}%の{b['fastest']}刻み", ha="center", fontsize=9.5); ax.set_xlabel("1刻みに回す量（差の何%か）"); ax.set_xlim(0, 41)
    axes[0].set_ylim(0, 120); axes[0].set_ylabel("落ち着くまでの刻み"); axes[0].legend(frameon=False, fontsize=9, loc="center right"); axes[2].text(24, 60, "30%は\n落ち着かない", fontsize=9.5, ha="left")
    fig.suptitle("増やすほど早いかどうかは、遅れで変わる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3298_by_delay.png", SRC + "。120刻みを超える割合は描いていない")


if __name__ == "__main__":
    main()
