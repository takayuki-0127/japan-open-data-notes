"""3662 歩く速さの上限の低い人を前に並べるのと高い人を前に並べるのとで、先頭がときどき止まりながら15分歩いたとき、前の人から5m以上あいて先頭とつながらなくなる人は何人ずつなのか？（歩く列）

先頭は毎秒1.2m、上限のいちばん低い値は毎秒0.9m。止まり方は共通の場の前半15分。
同じ39人を並べかえて、15分ちょうどに数える。乱数は共通の場（場の種3657）だけを使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (draw_field, limits, spreads, lead_plan, no_stop, walk, mean_band, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED, LEAD, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

SRC = "出典：作成者が置いた架空の歩く列（乱数の種 3657。記事3662）"
REMAKE = [365701, 365702, 365703, 365704, 365705]
# 歩き方の決まりを1つだけ変えた確かめ（s は広がり方、w は歩かせ方、dt は刻み）
PLACES = {"先読みなし（0.5秒→0秒）": dict(w=dict(ahead=0.0)), "気づくまで0.3秒": dict(w=dict(notice=0.3)),
          "広がり方の平均1.2秒": dict(s=dict(mean=1.2)), "止まるときの間1.0m": dict(w=dict(stand=1.0)),
          "ゆるめる0.2→0.5秒": dict(w=dict(down=0.5)), "速める0.5→0.8秒": dict(w=dict(up=0.8)),
          "毎秒0.2mより遅いと「止まる」": dict(w=dict(stop_speed=0.2)), "広がり方の人ごとの差なし": dict(s=dict(sd=0.0)),
          "刻みを0.05秒に": dict(dt=0.05), "刻みを0.025秒に": dict(dt=0.025)}


def r4(v):
    """入れ子のまま、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {k: r4(t) for k, t in v.items()}
    if isinstance(v, (list, tuple)):
        return [r4(t) for t in v]
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, 4)
    return int(v) if isinstance(v, np.integer) else v


class Case:
    """場の種と、1つだけ変える決まりを決めて歩かせる"""
    def __init__(self, seed=FIELD_SEED, place=None):
        p = PLACES.get(place, {}); self.sk, self.wk = p.get("s", {}), p.get("w", {})
        common.DT = 0.1
        self.z, self.u, self.sec, self.y = draw_field(seed); self.go = lead_plan(self.u, self.sec)
        common.DT = p.get("dt", 0.1); self.fine = int(round(0.1 / common.DT))
        if self.fine > 1:
            self.go = np.repeat(self.go, self.fine, 0)          # 止まる時と秒は変えない

    def walk(self, lim, go, order=None, **k):
        s = spreads(self.y, lim.shape[1] + 1, **self.sk)
        if order is not None:
            s = np.take_along_axis(s, order, 1)
        return walk(lim, s, go, **{**self.wk, **k})


def last(w):
    return w["stopped"][:, -1]


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{r4(x[k]):.4f}" if isinstance(x[k], (float, np.floating)) else str(x[k]) for k in keys) + "\n")


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def low_high(rows):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    return {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in rows[0]}


def err(ax, x, b, horizontal=False):
    """幅（平均±1.96×標準誤差）の線"""
    e = [[b[0] - b[1]], [b[2] - b[0]]]
    ax.errorbar(*((b[0], x) if horizontal else (x, b[0])), **({"xerr": e} if horizontal else {"yerr": e}), color=INK, lw=1.1, capsize=3, zorder=5)


FAST, LOW, MIN15 = 1.2, 0.9, 9000       # 先頭の速さ（毎秒m）、上限のいちばん低い値、15分の刻みの数（0.1秒刻み）
ORDERS = ["低い人が前", "高い人が前", "でたらめ"]
COLOR = dict(zip(ORDERS, (BLUE, ORANGE, PURPLE)))


def unlinked(gap, line):
    """前の人との間が line m 以上ある最初の所より後ろの人の数（1人目の前があいていれば39人）"""
    far = gap >= line
    return np.where(far.any(1), gap.shape[1] - far.argmax(1), 0)


EXTRA = {"先頭の速さ1.2→1.1m": dict(lead=1.1), "先頭の速さ1.2→1.0m": dict(lead=1.0), "上限のばらつき0.1→0.05": dict(sd=0.05), "上限のばらつき0.1→0.15": dict(sd=0.15)}   # 切れやすさに効く置き方


def orders(c, go, lead=FAST, sd=common.LIMIT_SD):
    lim = limits(c.z, sd=sd, low=LOW); up = np.argsort(lim, 1, kind="stable")
    for name, od in zip(ORDERS, (up, up[:, ::-1], None)):
        w = c.walk(lim if od is None else np.take_along_axis(lim, od, 1), go, od, lead=lead)
        yield name, w, w["x"][:, :-1] - w["x"][:, 1:]


def short(c, **k0):
    o = {}
    for name, w, gap in orders(c, c.go[:MIN15 * c.fine], **k0):
        k = unlinked(gap, 5); o[name] = float(k.mean()); o[name + " 切れた列%"] = float((k > 0).mean() * 100)
    return o


def main():
    t0 = time.time(); out = {"field_check": check()}; c = Case(); K = {}
    go = c.go[:MIN15]; lasts = np.where((~go).any(0), go[::-1].argmin(0), MIN15) * 0.1     # 先頭が最後に止まり終えてから15分までの秒
    out["lead_stop_sec_mean"] = float((~go).sum(0).mean() * 0.1); out["sec_since_lead_stop_median"] = float(q_inv(lasts, .5))
    recent = lasts <= q_inv(lasts, .5); out["columns_recent"] = int(recent.sum())
    for kind, g in (("止まりながら", go), ("止まらない", no_stop(15))):
        o = out[kind] = {}
        for name, w, gap in orders(c, g):
            k = K[kind, name] = unlinked(gap, 5); cut = k > 0
            o[name] = {"unlinked": mean_band(k), "unlinked_3m": mean_band(unlinked(gap, 3)), "unlinked_8m": mean_band(unlinked(gap, 8)),
                       "columns_cut": int(cut.sum()), "columns_cut_pct": float(cut.mean() * 100), "columns_all39": int((k == 39).sum()),
                       "unlinked_when_cut": float(k[cut].mean()), "unlinked_when_cut_max": int(k.max()),
                       "time_cut_somewhere_pct": mean_band((w["widest"] >= 5).mean(0) * 100), "length_m": mean_band(w["length"][-1]),
                       "cut_pct_recent_stop": float(cut[recent].mean() * 100), "cut_pct_old_stop": float(cut[~recent].mean() * 100),
                       "unlinked_recent_stop": mean_band(k[recent]), "unlinked_old_stop": mean_band(k[~recent])}
        a, b = K[kind, "低い人が前"], K[kind, "高い人が前"]
        o["high_front_more"] = int((b > a).sum()); o["same"] = int((b == a).sum()); o["both_zero"] = int(((a == 0) & (b == 0)).sum()); o["low_front_more"] = int((b < a).sum())
        o["difference"] = mean_band(a - b)
        print(kind, round(time.time() - t0, 1), flush=True)
    re = [short(Case(s)) for s in REMAKE]; out["remake"] = low_high(re); out["remake_each"] = re
    print("remake", round(time.time() - t0, 1), flush=True)
    pl = [{"place": "主な場", **short(c)}] + [{"place": k, **short(Case(place=k))} for k in PLACES]
    common.DT = 0.1; pl += [{"place": k, **short(Case(), **v)} for k, v in EXTRA.items()]; out["places"] = pl
    print("places", round(time.time() - t0, 1), flush=True)
    bins = [(0, 0), (1, 5), (6, 20), (21, 38), (39, 39)]; lab = ["0人", "1〜5人", "6〜20人", "21〜38人", "39人\n（全員）"]
    hist = [{"unlinked": l.replace("\n", ""), **{n: int(((K["止まりながら", n] >= a) & (K["止まりながら", n] <= b)).sum()) for n in ORDERS}} for (a, b), l in zip(bins, lab)]
    out["columns_by_unlinked"] = hist
    json.dump(r4(out), open(RES / "a3662_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "places.csv", pl); write_csv(RES / "columns_by_unlinked.csv", hist)
    write_csv(DATA / "per_column.csv", [{"column": r + 1, "sec_since_lead_stop": lasts[r], **{f"{kind}_{n}": int(K[kind, n][r]) for kind in ("止まりながら", "止まらない") for n in ORDERS}} for r in range(200)])

    x = np.arange(3)
    # 図1：平均の人数。止まりながらと、止まらない列
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, kind, tt in ((axes[0], "止まりながら", "先頭がときどき止まりながら15分"), (axes[1], "止まらない", "参考：一度も止まらずに15分")):
        for i, n in enumerate(ORDERS):
            b = out[kind][n]["unlinked"]; ax.bar(i, b[0], width=0.6, color=COLOR[n] if ax is axes[0] else GREEN)
            err(ax, i, b); ax.text(i, b[2] + 0.7, f"{r4(b[0]):.1f}人", ha="center", fontsize=10)
        ax.set_xticks(x); ax.set_xticklabels([ORDERS[0], ORDERS[1], "でたらめな順"]); ax.set_title(tt); ax.set_ylim(0, 39)
    axes[0].set_ylabel("先頭とつながらない人（39人のうち）"); fig.tight_layout()
    save(fig, "a3662_mean_people.png", SRC + "。前の人から5m以上あいた所より後ろの人。200通りの平均。細い線は平均の幅")

    # 図2：列の数の分かれ方
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); q = np.arange(len(bins))
    for i, n in enumerate(ORDERS):
        v = [h[n] for h in hist]; ax.bar(q + (i - 1) * 0.27, v, width=0.25, color=COLOR[n], label=n if n != "でたらめ" else "でたらめな順")
        for a, b in zip(q, v):
            ax.text(a + (i - 1) * 0.27, b + 2, str(b), ha="center", fontsize=9)
    ax.set_xticks(q); ax.set_xticklabels(lab); ax.set_ylim(0, 145); ax.set_xlabel("先頭とつながらない人の数"); ax.set_ylabel("列の数（200通りのうち）"); ax.legend(frameon=False, fontsize=10)
    ax.set_title("0人の列が半分あまり。違うのは、つながらない人が出たときの人数"); save(fig, "a3662_columns.png", SRC + "。先頭がときどき止まりながら15分歩いた所", y=-0.07)

    # 図3：決まりを変えた値と作り直し
    names = [p["place"] for p in pl] + ["場の作り直し5通り"]; y = np.arange(len(names))[::-1]; fig, ax = plt.subplots(figsize=(8.8, 6.2))
    mark = dict(zip(ORDERS, ("o", "s", "^")))
    for n in ORDERS:
        ax.plot([p[n] for p in pl], y[:-1], mark[n], color=COLOR[n], ms=8, label=n if n != "でたらめ" else "でたらめな順"); ax.plot([p[n] for p in re], [0] * 5, mark[n], color=COLOR[n], ms=6, alpha=0.6)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(-0.6, 39); ax.set_xlabel("先頭とつながらない人（39人のうち、平均）"); ax.grid(axis="x", color="#e6e6e2", lw=0.7); ax.legend(frameon=False, fontsize=10, loc="center right")
    ax.set_title("つながらない人の平均は、先頭の速さと上限のばらつきでも大きく変わる"); save(fig, "a3662_places.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
