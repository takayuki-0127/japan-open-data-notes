"""3661 1人ずつしか通れない所を1人2秒・2.5秒の間をあけて抜けると、列はふだんの長さから最大何mまで伸び、全員が抜けてから元の長さに戻るまで何分かかるのか？（歩く列）

先頭は毎秒1.1mで止まらずに20分歩く。始めの位置から100m先に、1人ずつしか通れない所を置く。
全員が抜けてから、列の長さが始めの長さ＋1m以内に戻るまでの分を数える。乱数は共通の場（場の種3657）だけを使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (draw_field, limits, spreads, lead_plan, no_stop, walk, mean_band, ratio_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED, LEAD, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, PURPLE, BROWN)

SRC = "出典：作成者が置いた架空の歩く列（乱数の種 3657。記事3661）"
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


GATE_AT = 100.0                         # 先頭のはじめの位置から、狭い所までの距離（m）
WAITS = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0]   # 前の人が通ってから、次の人が通れるまでの秒


EXTRA = {"上限のいちばん低い値1.15→1.2m": dict(low=1.2), "先頭の速さ1.1→1.0m": dict(lead=1.0)}   # 戻る速さに効く2つの置き方


def gate_walk(c, h, trace=(), low=common.LIMIT_LOW, lead=LEAD):
    w = c.walk(limits(c.z, low=low), no_stop(20), gate=(GATE_AT, h), trace=trace, lead=lead)
    L, dt = w["length"], common.DT
    p = w["passed"][:, -1]; first = w["passed"][:, 0]
    out = dict(usual=L[0].copy(), longest=L.max(0), through=(p - first) * dt, peak_after=(L.argmax(0) - p) * dt,
               stopped_share=float((w["stopped"] > 0).mean()), stopped_by_place=(w["stopped"] > 0).mean(0))
    for m in (0.5, 1.0, 2.0):
        far = L > L[0] + m
        back = np.where(far.any(0), len(L) - 1 - far[::-1].argmax(0), p)
        out[f"back{m:g}"] = np.maximum(back - p, 0) * dt / 60
        if m == 1:
            out["not_back"] = int((back >= len(L) - 1).sum())
    if len(trace):
        out["line"] = L[:, trace[0]].copy(); out["line_last_passed_min"] = (p[trace[0]] + 1) * dt / 60
    return out


def short(c, **k):
    o = {}
    for h in (2.0, 2.5):
        g = gate_walk(c, h, **k); o[f"longest_{h}"] = g["longest"].mean(); o[f"back_min_{h}"] = g["back1"].mean()
        o[f"usual_{h}"] = g["usual"].mean(); o[f"not_back_{h}"] = g["not_back"]
    return o


def main():
    t0 = time.time(); out = {"field_check": check()}; c = Case(); G = {}
    rows = []
    for h in WAITS:
        g = G[h] = gate_walk(c, h, trace=[0])
        rows.append({"wait_sec": h, "usual_m": g["usual"].mean(), "expected_by_wait_m": max(39 * h * LEAD, g["usual"].mean()),
                     "longest_m": mean_band(g["longest"]), "stretch_m": mean_band(g["longest"] - g["usual"]),
                     "through_sec": mean_band(g["through"]), "per_person_sec": g["through"].mean() / 39,
                     "through_x_speed_m": g["through"].mean() * LEAD, "back_min": mean_band(g["back1"]),
                     "back_min_10_50_90": [q_inv(g["back1"], q) for q in (.1, .5, .9)],
                     "back_min_within_0.5m": g["back0.5"].mean(), "back_min_within_2m": g["back2"].mean(),
                     "not_back_in_20min": g["not_back"], "peak_after_last_sec": g["peak_after"].mean(),
                     "stopped_person_share_pct": g["stopped_share"] * 100})
        print(h, round(time.time() - t0, 1), flush=True)
    out["by_wait"] = rows
    out["usual_formula_m"] = common.usual_length(); out["usual_pass_every_sec"] = (0.8 + 0.9 * LEAD) / LEAD
    low = limits(c.z).min(1)
    out["low_limit_and_back"] = {str(h): {"corr": float(np.corrcoef(low, G[h]["back1"])[0, 1]),
                                          "back_min_lowest_is_1.15": float(G[h]["back1"][low <= 1.15].mean()),
                                          "back_min_lowest_above_1.15": float(G[h]["back1"][low > 1.15].mean()),
                                          "columns_lowest_is_1.15": int((low <= 1.15).sum())} for h in (2.0, 2.5)}
    out["ratio_back_2.5_over_2.0"] = ratio_band(G[2.5]["back1"], G[2.0]["back1"])
    out["columns_2.5_back_later"] = int((G[2.5]["back1"] > G[2.0]["back1"]).sum())
    re = [short(Case(s)) for s in REMAKE]; out["remake"] = low_high(re); out["remake_each"] = re
    print("remake", round(time.time() - t0, 1), flush=True)
    pl = [{"place": "主な場", **short(c)}] + [{"place": k, **short(Case(place=k))} for k in PLACES]
    common.DT = 0.1; pl += [{"place": k, **short(Case(), **v)} for k, v in EXTRA.items()]; out["places"] = pl
    print("places", round(time.time() - t0, 1), flush=True)
    json.dump(r4(out), open(RES / "a3661_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_wait.csv", [{**{k: v for k, v in x.items() if not isinstance(v, (list, tuple))},
                                     **{f"{k}{s}": x[k][i] for k in ("longest_m", "through_sec", "back_min") for i, s in enumerate(("", "_low", "_high"))}} for x in rows])
    write_csv(RES / "places.csv", pl)
    write_csv(DATA / "column1_length.csv", [{"sec": (i + 1) * 0.1, "length_2.0": G[2.0]["line"][i], "length_2.5": G[2.5]["line"][i]} for i in range(9, 12000, 10)])
    write_csv(DATA / "per_column.csv", [{"column": r + 1, "lowest_limit": low[r], **{f"{n}_{h}": G[h][k][r] for h in (2.0, 2.5) for n, k in (("longest_m", "longest"), ("through_sec", "through"), ("back_min", "back1"))}} for r in range(200)])

    # 図1：1つ目の列の長さの動き
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); t = np.arange(1, 12001) * 0.1 / 60
    ax.plot(t, G[2.0]["line"], color=ORANGE, lw=2.2, label="2秒の間をあけて通る"); ax.plot(t, G[2.5]["line"], color=ORANGE, lw=1.8, ls="--", label="2.5秒の間をあけて通る")
    ax.axhline(G[2.0]["usual"][0], color=BLUE, lw=1.5, label="ふだんの長さ（始めの長さ）")
    for h in (2.0, 2.5):
        x = G[h]; e = x["line_last_passed_min"]
        ax.plot([e], [x["line"][int(round(e * 600)) - 1]], "o", color=INK, ms=5, label="いちばん後ろの人が通った時" if h == 2.0 else None)
    ax.set_xlim(0, 20); ax.set_ylim(0, 135); ax.set_xticks(range(0, 21, 2)); ax.set_xlabel("歩き始めてからの時間（分）"); ax.set_ylabel("列の長さ（m）")
    ax.set_title("狭い所で伸びた列は、通り終わったあと、ゆっくり戻る（1つ目の列）"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a3661_length_over_time.png", SRC)

    # 図2：間の秒ごとの、いちばん長いときと戻るまで
    use = [x for x in rows if x["wait_sec"] >= 1.4]; fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5)); px = np.arange(len(use))
    for ax, k, yl, tt, f in ((axes[0], "longest_m", "いちばん長いとき（m）", "列はどこまで伸びるか", "{:.1f}"), (axes[1], "back_min", "戻るまで（分）", "通り終わってから元に戻るまで", "{:.1f}")):
        for i, x in enumerate(use):
            solid = x["wait_sec"] == 2.0; out_l = x["wait_sec"] == 2.5
            ax.bar(i, x[k][0], width=0.62, color=ORANGE if solid else ("white" if out_l else LIGHT), edgecolor=ORANGE if solid or out_l else LIGHT, lw=2)
            err(ax, i, x[k]); ax.text(i, x[k][2] + (2.5 if k == "longest_m" else 0.25), f.format(r4(x[k][0])) + ("＊" if k == "back_min" and x["not_back_in_20min"] else ""), ha="center", fontsize=9)
        ax.set_xticks(px); ax.set_xticklabels([f"{x['wait_sec']:g}秒" for x in use]); ax.set_xlabel("前の人が通ってからあける間"); ax.set_ylabel(yl); ax.set_title(tt)
    axes[0].plot(px, [39 * x["wait_sec"] * LEAD for x in use], "D", color=INK, ms=4.5, mfc="white", ls=":", lw=1.2, label="「間の秒×39人×毎秒1.1m」の見込み")
    axes[0].axhline(rows[0]["usual_m"], color=BLUE, lw=1.5, label="ふだんの長さ"); axes[0].set_ylim(0, 172); axes[0].legend(frameon=False, fontsize=9, loc="upper left"); axes[1].set_ylim(0, 13)
    axes[1].text(0.02, 0.97, "＊20分までに戻らない列があり、\n　本当はもっと長い", transform=axes[1].transAxes, fontsize=9, va="top")
    fig.tight_layout(); save(fig, "a3661_by_wait.png", SRC + "。200通りの平均。細い線は平均の幅")

    # 図3：決まりを変えた値と、場の作り直し
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 6.1), sharey=True); names = [x["place"] for x in pl] + ["場の作り直し5通り"]; y = np.arange(len(names))[::-1]
    for ax, k, xl in ((axes[0], "longest", "いちばん長いとき（m）"), (axes[1], "back_min", "戻るまで（分）")):
        for h in (2.0, 2.5):
            v = [x[f"{k}_{h}"] for x in pl]; full = h == 2.0
            for yy, a, n in zip(y, v, names):
                col = ORANGE if n == "主な場" else (BROWN if n.startswith("先読みなし") else GRAY)
                ax.plot(a, yy, "o", ms=8, color=col, mfc=col if full else "white", mew=1.8)
            ax.plot([x[f"{k}_{h}"] for x in re], [0] * 5, "o", ms=6, color=GRAY, mfc=GRAY if full else "white", mew=1.4)
            ax.axvline(v[0], color=ORANGE, lw=0.9, ls="-" if full else "--", zorder=0)
        ax.set_xlim(0, 134 if k == "longest" else 9.6); ax.set_xlabel(xl); ax.grid(axis="x", color="#e6e6e2", lw=0.7)
    axes[0].set_yticks(y); axes[0].set_yticklabels(names)
    axes[0].plot([], [], "o", color=GRAY, ms=8, label="2秒の間"); axes[0].plot([], [], "o", color=GRAY, mfc="white", mew=1.8, ms=8, label="2.5秒の間"); axes[0].legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 0.08))
    fig.suptitle("置き方を1つずつ変えても列は伸びるが、戻るまでの分は大きく動く", y=0.99); fig.tight_layout()
    save(fig, "a3661_places.png", SRC + "。橙は主な場、茶は先読みなし")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
