"""3729 正方形・三角形・縦横2対1の四角の石を、丸さが95%になるまで磨くと、重さは真ん中の石で何%ずつ減るのか？（石の角の取れ方）

石の断面だけの計算。形ごとに同じ石を4,000個置き、丸さが初めて90%・95%以上になった回の、軽くなった割合を数える。
始めの広さの9割が減っても届かない石は「届かない」とする。"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from common import *

NO = 3729
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。石の断面だけの計算（乱数の種 {FIELD_SEED}）"
# 決まりを1つだけ変えた6通り。scale は欠けの大きさの倍（回数はその分の1）
RULES = {"欠けを半分（0.1%）": dict(scale=.5), "欠けを2倍（0.4%）": dict(scale=2), "始めの面が5つ": dict(faces=5), "始めの面が9つ": dict(faces=9),
         "2割の回は面ごと欠ける": dict(flat=.2), "そのときの広さの0.2%": dict(rest=True)}


def seed_of(k):
    """k＝0 は主な場、1〜5 は作り直しの場の種"""
    return FIELD_SEED * 100 + k if k else FIELD_SEED


def band(v):
    return dict(zip(("value", "band_low", "band_high"), mean_band(v)))


def ratio(a, b):
    return dict(zip(("value", "band_low", "band_high"), ratio_band(a, b)))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader()
        w.writerows({k: ((f"{x:.6f}" if abs(x) >= 5e-7 else "0.000000") if isinstance(x, float) else x) for k, x in r.items()} for r in rows)


def flat3(name, d):
    return {name: d["value"], name + "_band_low": d["band_low"], name + "_band_high": d["band_high"]}


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def draw(ax, p, i, color, at=(0.0, 0.0), **kw):
    """i 番目の石の形を描く（真ん中は、角の座標のもとの点のまま）"""
    ax.add_patch(Polygon(p[0][i, :p[1][i]] + np.array(at), closed=True, facecolor=color, **kw))


def finish(out):
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


KINDS = {"square": ("正方形", GREEN), "triangle": ("正三角形", PURPLE), "box": ("縦横2対1の四角", BROWN)}
LINES = (90, 95)
LIMIT = 450                     # 0.2%の欠けで450回＝始めの広さの9割


def first_pass(stones, k, scale=1.0, flat=0.0, rest=False, each=None):
    """石ごとの、丸さが 90・95 に初めて届いた回（届かなければ -1）。each が無ければ、95に届いた石は、そのあと計算から外す（乱数は全部の石の分を引く）"""
    v, kk = stones; n = len(kk); rng = np.random.default_rng([seed_of(k), 1]); on = np.arange(n)
    r = roundness(v, kk); got = {g: np.where(r >= g, 0, -1) for g in LINES}
    if each: each(0, v, kk, r)
    for t in range(1, round(LIMIT / scale) + 1):
        ang = rng.random(n)[on] * 2 * np.pi
        if flat > 0:
            u = rng.random((2, n))[:, on]; ang = np.where(u[0] < flat, face_angle(v, kk, u[1]), ang)
        v, kk = chip_once(v, kk, ang, CHIP * scale * (area(v, kk) if rest else np.ones(len(on)))); r = roundness(v, kk)
        for g in LINES:
            new = (got[g][on] < 0) & (r >= g); got[g][on[new]] = t
        if each:
            each(t, v, kk, r)
        else:
            stay = got[95][on] < 0; on, v, kk = on[stay], v[stay], kk[stay]
            if not len(on): break
            v = v[:, :kk.max()]
    return got


def loss_of(t, scale=1.0, rest=False):
    """回数を、軽くなった割合（%）にする。届かない石は無限大"""
    a = 100 * (1 - (1 - CHIP * scale) ** np.maximum(t, 0)) if rest else t * CHIP * scale * 100
    return np.where(t < 0, np.inf, a)


def summary(loss):
    """真ん中の石・10%点・90%点（無限大は None＝届かない）と、かごごとの真ん中の値の平均"""
    f = lambda x: float(x) if np.isfinite(x) else None; b = np.array([q_inv(x, .5) for x in loss.reshape(-1, STONES)])
    return {"median": f(q_inv(loss, .5)), "basket_medians": band(b) if np.isfinite(b).all() else None, "p10": f(q_inv(loss, .1)), "p90": f(q_inv(loss, .9)),
            "not_reached_pct": float(np.isinf(loss).mean() * 100)}


def scene(k=0, n=4000, **a):
    o = {}
    for kind in KINDS:
        g = first_pass(same_stones(kind, n), k, **a); o[kind] = {str(q): summary(loss_of(t, a.get("scale", 1.0), a.get("rest", False))) for q, t in g.items()}
    return o


def main():
    t0 = time.time(); out = {"field_check": check()}; print("場の確かめ", out["field_check"]["all_equal"])
    out["main"], track, loss, shots = {}, {}, {}, {}
    for kind in KINDS:                                                       # 主な場：丸さの動きも残す
        s = same_stones(kind, 4000); rows = []; keep = {}
        def each(t, v, kk, r):
            rows.append(float(r.mean()))
            keep[t] = (v[:200].copy(), kk[:200].copy())
        g = first_pass(s, 0, each=each); L = {q: loss_of(t) for q, t in g.items()}
        out["main"][kind] = {str(q): summary(x) for q, x in L.items()}; out["main"][kind]["round_start"] = rows[0]
        track[kind], loss[kind] = rows, L[95]; med = out["main"][kind]["95"]["median"]; T = round(med / (CHIP * 100))
        near = np.flatnonzero(g[95][:200] == T)
        if not len(near): near = np.array([int(np.abs(np.where(g[95][:200] < 0, 10 ** 6, g[95][:200]) - T).argmin())])
        i = int(near[0]); shots[kind] = (i, int(g[95][i]), keep[0], keep[int(g[95][i])])
        out["main"][kind]["picture_stone"] = {"number": i, "loss": float(g[95][i] * CHIP * 100)}
        print(kind, out["main"][kind], round(time.time() - t0, 1), flush=True)
    out["chip"] = {f"{c}": scene(scale=c / .2) for c in (.4, .1, .05)}; print("欠け", round(time.time() - t0, 1), flush=True)
    out["rules"] = {r: scene(**RULES[r]) for r in ("2割の回は面ごと欠ける", "そのときの広さの0.2%")}; print("決まり", round(time.time() - t0, 1), flush=True)
    out["remake"] = {str(seed_of(k)): scene(k) for k in (1, 2, 3)}; print("作り直し", round(time.time() - t0, 1), flush=True)
    out["n10000"] = scene(n=10000); print("10,000個", round(time.time() - t0, 1), flush=True)
    finish(out)

    # ---- 表 ----
    sets = [("主な場（0.2%）", out["main"])] + [(f"欠け{c}%", x) for c, x in out["chip"].items()] + list(out["rules"].items()) + [(f"作り直し（種{k}）", x) for k, x in out["remake"].items()] + [("10,000個", out["n10000"])]
    rows = [{"setting": n, "shape": KINDS[kind][0], "line_pct": q, "median_loss_pct": z["median"] if z["median"] is not None else "届かない", "p10_loss_pct": z["p10"] if z["p10"] is not None else "届かない",
             "p90_loss_pct": z["p90"] if z["p90"] is not None else "届かない", "not_reached_pct": z["not_reached_pct"]} for n, x in sets for kind in KINDS for q in LINES for z in [x[kind][str(q)]]]
    write_csv(RES / "settings.csv", rows)
    write_csv(DATA / "roundness_by_loss.csv", [{"loss_pct": t * CHIP * 100, **{k: track[k][t] for k in KINDS}} for t in range(LIMIT + 1)])
    write_csv(DATA / "loss_at_95_per_stone.csv", [{"stone": i, **{k: (float(loss[k][i]) if np.isfinite(loss[k][i]) else "届かない") for k in KINDS}} for i in range(4000)])

    # ---- 図1：始めの形と、95%に届いたとき ----
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, (kind, (name, col)) in zip(axes, KINDS.items()):
        i, t, a, b = shots[kind]; draw(ax, a, i, "none", edgecolor=INK, ls=":", lw=1.3, label="始めの形"); draw(ax, b, i, col, alpha=.75, label="95%に届いたとき")
        p = a[0][i, :a[1][i]]; c = (p.min(0) + p.max(0)) / 2; ax.set_xlim(c[0] - .85, c[0] + .85); ax.set_ylim(c[1] - .85, c[1] + .85); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{name}\n始めの丸さ{round_half_up(out['main'][kind]['round_start'], 1)}% → {round_half_up(t * CHIP * 100, 1)}%軽くなって95%", fontsize=10.5); ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(.5, -.1), ncol=2)
    fig.subplots_adjust(left=.01, right=.99, bottom=.06, top=.82, wspace=.05); fig.suptitle("丸さが95%に届いたときの形（1回に始めの広さの0.2%ずつ欠ける場）", y=1.04)
    save(fig, "a3729_shapes.png", SRC + "。減りが真ん中の値と同じか、いちばん近い石のうち、番号の最も小さい石（形ごとに始めの200個から選んだ）", y=-.04)

    # ---- 図2：真ん中の石の減り（欠けの大きさごと） ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); cs = [("0.05%", out["chip"]["0.05"]), ("0.1%", out["chip"]["0.1"]), ("0.2%（主な場）", out["main"]), ("0.4%", out["chip"]["0.4"])]
    for j, (kind, (name, col)) in enumerate(KINDS.items()):
        for i, (_, x) in enumerate(cs):
            z = x[kind]["95"]; X = i + (j - 1) * .26; m = z["median"]
            if m is None:
                ax.bar(X, 90, .23, color="white", edgecolor=col, hatch="///", lw=1); ax.text(X, 91, "半分が\n届かない", ha="center", fontsize=8.5); continue
            ax.bar(X, m, .23, color=col, label=name if i == 0 else None); hi = z["p90"] if z["p90"] is not None else 90; ax.plot([X, X], [z["p10"], hi], color=INK, lw=1)
            if z["p90"] is None: ax.plot(X, 90, "^", color=INK, ms=5)
            ax.text(X, hi + (1.5 if z["p90"] is not None else 3.5), f"{round_half_up(m, 1)}%", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([c for c, _ in cs]); ax.set_xlabel("1回に欠ける大きさ（始めの広さに対する割合）"); ax.set_ylabel("真ん中の石の、軽くなった割合（%）"); ax.set_ylim(0, 108); ax.set_yticks(range(0, 91, 15))
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.0)); ax.set_title("丸さが95%に届くまでに減る重さ")
    save(fig, "a3729_loss_by_chip.png", SRC + "。縦の線は10%点〜90%点、▲は90%点の石が9割減っても届かない印。数字は真ん中の値")

    # ---- 図3：減るほどの丸さ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); x = np.arange(LIMIT + 1) * CHIP * 100
    for kind, (name, col) in KINDS.items(): ax.plot(x[:401], track[kind][:401], color=col, lw=2, label=name)
    ax.axhline(95, color=INK, ls=":", lw=1); ax.text(.5, 95.4, "95%", fontsize=9); ax.set_xlim(0, 80); ax.set_ylim(58, 100); ax.set_xlabel("軽くなった割合（%）"); ax.set_ylabel("丸さの平均（%。軸は58から）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("四角は三角形より丸く始まるが、途中で追い抜かれる")
    save(fig, "a3729_track.png", SRC + "。形ごとに4,000個の平均")
    print("終わり", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
