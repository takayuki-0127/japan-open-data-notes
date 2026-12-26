"""3820 手持ちの棒が6本・8本・10本の箱から4本を選んで、ゆれ幅がちょうど60度（前後2度）の仕掛けを作れる箱は、何%ずつなのか？（四つの棒の仕掛け）

箱を10,000通りずつ作り、4本の選び方と役の決め方を全部ためして、1つでも作れる箱を数える。
"""
import csv
import json
from itertools import combinations, permutations
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, rounded, round_half_up, q_inv, swings, swing, field, share_band, FIELD_EXPECTED, LOW, HIGH,
                    RES, DATA, save, BLUE, GRAY, LIGHT, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3820）。架空の棒の箱10,000通りずつ、乱数の種 3820"
def med(x):
    return float(q_inv(x, 0.5))


def pct(h):
    return float(np.mean(h) * 100)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def show(x, nd=2):
    """図の文字：四捨五入（ちょうど半分は切り上げ）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


BOXES = 10_000
COUNTS = (6, 8, 10)
RULES = {"10〜20cmの棒だけ": dict(low=10., high=20.), "2〜20cmの棒": dict(low=2.), "短い棒ほど出やすい": dict(how="short"), "1cmおきの長さだけ": dict(how="whole"), "8〜12cmの棒だけ": dict(low=8., high=12.)}
SHORT = ((5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 20))


def boxes(n, seed=3820, low=LOW, high=HIGH, how="flat"):
    """棒 n 本の箱［箱×本数］。短い順に並べて返す"""
    u = np.random.default_rng([seed, n]).random((BOXES, n))
    x = low * (high / low) ** u if how == "short" else low + np.floor(u * (high - low + 1)) if how == "whole" else low + (high - low) * u
    return np.sort(x, 1)


def search(L, goals=(60.0,), tol=2.0):
    """目標のゆれ幅ごとに、前後 tol 度に入る組み方の数と、いちばん近い組み方のずれ（度）、1つでも作れる4本の選び方の数"""
    n = L.shape[1]; got = np.zeros((len(goals), len(L)), int); near = np.full(got.shape, 999.0); four = np.zeros_like(got)
    for i in combinations(range(n), 4):
        any4 = np.zeros(got.shape, bool)
        for j in ((1, 2, 3), (2, 1, 3), (3, 1, 2)):          # つなぐ棒を3本のどれにするか。残り2本（ゆれる棒と台の棒）の入れかえはゆれ幅が同じ
            q = L[:, [i[0], i[j[0]], i[j[1]], i[j[2]]]]; ok = swings(q); s = np.full(len(L), 999.0); s[ok] = swing(q[ok])
            for g, goal in enumerate(goals):
                e = np.abs(s - goal); got[g] += 2 * (e <= tol); any4[g] |= e <= tol; np.minimum(near[g], np.where(ok, e, 999.0), out=near[g])
        four += any4
    return got, near, four


def summary(n, **kw):
    got, near, _ = search(boxes(n, **kw)); return {"can": pct(got[0] > 0), "ways_mean": float(got[0].mean()), "nearest_median": med(near[0])}


def main():
    out = {"field_check": checked(), "main": {}, "goals": {}, "by_shortest": {}, "per_box": {}}
    hist = {}
    for n in COUNTS:
        L = boxes(n); goals = (40.0, 60.0, 80.0, 100.0); got, near, four = search(L, goals); w, e, f = got[1], near[1], four[1]; h = w > 0
        picks = comb(n, 4); p = f.sum() / (picks * BOXES)
        out["main"][str(n)] = {"can": pct(h), "band": share_band(h), "ways_mean": float(w.mean()), "ways_median": med(w), "ways_p90": float(q_inv(w, .9)), "ways_max": int(w.max()), "picks": picks, "ways_per_pick": float(w.mean() / picks),
                               "nearest_median": med(e), "within1": pct(e <= 1), "within5": pct(e <= 5), "one_pick_can": float(p * 100), "if_separate": float((1 - (1 - p) ** picks) * 100)}
        top = np.sort(w)[::-1]; out["main"][str(n)]["top_tenth_share"] = float(top[:BOXES // 10].sum() / w.sum() * 100)
        out["goals"][str(n)] = {str(int(g)): pct(got[k] > 0) for k, g in enumerate(goals)}
        out["by_shortest"][str(n)] = [{"shortest_from": a, "shortest_to": b, "boxes": int(m.sum()), "can": pct(h[m]) if m.sum() else None, "band": [float(np.clip(v, 0, 100)) for v in share_band(h[m])] if m.sum() else None} for a, b in SHORT for m in [(L[:, 0] >= a) & (L[:, 0] < b)]]
        r = L[:, -1] / L[:, 0]; k = 1 / np.sin(np.radians(31)); out["per_box"][str(n)] = {"too_close_boxes": int((r < k).sum()), "too_close_can": int(h[r < k].sum()), "limit": float(k)}
        hist[n] = np.bincount(np.minimum(w // 2, 51), minlength=52)
    out["remake"] = {str(k): {str(n): summary(n, seed=3820 * 100 + k)["can"] for n in COUNTS} for k in range(1, 6)}
    out["places"] = {k: {str(n): summary(n, **kw) for n in COUNTS} for k, kw in RULES.items()}
    # ---- ゆれ幅の下限（式どおり）：両端で、ゆれる棒の先と回す棒の根もとの間は回す棒の2倍だけ変わる → ゆれ幅 ≧ 2×逆の正弦（回す棒÷ゆれる棒） ----
    q = field(); s = swing(q); fl = 2 * np.degrees(np.arcsin(q[:, 0] / np.minimum(q[:, 2], q[:, 3])))
    out["floor"] = {"min_gap_deg": float((s - fl).min()), "swap_gap_deg": float(np.abs(swing(q[:, [0, 1, 3, 2]]) - s).max()), "range10_20": 60.0, "range8_12": float(2 * np.degrees(np.arcsin(8 / 12)))}
    # ---- 別の数え方：先頭200箱を、役の決め方24通りで1つずつ数える ----
    bad = 0
    for n in (6, 8):
        L = boxes(n)[:200]; w = search(L)[0][0]
        for k, row in enumerate(L):
            z = np.array(list(permutations(row, 4))); z = z[swings(z)]; bad += int((np.abs(swing(z) - 60) <= 2).sum() != w[k])
    out["one_by_one"] = {"boxes": 400, "different": bad}
    dump(out, "a3820_main.json"); M = out["main"]
    wcsv(RES / "boxes.csv", [{"bars_in_box": n, **{k: M[str(n)][k] for k in ("can", "picks", "ways_mean", "ways_median", "ways_p90", "nearest_median", "within1", "within5", "one_pick_can", "if_separate")}} for n in COUNTS])
    wcsv(RES / "by_shortest.csv", [{"bars_in_box": int(n), "shortest_from": r["shortest_from"], "shortest_to": r["shortest_to"], "boxes": r["boxes"], "can": "" if r["can"] is None else r["can"]} for n, v in out["by_shortest"].items() for r in v])
    wcsv(RES / "places.csv", [{"rule": k, **{f"can_{n}bars": v[str(n)]["can"] for n in COUNTS}} for k, v in [("主な場", M)] + list(out["places"].items())] + [{"rule": "作り直し" + k, **{f"can_{n}bars": v[str(n)] for n in COUNTS}} for k, v in out["remake"].items()])
    wcsv(DATA / "ways_counts.csv", [{"ways": 2 * i if i < 51 else "102以上", **{f"boxes_{n}bars": int(hist[n][i]) for n in COUNTS}} for i in range(52)])
    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); xs = range(3)
    ax.bar(xs, [M[str(n)]["can"] for n in COUNTS], color=BLUE, width=.55)
    for i, n in enumerate(COUNTS):
        ax.errorbar(i, M[str(n)]["can"], yerr=err(M[str(n)]["band"]), color=INK, capsize=4, lw=1.2); ax.text(i - .02, M[str(n)]["can"] + 2.2, show(M[str(n)]["can"], 1) + "%", ha="right", fontsize=11)
    ax.plot(xs, [M[str(n)]["if_separate"] for n in COUNTS], "D", color="white", mec=INK, ms=8, label="選び方どうしが無関係なら、と見込んだ値")
    ax.set_xticks(xs); ax.set_xticklabels([f"{n}本の箱\n（4本の選び方 {comb(n, 4)}通り）" for n in COUNTS]); ax.set_ylim(0, 112); ax.set_ylabel("ゆれ幅60度（前後2度）を作れる箱（%）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title("5〜20cmの棒の箱：本数が増えると作れる箱は増える"); save(fig, "a3820_boxes.png", SRC + "。細い縦線は割合の幅")
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for n, mk, ls in ((10, "^", ":"), (8, "s", "--"), (6, "o", "-")):
        v = [r for r in out["by_shortest"][str(n)] if r["boxes"] >= 100]; ax.plot([SHORT.index((r["shortest_from"], r["shortest_to"])) for r in v], [r["can"] for r in v], marker=mk, ls=ls, color=BLUE, lw=1.8, ms=7, label=f"{n}本の箱")
    ax.set_xticks(range(6)); ax.set_xticklabels(["5〜6", "6〜7", "7〜8", "8〜9", "9〜10", "10以上"]); ax.set_ylim(0, 104); ax.set_xlabel("箱の中でいちばん短い棒の長さ（cm）"); ax.set_ylabel("作れる箱（%）"); ax.legend(frameon=False)
    ax.set_title("短い棒が1本も入っていない箱では、作れる割合が落ちる（この場）"); save(fig, "a3820_shortest.png", SRC + "。箱が100より少ない区切りは描いていない")
    # ---- 図3 ----
    rows = [("主な場（5〜20cm）", M, BLUE)] + [(k, v, GRAY) for k, v in out["places"].items()]; fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True)
    for ax, n in zip(axes, COUNTS):
        for i, (k, v, c) in enumerate(rows): ax.barh(i, v[str(n)]["can"], color=c, height=.6); ax.text(v[str(n)]["can"] + (1.5 if i else 5), i, (show(v[str(n)]["can"], 2 if v[str(n)]["can"] < 1 else 1) if v[str(n)]["can"] else "0") + "%", va="center", fontsize=9.5)
        for v in out["remake"].values(): ax.plot(v[str(n)], 0, "o", color="white", mec=INK, ms=4, zorder=5)
        ax.set_xlim(0, 125); ax.set_xticks([0, 50, 100]); ax.set_title(f"{n}本の箱"); ax.set_xlabel("作れる箱（%）")
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([k[0] for k in rows]); axes[0].invert_yaxis(); fig.suptitle("10cmより短い棒がない箱では、10本あってもほとんど作れない", fontsize=13); fig.tight_layout()
    save(fig, "a3820_places.png", SRC + "。白い丸は箱を作り直した5通り")


if __name__ == "__main__":
    main()
