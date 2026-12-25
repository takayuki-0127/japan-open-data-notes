"""3647 探し物に似た別の物があり、1つ確かめるのに1分かかるとき、見つかるまでの平均が何倍になるかを数える

共通の場（乱数の種3645）の20,000回に、似た物の置き場所・気づく回・手に取る順（種3647）を足す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

KINDS = {"base": "主な置き方", "flat": "ありそうな割合の偏りを弱くする", "steep": "ありそうな割合の偏りを強くする", "cluster": "ありそうな部屋が近くに集まる",
         "find50": "1回で見つかる割合を50%にする", "row": "20部屋を1列に並べる", "rooms40": "40部屋（横8・縦5）にする"}
REDO = [364501, 364502, 364503, 364504, 364505]


class Field:
    """場と、置き方を1つだけ変えた場"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.redo = 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS))
        self.n = self.cols * self.rows; self.find = .5 if kind == "find50" else FIND
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        self.walk = walk_seconds(self.cols, self.rows)
        if kind == "cluster":      # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely = likely_order(self.p); self.edge = edge_order(RUNS, self.n)

    def rng(self, art, i=0):
        """場面で引く乱数。作り直した場では、場ごとに別の乱数にする"""
        return np.random.default_rng([art, self.redo, i] if self.redo else [art, i])


def m(sec):
    """秒の列 → 分の平均と幅"""
    return mean_band(np.asarray(sec) / 60)


def pct(x):
    return mean_band(np.asarray(x, float) * 100)


def dist(sec):
    x = np.asarray(sec) / 60
    return {"p10": float(q_inv(x, .1)), "median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(x.max())}


def spread(rows, key):
    """作り直し5通りの、いちばん小さい値・大きい値"""
    v = [r[key][0] if isinstance(r[key], (tuple, list)) else r[key] for r in rows]
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


COUNTS = [5, 10, 15, 20, 25, 30]
CHECK_S = 60          # 似た物を1つ確かめる時間（秒）


def lookalikes(f, order="likely", place="even", forget=False):
    """見つかるまでに確かめる似た物の数［回］を、個数ごとに返す。返り値：似た物がないときの時間（秒）、{個数: 確かめた数}"""
    r = f.rng(3647); where, see, tie = (r.random((RUNS, 30)) for _ in range(3)); mine = r.random(RUNS)
    k = found_try(f.v, f.find); seq = f.likely if order == "likely" else f.edge; base = cycle_time(seq, f.room, k, f.walk)
    rooms = np.minimum((where * f.n).astype(int), f.n - 1) if place == "even" else np.stack([pick_room(f.p, where[:, j]) for j in range(30)], 1)
    pos = np.argsort(seq, 1); at = np.take_along_axis(pos, rooms, 1); my = np.take_along_axis(pos, f.room[:, None], 1)
    if forget:          # 確かめたことを覚えていない：同じ部屋を見るたびに、気づけば確かめ直す
        laps = np.where(at < my, k[:, None], k[:, None] - 1); same = (at == my) & (see < f.find) & (tie < mine[:, None]); out = {}
        for n in (10, 30):
            out[n] = f.rng(3647, 1).binomial(laps[:, :n], f.find).sum(1) + same[:, :n].sum(1)
        return base, out
    nth = np.floor(np.log1p(-see) / np.log(1 - f.find)).astype(int) + 1        # 似た物に、その部屋を何回目に見て気づくか
    before = (nth < k[:, None]) | ((nth == k[:, None]) & ((at < my) | ((at == my) & (tie < mine[:, None]))))
    return base, {n: before[:, :n].sum(1) for n in COUNTS}


def summary(f, **kw):
    base, c = lookalikes(f, **kw); o = {"none": m(base)}
    for n in c:
        t = base + CHECK_S * c[n]; o |= {f"mean_{n}": m(t), f"ratio_{n}": ratio_band(t, base), f"count_{n}": mean_band(c[n]), f"added_{n}": m(t - base), f"met_pct_{n}": mean_band(c[n] / n * 100)}
    return o


VARIANTS = {"even": ("主な置き方（似た物は建物じゅうに同じ割合）", {}), "gather": ("似た物も、ありそうな部屋に集まる", {"place": "likely"}),
            "forget": ("確かめた物を覚えておらず、確かめ直す", {"forget": True}), "edge": ("端から順に探す", {"order": "edge"})}


def by_steps(f, runs=1000, n=30):
    """別の作り：1回ずつ、部屋を見るたびに気づいた似た物を1つずつ確かめる"""
    r = f.rng(3647); where, see, tie = (r.random((RUNS, 30)) for _ in range(3)); mine = r.random(RUNS); k = found_try(f.v, f.find); out = []
    for i in range(runs):
        put = [min(int(x * f.n), f.n - 1) for x in where[i, :n]]; nth = []
        for s in see[i, :n]:
            j, left = 1, 1 - f.find
            while s >= 1 - left:
                j += 1; left *= 1 - f.find
            nth.append(j)
        looks = [0] * f.n; done = 0; step = 0
        while True:
            room = int(f.likely[i][step % f.n]); step += 1; looks[room] += 1; hit = room == f.room[i] and looks[room] == k[i]
            done += sum(1 for j in range(n) if put[j] == room and nth[j] == looks[room] and (not hit or tie[i, j] < mine[i]))
            if hit:
                break
        out.append(done)
    return np.array(out)


def main():
    out = start(); f = Field(); out["variants"] = {k: summary(f, **kw) for k, (_, kw) in VARIANTS.items()}; M = out["main"] = out["variants"]["even"]
    base, c = lookalikes(f); out["dist"] = {"none": dist(base)} | {n: dist(base + CHECK_S * c[n]) for n in (10, 30)}
    out["added_ratio_30_to_10"] = float(c[30].mean() / c[10].mean()); k = found_try(f.v, f.find)
    out["met_30_by_try"] = {name: {"runs_pct": pct(s)[0], "count": mean_band(c[30][s])} for name, s in (("1回目に見て見つかる回", k == 1), ("2回目", k == 2), ("3回目より後", k > 2))}
    out["met_none_pct"] = {n: pct(c[n] == 0) for n in (10, 30)}
    write_csv(DATA / "by_count.csv", [{"lookalikes": 0, "minutes": M["none"][0], "low": M["none"][1], "high": M["none"][2], "ratio": 1.0, "ratio_low": 1.0, "ratio_high": 1.0, "checked": 0.0}]
              + [{"lookalikes": n, "minutes": M[f"mean_{n}"][0], "low": M[f"mean_{n}"][1], "high": M[f"mean_{n}"][2], "ratio": M[f"ratio_{n}"][0], "ratio_low": M[f"ratio_{n}"][1], "ratio_high": M[f"ratio_{n}"][2], "checked": M[f"count_{n}"][0]} for n in COUNTS])
    h = [np.bincount(c[n], minlength=31) for n in (10, 30)]; write_csv(DATA / "checked_counts.csv", [{"checked": i, "runs_of_10": int(h[0][i]), "runs_of_30": int(h[1][i])} for i in range(31)])
    redo = {k: [] for k in VARIANTS}
    for s in REDO:
        g = Field(seed=s)
        for k_, (_, kw) in VARIANTS.items():
            redo[k_].append(summary(g, **kw))
    out["remake"] = {k_: {x: spread(v, x) for x in v[0]} for k_, v in redo.items()}
    out["places"] = []
    for kd in KINDS:
        o = summary(Field(kd)); out["places"].append({"place": KINDS[kd], "none_min": o["none"][0]} | {f"{x}_{n}": o[f"{x}_{n}"][0] for n in (10, 30) for x in ("mean", "ratio", "count")} | {f"ratio_{n}_{e}": o[f"ratio_{n}"][i] for n in (10, 30) for i, e in ((1, "low"), (2, "high"))})
    write_csv(RES / "places.csv", out["places"])
    write_csv(RES / "variants.csv", [{"variant": VARIANTS[k_][0]} | {f"ratio_{n}{e}": o[f"ratio_{n}"][i] for n in (10, 30) for i, e in enumerate(("", "_low", "_high"))} for k_, o in out["variants"].items()])
    out["by_steps_1000_equal"] = bool((by_steps(f) == c[30][:1000]).all()); finish(out, "a3647_main.json")

    SRC = "出典：作成者が置いた架空の20部屋（乱数の種 3645）と似た物（乱数の種 3647）。20,000回"
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = [0] + COUNTS; y = [M["none"]] + [M[f"mean_{n}"] for n in COUNTS]
    for i, (a, v) in enumerate(zip(x, y)):
        ax.bar(a, v[0], 3.4, color=BLUE if i == 0 else ORANGE, label={0: "似た物なし", 1: "似た物あり"}.get(i)); ax.errorbar(a, v[0], [[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=4, lw=1.2)
        ax.text(a, v[2] + 1.2, "1倍" if i == 0 else f"{M[f'ratio_{a}'][0]:.3f}倍", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_ylim(0, 58); ax.set_xlabel("建物にある似た物の数（個）"); ax.set_ylabel("見つかるまでの平均（分）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("似た物の数に比例して延びる（1つ確かめるのに1分）")
    save(fig, "a3647_by_count.png", SRC)

    fig, ax = plt.subplots(figsize=(8.6, 4.6)); ax.bar(np.arange(31), h[1] / RUNS * 100, .8, color=ORANGE, label="確かめた似た物の数ごとの、回の割合"); v = M["count_30"][0]
    ax.axvline(v, color=INK, lw=1.4); ax.text(v + .4, 10, f"平均{v:.2f}個", fontsize=10); ax.set_xlabel("見つかるまでに確かめた似た物（個。建物には30個ある）"); ax.set_ylabel("回の割合（%）"); ax.set_xlim(-1, 31); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title(f"見つかるまでに確かめるのは、30個のうち平均{v:.2f}個")
    save(fig, "a3647_checked.png", SRC)

    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.8), sharex=True)
    lab = ["主な置き方", "似た物も、ありそうな\n部屋に集まる", "確かめた物を覚えて\nおらず、確かめ直す", "端から順に探す"]; vs = [out["variants"][k_]["ratio_30"] for k_ in VARIANTS]; rs = [[r["ratio_30"][0] for r in redo[k_]] for k_ in VARIANTS]
    for i, (v, r) in enumerate(zip(vs, rs)):
        ax[0].errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=8, color=GREEN if i == 3 else ORANGE, ecolor=INK, capsize=4, label={0: "ありそうな順", 3: "端から順"}.get(i)); ax[0].plot(r, [i + .22] * 5, "o", color=GRAY, ms=4, label="作り直し5通り" if i == 0 else None); ax[0].text(v[0], i - .2, f"{v[0]:.3f}倍", ha="center", fontsize=9.5)
    ax[0].set_yticks(range(4), lab, fontsize=9.5); ax[0].set_ylim(3.6, -.6); ax[0].set_title("似た物と順の決め方を変える"); ax[0].legend(frameon=False, fontsize=9, loc="lower left")
    for i, r in enumerate(out["places"]):
        ax[1].errorbar(r["ratio_30"], i, xerr=[[r["ratio_30"] - r["ratio_30_low"]], [r["ratio_30_high"] - r["ratio_30"]]], fmt="o", ms=8, color=ORANGE if i == 0 else GRAY, ecolor=INK, capsize=4, label={0: "主な置き方", 1: "置き方を1つだけ変えた場"}.get(i)); ax[1].text(r["ratio_30"], i - .24, f"{r['ratio_30']:.3f}倍", ha="center", fontsize=9.5)
    ax[1].set_yticks(range(7), [r["place"] for r in out["places"]], fontsize=9.5); ax[1].set_ylim(6.6, -.6); ax[1].set_title("建物の置き方を変える（ありそうな順）"); ax[1].set_xlim(1, 1.5); ax[1].legend(frameon=False, fontsize=9, loc="lower right")
    for a in ax:
        a.set_xlabel("似た物が30個のとき、ないときの何倍か")
    fig.tight_layout(); save(fig, "a3647_places.png", SRC)


if __name__ == "__main__":
    main()
