"""3416 強さ2でそろった100個の合わせる仕組みを止めると、そろい具合が半分に落ちるまでの時間は、そろうのにかかった時間の何分の1なのか？（点滅のそろい）

共通の場（場の種3405）を使う。場面の乱数は使わない。60秒で強さを0にし、20秒続ける。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の灯り（乱数の種 3405）"
REMAKES = (340501, 340502, 340503, 340504, 340505)
SHAPES = {"flat": "均しい", "tails": "散らばりの大きい灯りがまざる", "camps": "速い組と遅い組が半分ずつ"}
_fields = {}


def field(seed=FIELD_SEED, shape="hill", lights=LIGHTS):
    """場の乱数（同じ場は1度だけ作る）"""
    key = seed, shape, lights
    if key not in _fields:
        _fields[key] = make_field(seed, lights, shape=shape)
    return _fields[key]


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def M(v): return list(mean_band(v))


def sd(v): return float(np.std(v, ddof=1))


def span(v): return [float(min(v)), float(max(v))]


def t(v, nd=4): return f"{round_half_up(v, nd):.{nd}f}"


def flat3(name, b): return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def whisk(ax, x, b): ax.vlines(x, b[1], b[2], color=INK, lw=1.3, zorder=5)


STOP, AFTER = 60, 20                     # 止める時刻と、止めてから続ける時間（秒）
AT = int(round(STOP / STEP))


def run(strength, seed=FIELD_SEED, shape="hill", spread=SPREAD, n=LIGHTS):
    z, a = field(seed, shape); return shine(spread * z[:n], a[:n], strength, cut=STOP, seconds=STOP + AFTER)["level"]


def read(name, strength, x, half=.5, **tag):
    """そろうまでの時間、止めた瞬間の値の half 倍に落ちるまでの時間、その比"""
    up = reach(x[:AT + 1]); down = first_cross(x[AT:], half * x[AT], False); assert not (np.isnan(up).any() or np.isnan(down).any())
    return {"setting": name, "strength": float(strength), "up": M(up), "down": M(down), "times": list(ratio_band(down, up)), "up_median": float(np.median(up)), "down_median": float(np.median(down)),
            "level_at_stop": M(x[AT]), "level_at_end": M(x[-1]), "runs_down_shorter_pct": float(100 * (down < up).mean()), "up_5_95": [float(q_inv(up, q)) for q in (.05, .95)], "down_5_95": [float(q_inv(down, q)) for q in (.05, .95)], **tag}, up, down


def row(r): return {"setting": r["setting"], "strength": r["strength"], **flat3("up", r["up"]), **flat3("down", r["down"]), **flat3("times", r["times"]), "level_at_stop": r["level_at_stop"][0], "runs_down_shorter_pct": r["runs_down_shorter_pct"]}


def main():
    out = checked(); x = run(2.); out["main"], up, down = read("主な場", 2., x); curve = x.mean(1)
    out["after_stop"] = [{"seconds": s, "level": M(x[AT + int(round(s / STEP))])} for s in (0, .5, 1, 1.5, 2, 3, 4, 5, 10, 20)]
    z, a = field(); same = shine(SPREAD * z, 0 * a, 0., seconds=AFTER)["level"]
    out["same_angle"] = {"rule": float(np.sqrt(2 * np.log(2)) / SPREAD), "counted": M(first_cross(same, np.full(RUNS, .5), False))}
    out["quarter"] = read("4分の1まで落ちる", 2., x, .25)[0]
    # 止めた瞬間に、速い灯りほど先にいるか：速さの順に5つに分けた角度のずれ（全体の向きからの度）
    o = shine(SPREAD * z, a, 2.)["end"]; lead = np.angle(np.exp(1j * (o - np.angle(np.exp(1j * o).mean(0))))); order = np.argsort(np.argsort(z, 0), 0) // 20
    out["angle_by_speed"] = [{"group": g + 1, "speed_minus_mean": float((SPREAD * (z - z.mean(0)))[order == g].mean()), "angle_degrees": M(np.degrees(np.where(order == g, lead, 0).sum(0) / 20))} for g in range(5)]
    out["by_strength"] = [out["main"] if k == 2 else read("主な場", k, run(k))[0] for k in (1., 1.2, 1.5, 2., 3., 4., 6.)]
    out["by_spread"] = [out["main"] if s == SPREAD else read(f"ばらつき{s:g}", 2., run(2., spread=s), spread=s)[0] for s in (.1, .25, .3, .5, 1.)]
    out["others"] = [read("形：" + n, 2., run(2., shape=s))[0] for s, n in SHAPES.items()] + [read(f"{n}個", 2., run(2., n=n))[0] for n in (10, 50)]
    rows = []
    for s in REMAKES:
        r = read("作り直し", 2., run(2., seed=s))[0]; rows.append({"seed": s, "up": r["up"][0], "down": r["down"][0], "times": r["times"][0]}); _fields.pop((s, "hill", LIGHTS))
    out["remake"] = {"rows": rows, "range": {k: span([r[k] for r in rows]) for k in ("up", "down", "times")}}
    dump(out, "a3416_main.json")
    write(RES / "by_strength.csv", [row(r) for r in out["by_strength"]]); write(RES / "by_spread.csv", [{"spread": s, **row(r)} for s, r in zip((.1, .25, .3, .5, 1.), out["by_spread"])]); write(RES / "others.csv", [row(r) for r in out["others"] + [out["quarter"]]]); write(RES / "remake.csv", rows)
    write(DATA / "mean_curve.csv", [{"second": round(i * STEP, 1), "level": float(v)} for i, v in enumerate(curve)]); write(DATA / "time_per_run.csv", [{"run": i + 1, "up": float(p), "down": float(q)} for i, (p, q) in enumerate(zip(up, down))])

    # 図1：そろうまでと、止めた後
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True); w = int(10 / STEP); s = np.arange(w + 1) * STEP; m = out["main"]
    axes[0].plot(s, curve[:w + 1], color=BLUE, lw=2.2); axes[1].plot(s, curve[AT:AT + w + 1], color=BLUE, lw=2.2); axes[1].axvspan(0, 10, color=LIGHT, alpha=.35, lw=0)
    for ax, b, tx in ((axes[0], m["up"], "落ち着いた値の9割に届くまで\n平均"), (axes[1], m["down"], "止めた瞬間の半分に落ちるまで\n平均")):
        ax.axvline(b[0], color=INK, ls=":", lw=1.2); ax.text(b[0] + .25, .56 if ax is axes[1] else .3, f"{tx}{t(b[0], 2)}秒", fontsize=10); ax.set_xlim(0, 10); ax.set_ylim(0, 1)
    axes[0].set_xlabel("光り始めてからの秒数"); axes[1].set_xlabel("止めてからの秒数"); axes[0].set_ylabel("そろい具合（1,000回の平均）"); axes[0].set_title("合わせている間（強さ2）"); axes[1].set_title("仕組みを止めた後")
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=2.2, label="全部が見える100個"), Patch(color=LIGHT, alpha=.5, label="仕組みを止めた後の時間"), Line2D([], [], color=INK, ls=":", lw=1.2, label="1回ごとの時間の平均")], frameon=False, ncol=3, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.07)); fig.tight_layout(); save(fig, "a3416_up_and_down.png", SRC, y=-.08)

    # 図2：強さとばらつきで、2つの時間
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
    for ax, rs, lab, xl in ((axes[0], out["by_strength"], [f"{r['strength']:g}" for r in out["by_strength"]], "合わせる強さ（速さのばらつき0.5）"), (axes[1], out["by_spread"], ["0.1", "0.25", "0.3", "0.5", "1"], "速さのばらつき（強さ2）")):
        for i, r in enumerate(rs):
            for d, k, st in ((-.2, "up", dict(color=BLUE, edgecolor=BLUE)), (.2, "down", dict(color="white", edgecolor=BLUE))): ax.bar(i + d, r[k][0], width=.38, lw=1.4, **st); whisk(ax, i + d, r[k]); ax.text(i + d, r[k][2] + .2, t(r[k][0], 2 if r[k][0] < 9.995 else 1), ha="center", fontsize=8.5)
        ax.set_xticks(range(len(rs))); ax.set_xticklabels(lab); ax.set_xlabel(xl)
    axes[0].set_ylabel("秒"); axes[0].set_title("強くすると、そろう時間が縮む"); axes[1].set_title("ばらつきが大きいほど、早く落ちる"); axes[1].set_ylim(0, 1.12 * max(max(r["up"][2], r["down"][2]) for r in out["by_strength"] + out["by_spread"]))
    fig.legend(handles=[Patch(color=BLUE, label="そろうまで"), Patch(fc="white", ec=BLUE, lw=1.4, label="半分に落ちるまで"), Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.07)); fig.tight_layout(); save(fig, "a3416_two_times.png", SRC, y=-.08)

    # 図3：比
    fig, ax = plt.subplots(figsize=(8, 4.4)); rs = out["by_strength"]
    for i, r in enumerate(rs): ax.bar(i, r["times"][0], color="white", edgecolor=INK, lw=1.3, width=.6); whisk(ax, i, r["times"]); ax.text(i, r["times"][2] + .04, t(r["times"][0], 2), ha="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.5), zorder=6)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xticks(range(len(rs))); ax.set_xticklabels([f"{r['strength']:g}" for r in rs]); ax.set_ylim(0, 2.3); ax.set_xlabel("合わせる強さ（目もりの間は等しくない）"); ax.set_ylabel("落ちるまでの時間÷そろうまでの時間"); ax.set_title("強くそろえておくほど、比は大きくなる")
    ax.legend(handles=[Line2D([], [], color=INK, ls=":", lw=1.2, label="1（2つの時間が同じ）"), Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, loc="upper left"); save(fig, "a3416_ratio_by_strength.png", SRC)


if __name__ == "__main__":
    main()
