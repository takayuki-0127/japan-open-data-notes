"""3331 でたらめに付けた24枚に、0.5刻みのおもりを24か所のどれか1か所へ足して直すと、かたよりはどこまで下がり、おもりの刻みを1にすると何倍残るのか？（羽根の並べ順）

共通の場（場の種3321）を使う。足す場所と重さを全部試し、いちばん小さくなる1つを選ぶ。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の羽根（乱数の種 3321）"
REMAKES = (332101, 332102, 332103, 332104, 332105)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def ends(v): return [float(x) for x in np.quantile(v, (.1, .5, .9))]


def bars(ax, x, bands, **k):
    """平均の棒と、幅の細い線"""
    v = np.array(bands); b = ax.bar(x, v[:, 0], **k); ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.2); return b


def label(ax, x, y, t, **k): ax.text(x, y, t, ha="center", va="bottom", fontsize=k.pop("fontsize", 9), **k)


def add_weight(P, step, spots=None):
    """おもり（step の整数倍。0もよい）を1か所に足したときの、いちばん小さいかたより。step=0 は好きな重さ。
    1か所ごとに、足す重さはかたよりを打ち消す向きの大きさにいちばん近い刻みがいちばん良いので、それだけを調べる"""
    n = P.shape[1]; R = P @ seats(n); best = np.abs(R)
    for x in seats(spots or n):
        want = np.maximum(-(R * np.conj(x)).real, 0); use = want if step == 0 else np.floor(want / step + .5) * step
        best = np.minimum(best, np.abs(R + use * x))
    return best


def halves(P, spots=None):
    a, b = add_weight(P, .5, spots), add_weight(P, 1., spots); return {"before": mean_band(offset(P)), "step_0.5": mean_band(a), "step_1": mean_band(b), "times": ratio_band(b, a)}


def any_formula(spots=BLADES):
    """好きな重さを足せるときの残りの平均（でたらめな並び）：前の大きさ×（1−cos）÷角度。角度は隣の場所との間の半分"""
    x = math.pi / spots; return mixed_formula() * (1 - math.cos(x)) / x


def main():
    out = checked(); A = make_blades()[:, :BLADES]; s = offset(A); T = {k: add_weight(A, k) for k in (0, .1, .25, .5, 1., 2., 3.)}; a, b = T[.5], T[1.]; B = alike_groups(A); t = offset(B)
    out["main"] = {**halves(A), "before_over_step_0.5": ratio_band(s, a), "before_over_step_1": ratio_band(s, b), "any_formula": any_formula(), "step_0.5_10_50_90": ends(a), "step_1_10_50_90": ends(b),
                   "same_left_pct": mean_band(100. * (np.abs(b - a) < 1e-12)), "step_1_smaller_sets": int((b < a - 1e-12).sum())}
    out["by_step"] = {str(k): {"left": mean_band(v), "over_step_0.5": ratio_band(v, a)} for k, v in T.items()}
    out["by_spots"] = {str(n): {**halves(A, n), "any": mean_band(add_weight(A, 0, n)), "any_formula": any_formula(n)} for n in (6, 12, 24, 48, 96)}
    out["alike"] = {**halves(B), "no_weight_pct_step_0.5": mean_band(100. * (add_weight(B, .5) >= t - 1e-12)), "no_weight_pct_step_1": mean_band(100. * (add_weight(B, 1.) >= t - 1e-12))}
    out["mixed_no_weight_pct_step_1"] = mean_band(100. * (b >= s - 1e-12))
    out["by_spread"] = {str(d): halves(MEAN + (A - MEAN) * d) for d in (.5, 2.)}
    out["by_shape"] = {k: halves(make_blades(shape=k)[:, :BLADES]) for k in ("flat", "tail")}
    out["remake"] = []
    for z in REMAKES:
        C = make_blades(z)[:, :BLADES]; out["remake"].append({"seed": z, **halves(C), "spots_6": halves(C, 6), "spots_96": halves(C, 96), "alike": halves(alike_groups(C, 2, z))})
    dump(out, "a3331_main.json")
    row = lambda nm, k, v: {"changed": nm, "value": k, "before": v["before"][0], "step_0.5": v["step_0.5"][0], "step_1": v["step_1"][0], "times": v["times"][0], "low": v["times"][1], "high": v["times"][2]}
    write(RES / "sweeps.csv", [row(nm, k, v) for nm, key in (("足せる場所の数", "by_spots"), ("羽根の散らばり", "by_spread"), ("重さの形", "by_shape")) for k, v in out[key].items()] + [row("並び", "似た2枚を向かい合わせ", out["alike"])])
    write(DATA / "by_step.csv", [{"step": float(k), "left": v["left"][0], "low": v["left"][1], "high": v["left"][2]} for k, v in out["by_step"].items()])

    K = dict(color=LIGHT, edgecolor=INK, linewidth=.8)
    # 図1：刻み
    z = out["by_step"]; x = np.arange(len(z)); fig, ax = plt.subplots(figsize=(8.2, 4.4)); bars(ax, x, [v["left"] for v in z.values()], width=.62, label="おもりを1か所に足した後（数えた値）", **K)
    ax.axhline(any_formula(), color=GRAY, lw=1.6, label="好きな重さを足せるときの残り（式）"); f = {"0": "好きな重さ"}
    for i, v in enumerate(z.values()): label(ax, i, v["left"][2] + .012, f"{v['left'][0]:.3f}", bbox=dict(fc="white", ec="none", pad=.4))
    ax.set_xticks(x, [f.get(k, k.removesuffix(".0")) for k in z]); ax.set(xlabel="おもりの刻み", ylabel="足した後のかたよりの平均", ylim=(0, 1.0)); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("刻みを0.5より細かくしても、この場では0.28ほどが残る"); save(fig, "a3331_by_step.png", SRC + f"。でたらめに付けた24枚（足す前の平均{s.mean():.2f}）、足せる場所24か所、20,000組の平均")

    # 図2：足せる場所
    z = out["by_spots"]; fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(5) * 2.6
    for d, k in ((0, "step_0.5"), (1, "step_1")):
        bars(ax, x + d, [v[k] for v in z.values()], width=.9, **K)
        for i, v in zip(x, z.values()): label(ax, i + d, v[k][2] + .015, f"{v[k][0]:.2f}")
    for i, v in zip(x, z.values()): label(ax, i + .5, v["step_1"][2] + .09, f"{v['times'][0]:.2f}倍", fontsize=10)
    ax.set_xticks(np.concatenate([[i, i + 1] for i in x]), ["0.5", "1"] * 5)
    for i, n in zip(x, z): ax.text(i + .5, -.13, f"{n}か所", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=11)
    ax.set_ylabel("足した後のかたよりの平均"); ax.set_ylim(0, 1.4); ax.set_xlabel("上の段：おもりの刻み　　下の段：足せる場所の数", labelpad=34); ax.set_title("足せる場所が少ないと、刻みを細かくしてもほとんど縮まない"); save(fig, "a3331_by_spots.png", SRC + "。でたらめに付けた24枚、20,000組の平均。「倍」は刻み1÷刻み0.5", y=-.09)

    # 図3：もとの並び
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, v, c, t in ((axs[0], out["main"], ORANGE, "でたらめな並びに足す"), (axs[1], out["alike"], BLUE, "似た2枚を向かい合わせた並びに足す")):
        bars(ax, [0], [v["before"]], width=.62, color=c); bars(ax, [1, 2], [v["step_0.5"], v["step_1"]], width=.62, **K); h = v["before"][0]
        for i, k in enumerate(("before", "step_0.5", "step_1")): label(ax, i, v[k][2] + h * .015, f"{v[k][0]:.2f}" + (f"\n（刻み0.5の{v['times'][0]:.2f}倍）" if i == 2 else ""))
        ax.set_xticks([0, 1, 2], ["足す前", "刻み0.5", "刻み1"]); ax.set_ylim(0, h * 1.15); ax.set_title(t, fontsize=11.5)
    axs[0].set_ylabel("かたよりの平均（左右で目盛りが違う）"); fig.suptitle("もとのかたよりが小さい並びほど、この場では刻みの差が大きく出る", fontsize=13, y=1.0); save(fig, "a3331_by_order.png", SRC + "。24枚、足せる場所24か所、20,000組の平均")


if __name__ == "__main__":
    main()
