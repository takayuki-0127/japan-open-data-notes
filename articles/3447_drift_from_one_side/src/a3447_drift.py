"""3447 歩く向きを左右だけ30%と20%に片寄らせると、模様は粒の来る側へ、反対の側の何倍伸びるのか？（枝模様の育て方）

右へ30%・左へ20%・上下25%ずつ。粒は左から右へ流れるので「来る側」は左。場面の種3447で500個を育てる。
伸び＝真ん中からいちばん左（右）の粒までの横の距離。片寄りのない側は共通の場（場の種3441）。作り直しは 344101〜344105。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3447）"
REMAKES = (344101, 344102, 344103, 344104, 344105)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked(f):
    got = rounded(field_check(f))
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):.{nd}f}"


def cells(ax, x, y, **k):
    """粒をマス1つ分の四角で塗る"""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    ax.add_collection(PatchCollection([Rectangle((a - .5, b - .5), 1, 1) for a, b in zip(x, y)], **k)); ax.set_aspect("equal")


def reach(f, n=GRAINS):
    """来る側（左）・反対の側（右）・上への伸び（マス）"""
    x = f["x"][:, :n]; return -x.min(1), x.max(1), f["y"][:, :n].max(1)


def both(f, n=GRAINS):
    a, b, c = reach(f, n); return {"toward": mean_band(a), "away": mean_band(b), "up": mean_band(c), "times": ratio_band(a, b)}


def main():
    z = grow(); out = checked(z); out["no_drift"] = both(z); f = grow(3447, right=.3); out["main"] = both(f)
    a, b, _ = reach(f); out["per_sheet_toward_p10_50_90"] = [int(q_inv(a, q)) for q in (.1, .5, .9)]; out["per_sheet_away_p10_50_90"] = [int(q_inv(b, q)) for q in (.1, .5, .9)]
    out["sheets_away_0_or_1"] = int((b <= 1).sum()); out["again_per_sheet"] = float(f["again"].sum(1).mean()); out["again_per_sheet_no_drift"] = float(z["again"].sum(1).mean())
    out["by_grains"] = {str(n): both(f, n) for n in (125, 250, 500)}
    out["by_drift"] = {"25_25": out["no_drift"], **{k: both(grow(3447, right=r)) for k, r in (("26_24", .26), ("27.5_22.5", .275))}, "30_20": out["main"], "35_15": both(grow(3447, right=.35))}
    out["by_way"] = {"out_20": both(grow(3447, right=.3, out_add=20)), "stick_10": both(grow(3447, right=.3, stick=.1))}
    out["remake"] = {str(s): both(grow(s, right=.3)) for s in REMAKES}; r = [v["times"][0] for v in out["remake"].values()]; out["remake_range"] = [min(r), max(r)]
    dump(out, "a3447_main.json")
    rows = [("drift_" + k, v) for k, v in out["by_drift"].items()] + [("grains_" + k, v) for k, v in out["by_grains"].items()] + list(out["by_way"].items()) + [("remake_" + k, v) for k, v in out["remake"].items()]
    write(RES / "by_way.csv", [{"way": k, "toward": v["toward"][0], "away": v["away"][0], "up": v["up"][0], "times": v["times"][0], "times_low": v["times"][1], "times_high": v["times"][2]} for k, v in rows])
    write(DATA / "per_sheet.csv", [{"sheet": i + 1, "toward": int(a[i]), "away": int(b[i])} for i in range(SHEETS)])

    # 図1：1枚目どうし
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4)); lo = min(z["x"][0].min(), f["x"][0].min()) - 8; hi = max(z["x"][0].max(), f["x"][0].max()) + 3; m = max(np.abs(z["y"][0]).max(), np.abs(f["y"][0]).max()) + 3
    for p, g, c, w in ((ax[0], z, BLUE, "片寄りなし（左右とも25%）"), (ax[1], f, PURPLE, "右30%・左20%")):
        u, v, _ = reach(g); cells(p, g["x"][0], g["y"][0], facecolor=c, edgecolor="none"); cells(p, [0], [0], facecolor=INK, edgecolor="none"); p.axvline(0, color=INK, ls=":", lw=1)
        p.set(xlim=(lo, hi), ylim=(-m, m), xticks=[], yticks=[]); p.spines[:].set_color(GRAY); p.spines[:].set_visible(True); p.set_title(f"{w}\n左へ{u[0]}マス、右へ{v[0]}マス", fontsize=11.5)
    ax[1].annotate("", xy=(lo + 24, m - 6), xytext=(lo + 4, m - 6), arrowprops=dict(arrowstyle="->", color=INK, lw=1.6)); ax[1].text(lo + 4, m - 4.5, "粒は左から右へ流れる", fontsize=10)
    fig.legend(handles=[Patch(facecolor=BLUE, label="片寄りなし"), Patch(facecolor=PURPLE, label="片寄らせた"), Patch(facecolor=INK, label="始めの粒")], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.03))
    fig.suptitle("1枚目の模様（500個、同じ縮尺）", y=1.0); fig.tight_layout(); save(fig, "a3447_first_sheets.png", f"出典：作成者が置いた架空の場（乱数の種 3441 と 3447）。くっつく割合100%、上下左右の隣、1点から。片寄らせた200枚の平均は、左へ{t(out['main']['toward'][0], 2)}マス、右へ{t(out['main']['away'][0], 2)}マス", y=-.04)

    def pair(p, i, r, c, nd=2):
        for d, k, o in ((-.19, "toward", dict(color=c)), (.19, "away", dict(color="white", edgecolor=c, lw=1.4))):
            q = r[k]; p.bar(i + d, q[0], width=.36, **o); p.vlines(i + d, q[1], q[2], color=INK, lw=1.3); p.text(i + d, q[2] + .8, t(q[0]), ha="center", fontsize=9.5)

    # 図2：片寄りの強さ
    side = [Patch(facecolor=PURPLE, label="来る側（左）"), Patch(facecolor="white", edgecolor=PURPLE, label="反対の側（右）"), Patch(facecolor=BLUE, label="片寄りなしの左"), Patch(facecolor="white", edgecolor=BLUE, label="片寄りなしの右")]
    fig, ax = plt.subplots(figsize=(9.8, 5)); D = out["by_drift"]
    for i, (k, r) in enumerate(D.items()): pair(ax, i, r, BLUE if i == 0 else PURPLE)
    ax.set_xticks(range(5), [f"右{k.split('_')[0]}%・左{k.split('_')[1]}%\n{t(r['times'][0], 2)}倍" for k, r in D.items()]); ax.set(ylim=(0, 72), ylabel="真ん中からの横の伸び（マス）"); ax.legend(handles=side, frameon=False, ncol=2, loc="upper left")
    ax.set_title("片寄りを強めると、来る側が伸びるだけでなく反対の側が縮む"); save(fig, "a3447_by_drift.png", "出典：作成者が置いた架空の場（乱数の種 3447。片寄りなしは 3441）。500個、粒を出す円は半径＋5。棒の先の細い線は95%の幅")

    # 図3：粒の数と、粒を出す円
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.9), sharey=True, gridspec_kw={"width_ratios": (3, 2)})
    A = [(f"{n}個", out["by_grains"][n]) for n in ("125", "250", "500")]; B = [("半径＋5（主）", out["main"]), ("半径＋20", out["by_way"]["out_20"])]
    for p, L, tl in ((ax[0], A, "粒の数を変える（出す円は半径＋5）"), (ax[1], B, "粒を出す円を変える（500個）")):
        for i, (w, r) in enumerate(L): pair(p, i, r, PURPLE)
        p.set_xticks(range(len(L)), [f"{w}\n{t(r['times'][0], 2)}倍" for w, r in L]); p.set_title(tl, fontsize=11.5); p.set_ylim(0, 60)
    ax[0].set_ylabel("真ん中からの横の伸び（マス）"); ax[0].legend(handles=side[:2], frameon=False, loc="upper left"); fig.suptitle("同じ右30%・左20%でも、粒の数と出す円で倍率は変わる", fontsize=13); fig.tight_layout(); save(fig, "a3447_grains_and_circle.png", SRC + "。棒の先の細い線は95%の幅")


if __name__ == "__main__":
    main()
