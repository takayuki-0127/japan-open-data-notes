"""3132 2枚の版に15度の角度の差を付けると、版のずれで塗られる面積が振れる幅は、何ポイントから何ポイントに縮むのか（網点の重なり）

2枚目の版だけを縦横144通りにずらし、塗られる面積のいちばん多い所といちばん少ない所の差を数える。
角度・測る広さ・濃さを変えた場合と、1枚だけをずらした場合（数え方の振れ）も並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import (radius_for, stripe_gap, plate, shifts, make_phase, mean_band, round_half_up, field_check, rounded, save,
                    _grid, FIELD_EXPECTED, SIZE, GAP, SHIFT_RUNS, STEPS, RES, DATA, BLUE, ORANGE, GRAY, INK)

TURNS = (0, 1, 2, 3, 5, 10, 15, 20, 30, 45)
SIZES = (60, 120, 240, 360, 600)
REMAKE = (312901, 312902, 312903, 312904, 312905)      # 場を作り直すときの種
SRC = "出典：作成者が置いた架空の場（乱数の種 3129）。"


def f4(x, nd=4):
    """図や表の数字（四捨五入。後ろの0は書かない）"""
    return f"{round_half_up(x, nd):g}" if abs(x) < 1000 else str(round_half_up(x, nd))


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def tidy(o):
    """json に書く前に、小数を四捨五入で6桁にそろえる"""
    if isinstance(o, dict): return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tidy(v) for v in o]
    return round_half_up(float(o), 6) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o


def write_csv(path, rows):
    """行の並びを csv に書く。［平均, 下, 上］は3列に広げる"""
    flat = []
    for r in rows:
        q = {}
        for k, v in tidy(r).items():
            q.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]} if isinstance(v, list) else {k: "" if v is None else v})
        flat.append(q)
    ks = list(flat[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for q in flat: h.write(",".join(str(q[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def write_json(name, out):
    fc = out["field_check"]; o = tidy({k: v for k, v in out.items() if k != "field_check"})
    with open(RES / name, "w", encoding="utf-8") as h: json.dump({"field_check": fc, **o}, h, ensure_ascii=False, indent=1)


def shifted(a, turn, base, r, gap=GAP, size=SIZE):
    """a（塗られた画素か）に、base からずれの144通りだけ動かした版を重ねたときの塗られる面積［144］。a が塗っていない画素だけを調べる（plate と同じ判定）"""
    u0, v0 = (z[~a] for z in _grid(turn, (0, 0), gap, size)); done = np.count_nonzero(a); lim = np.float32((r / gap) ** 2); out = np.empty(STEPS ** 2)
    for i, s in enumerate(shifts()):
        u, v = u0 - np.float32(base[0] + s[0]), v0 - np.float32(base[1] + s[1]); u -= np.rint(u); v -= np.rint(v); u *= u; v *= v; u += v
        out[i] = 100.0 * (done + np.count_nonzero(u <= lim)) / a.size
    return out


def swing_of(P, turn, r=None, size=SIZE, runs=SHIFT_RUNS, gap=GAP):
    """2枚目の版だけを144通りずらしたときの塗られる面積［組×144］。角度の差が0度のときは、ぴったり重なった所から始める"""
    r = radius_for() if r is None else r
    return np.array([shifted(plate(0, P[k, 0], r, gap, size), turn, P[k, 0] if turn == 0 else P[k, 1], r, gap, size) for k in range(runs)])


def swing_one(P, runs=SHIFT_RUNS, fine=1):
    """1枚だけを144通りずらしたときの塗られる面積［組×144］。fine は画素を縦横に何分の1にするか"""
    r = radius_for() * fine; n = SIZE * fine; return np.array([shifted(np.zeros((n, n), bool), 0, P[k, 0], r, GAP * fine, n) for k in range(runs)])


def sw(U): return band(np.ptp(U, 1))


def main():
    P = make_phase(); out = {"field_check": check_field()}; U = {t: swing_of(P, t, runs=SHIFT_RUNS if t in (0, 15) else 5) for t in TURNS}
    turns = [{"turn": t, "sets": len(U[t]), "swing": sw(U[t]), "low": band(U[t].min(1)), "high": band(U[t].max(1)), "mean": band(U[t].mean(1)), "stripe_gap_formula": float(stripe_gap(t)) if t else None} for t in TURNS]
    one = swing_one(P)
    fine = {"pixel": "half", "sets": 5, "one_plate": sw(swing_one(P, 5, 2)), "turn15": sw(swing_of(P, 15, radius_for() * 2, SIZE * 2, 5, GAP * 2)), "same_sets_one_plate": sw(one[:5]), "same_sets_turn15": sw(U[15][:5])}
    sizes = [{"size": s, "sets": SHIFT_RUNS, "swing0": sw(U[0] if s == SIZE else swing_of(P, 0, size=s)), "swing15": sw(U[15] if s == SIZE else swing_of(P, 15, size=s))} for s in SIZES]
    dens = [{"density": c, "sets": 5 if c != 40 else SHIFT_RUNS, "swing0": sw(U[0] if c == 40 else swing_of(P, 0, radius_for(c), runs=5)), "swing15": sw(U[15] if c == 40 else swing_of(P, 15, radius_for(c), runs=5))} for c in (20, 40, 70)]
    remake = []
    for s in REMAKE: q = make_phase(s); remake.append({"seed": s, "swing0": sw(swing_of(q, 0)), "swing15": sw(swing_of(q, 15))})
    out.update(main={"swing0": turns[0]["swing"], "swing15": sw(U[15]), "mean0": band(U[0].mean(1)), "mean15": band(U[15].mean(1)), "low15": band(U[15].min(1)), "high15": band(U[15].max(1)), "one_plate_swing": sw(one)}, fine_pixel=fine, by_turn=turns, by_size=sizes, by_density=dens, remake=remake)
    write_json("a3132_main.json", out); write_csv(RES / "by_turn.csv", turns); write_csv(RES / "by_size.csv", sizes); write_csv(RES / "by_density.csv", dens); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "runs_swing.csv", [{"run": k + 1, "swing_turn0": float(np.ptp(U[0][k])), "swing_turn15": float(np.ptp(U[15][k])), "swing_one_plate": float(np.ptp(one[k]))} for k in range(SHIFT_RUNS)])

    # ---- 図1：0度と15度の144通り ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); x = np.arange(1, 145)
    for t, ls, mk, s in ((0, "--", "o", "角度の差0度"), (15, "-", "s", "角度の差15度")): ax.plot(x, np.sort(U[t], 1).mean(0), color=ORANGE, ls=ls, marker=mk, ms=4, mfc="white" if t == 0 else ORANGE, markevery=6, lw=1.6, label=s)
    ax.set_xlim(0, 146); ax.set_xticks([1, 36, 72, 108, 144]); ax.set_ylim(0, 90); ax.set_xlabel("ずれの144通り（塗られる面積の少ない順）"); ax.set_ylabel("2枚で塗られる面積（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("0度ではずれで40%から80%近くまで動き、15度ではほぼ動かない")
    save(fig, "a3132_sorted_shifts.png", SRC + "濃さ40%の2枚、600画素四方で20組の平均（組ごとに少ない順に並べた）")

    # ---- 図2：角度ごとの振れ ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, T, top, s in ((axes[0], TURNS[:4], 46, "0〜3度"), (axes[1], TURNS[4:], .24, "5〜45度（縦の目盛りを拡大）")):
        q = [r for r in turns if r["turn"] in T]; y = np.array([r["swing"] for r in q]); x = np.arange(len(q)); ax.bar(x, y[:, 0], .6, color=ORANGE, yerr=np.maximum([y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], 0), ecolor=INK, error_kw={"elinewidth": 1}, label="2枚を重ねた値")
        for a, v in zip(x, y): ax.text(a, v[2] + top * .015, f4(v[0], 2 if top > 1 else 4), ha="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{t}度" for t in T]); ax.set_ylim(0, top); ax.set_xlabel("2枚の角度の差"); ax.set_title(s, fontsize=12)
    axes[1].axhline(out["main"]["one_plate_swing"][0], color=BLUE, lw=1.8, ls="--", label="1枚だけをずらした値（数え方の振れ）"); axes[1].legend(frameon=False, fontsize=9, loc="upper right"); axes[0].set_ylabel("ずれの振れ（ポイント）"); fig.tight_layout()
    save(fig, "a3132_swing_by_turn.png", SRC + "左右で縦の目盛りが違う。0度と15度は20組、ほかは5組。細い線は平均の幅")

    # ---- 図3：測る広さ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); y = np.array([r["swing15"] for r in sizes]); x = np.arange(len(SIZES)); ax.bar(x, y[:, 0], .58, color=ORANGE, yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], ecolor=INK, error_kw={"elinewidth": 1}, label="角度の差15度の2枚")
    for a, v in zip(x, y): ax.text(a, v[2] + .08, f"{round_half_up(v[0], 2):.2f}" if v[0] > .1 else "ほぼ0", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{s}画素四方" for s in SIZES]); ax.set_ylim(0, 6); ax.set_xlabel("塗られる面積を測る広さ"); ax.set_ylabel("ずれの振れ（ポイント）"); ax.set_title("15度の差でも、狭い所で測ると塗られる面積はずれで動く"); ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a3132_swing_by_size.png", SRC + "濃さ40%の2枚、20組の平均。細い線は平均の幅")

    # ---- 図4：塗った画素の見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.8)); w = slice(240, 360); a = plate(0, P[0, 0])
    for ax, b, s in zip(axes, (plate(0, P[0, 0] + .25), plate(15, P[0, 1])), ("角度の差0度（縦横に4分の1ずれ）", "角度の差15度")):
        ax.imshow((a.astype(int) + b)[w, w], cmap=ListedColormap(["white", ORANGE, INK]), vmin=0, vmax=2, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(s, fontsize=11.5)
        for z in ax.spines.values(): z.set_visible(True); z.set_color(GRAY)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=INK)], labels=["どちらか1枚で塗られた所", "重なった所"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, .01), fontsize=10)
    fig.subplots_adjust(left=.01, right=.99, top=.9, wspace=.06, bottom=.12); save(fig, "a3132_sample.png", SRC + "画像の真ん中の120画素四方。1組目の版")


if __name__ == "__main__":
    main()
