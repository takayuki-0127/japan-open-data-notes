"""2496 相手の少し先を狙う決まりにすると、相手の方を向く決まりより、追いつく時間は何%縮むのか？（追いかける敵）

企画142の共通の場（場の種2493）の逃げ道1,000通りで、相手の少し先を狙う決まり（rule="lead"：
印の今の位置＋今の速さの向き×1秒＝今の向きと速さのまま1秒進んだ位置を狙う）と、相手の方を向く決まり
（rule="pure"）の追いつく時刻を比べる。速さ1.5、曲がり放題、毎刻み、距離1で追いつく、打ち切り200秒。
確かめ：0.5秒先・2秒先、形ごと、基本の置き方。場面の乱数は使わない（共通の場の逃げ道をそのまま使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, one_path, chase, prey, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, KINDS)

SRC = "出典：作成者が置いた架空のデータ（記事2496）。企画142の共通の場（乱数 seed 2493）"
LEADS = [0.5, 1.0, 2.0]


def compare(Tb, Tl, kind):
    """相手の方を向く決まり Tb と少し先を狙う決まり Tl の比べ（両方で追いついた道だけ）"""
    ok = ~np.isnan(Tb) & ~np.isnan(Tl)
    b, l, kd = Tb[ok], Tl[ok], kind[ok]
    r = l / b
    o = {"n_both": int(ok.sum()), "not_caught_lead": int(np.isnan(Tl).sum()),
         "not_caught_lead_by_kind": [int(np.isnan(Tl[kind == k]).sum()) for k in range(3)],
         "mean_pure": float(b.mean()), "mean_lead": float(l.mean()),
         "pct_change_of_means": 100 * float(l.mean() / b.mean() - 1), "pct_change_mean_of_ratio": 100 * float(np.mean(r - 1)),
         "ratio_q10": float(q_inv(r, 0.1)), "ratio_q50": float(q_inv(r, 0.5)), "ratio_q90": float(q_inv(r, 0.9)),
         "share_lead_shorter": float(np.mean(l < b)), "share_equal": float(np.mean(l == b)),
         "share_lead_longer": float(np.mean(l > b)), "by_kind": []}
    for k in range(3):
        m = kd == k
        o["by_kind"].append({"kind": KINDS[k], "n_both": int(m.sum()), "mean_pure": float(b[m].mean()),
                             "mean_lead": float(l[m].mean()), "pct_change_of_means": 100 * float(l[m].mean() / b[m].mean() - 1),
                             "pct_change_mean_of_ratio": 100 * float(np.mean(r[m] - 1)),
                             "share_lead_shorter": float(np.mean(l[m] < b[m])), "share_lead_longer": float(np.mean(l[m] > b[m]))})
    return o


def trace(P, rule="pure", lead=1.0, v=1.5, dt=0.01, catch_r=1.0, t_max=200.0):
    """1本の道で chase() と同じ順に進め、敵と印の位置をためる（曲がり放題・毎刻み・敵1体。図のため）"""
    cx, cy = 0.0, 0.0
    ex, ey, qx, qy = [cx], [cy], [float(P["x0"][0])], [float(P["y0"][0])]
    for i in range(int(round(t_max / dt))):
        t = i * dt
        px, py, pvx, pvy = [float(a[0]) for a in prey(P, t)]
        ax, ay = (px, py) if rule == "pure" else (px + pvx * lead, py + pvy * lead)
        hd = np.arctan2(ay - cy, ax - cx)
        cx += v * dt * np.cos(hd); cy += v * dt * np.sin(hd)
        nx, ny = [float(a[0]) for a in prey(P, t + dt)[:2]]
        ex.append(cx); ey.append(cy); qx.append(nx); qy.append(ny)
        if np.hypot(nx - cx, ny - cy) <= catch_r:
            return np.array(ex), np.array(ey), np.array(qx), np.array(qy), (i + 1) * dt
    return np.array(ex), np.array(ey), np.array(qx), np.array(qy), np.nan


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    P = make_field()
    Tb = chase(P)["T"]
    TL, DE = {}, {}
    for ld in LEADS:
        rr = chase(P, rule="lead", lead=ld)
        TL[ld], DE[ld] = rr["T"], rr["dist_end"]
        print("lead", ld, round(time.time() - t0, 1))
    out["main"] = dict(lead_sec=1.0, **compare(Tb, TL[1.0], P["kind"]))
    out["by_lead"] = [dict(lead_sec=ld, **compare(Tb, TL[ld], P["kind"])) for ld in LEADS]
    for o, ld in zip(out["by_lead"], LEADS):
        nc = np.isnan(TL[ld])
        if nc.any():   # 追いつかない道の、打ち切り（200秒）のときの敵と印の距離
            o["dist_end_not_caught"] = {"min": float(DE[ld][nc].min()), "q50": float(q_inv(DE[ld][nc], 0.5)),
                                        "max": float(DE[ld][nc].max())}

    # ---- 基本の置き方 ----
    B = one_path()
    bp = float(chase(B)["T"][0])
    basic = [{"lead_sec": ld, "T_pure": bp, "T_lead": float(chase(B, rule="lead", lead=ld)["T"][0])} for ld in LEADS]
    for b in basic:
        b["pct_change"] = 100 * (b["T_lead"] / b["T_pure"] - 1)
    out["basic"] = basic
    print("basic", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2496_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = []
    for o in out["by_lead"]:
        rows.append({"lead_sec": o["lead_sec"], "kind": "全体", "n_both": o["n_both"], "not_caught_lead": o["not_caught_lead"],
                     "mean_pure": o["mean_pure"], "mean_lead": o["mean_lead"], "pct_change_of_means": o["pct_change_of_means"],
                     "pct_change_mean_of_ratio": o["pct_change_mean_of_ratio"], "share_lead_shorter": o["share_lead_shorter"],
                     "share_lead_longer": o["share_lead_longer"]})
        for k, kk in enumerate(o["by_kind"]):
            rows.append({"lead_sec": o["lead_sec"], "kind": kk["kind"], "n_both": kk["n_both"],
                         "not_caught_lead": o["not_caught_lead_by_kind"][k], "mean_pure": kk["mean_pure"],
                         "mean_lead": kk["mean_lead"], "pct_change_of_means": kk["pct_change_of_means"],
                         "pct_change_mean_of_ratio": kk["pct_change_mean_of_ratio"],
                         "share_lead_shorter": kk["share_lead_shorter"], "share_lead_longer": kk["share_lead_longer"]})
    with open(RES / "by_lead_kind.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "field_paths_T.csv", "w", encoding="utf-8") as f:
        f.write("path,kind,D,T_pure,T_lead05,T_lead1,T_lead2\n")
        for i in range(len(Tb)):
            f.write(f"{i + 1},{int(P['kind'][i])},{P['D'][i]:.6f},{Tb[i]:.2f},{TL[0.5][i]:.2f},{TL[1.0][i]:.2f},{TL[2.0][i]:.2f}\n")

    # ---- 図1：何%縮むか（狙う先の秒数・形ごと） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    groups = ["全体"] + list(KINDS)
    x = np.arange(len(groups)); w = 0.26
    for j, (o, c) in enumerate(zip(out["by_lead"], [LIGHT, BLUE, ORANGE])):
        vals = [-o["pct_change_of_means"]] + [-kk["pct_change_of_means"] for kk in o["by_kind"]]
        lab = f"{o['lead_sec']:g}秒先" + (f"（追いつかない道{o['not_caught_lead']}本を除く）" if o["not_caught_lead"] else "")
        bars = ax.bar(x + (j - 1) * w, vals, width=w, color=c, label=lab)
        for xi, vv in zip(x + (j - 1) * w, vals):
            ax.text(xi, vv + (0.08 if vv >= 0 else -0.08), f"{round_half_up(vv, 2):.2f}", ha="center",
                    va="bottom" if vv >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{g}" for g in groups])
    ax.set_ylabel("何%縮むか（平均どうし、負は延びる）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    lo = min([-o["pct_change_of_means"] for o in out["by_lead"]] +
             [-kk["pct_change_of_means"] for o in out["by_lead"] for kk in o["by_kind"]])
    ax.set_ylim(min(0, lo) - 0.8, max(-kk["pct_change_of_means"] for o in out["by_lead"] for kk in o["by_kind"]) * 1.35)
    ax.set_title(f"1秒先を狙うと、1,000通りの平均で{round_half_up(-out['main']['pct_change_of_means'], 2):.2f}% 縮む")
    save(fig, "a2496_pct_by_kind.png", SRC + "。両方の決まりで追いついた道だけの平均どうし")

    # ---- 図2：道ごとの比（1秒先÷相手の方を向く） ----
    r1 = TL[1.0] / Tb
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    bins = np.arange(np.floor(np.nanmin(r1) * 50) / 50 - 0.005, np.nanmax(r1) + 0.02, 0.01)
    for k, c in zip(range(3), [BLUE, ORANGE, GREEN]):
        ax.hist(r1[P["kind"] == k], bins=bins, color=c, histtype="step", lw=1.6, label=f"{KINDS[k]}（{int((P['kind'] == k).sum())}本）")
    ax.axvline(1.0, color=GRAY, lw=1)
    ax.set_xlabel("道ごとの比（1秒先を狙う決まりの時刻÷相手の方を向く決まりの時刻）"); ax.set_ylabel("道の数（1,000通りのうち）")
    ax.legend(frameon=False, fontsize=9)
    sh, lg = out["main"]["share_lead_shorter"], out["main"]["share_lead_longer"]
    ax.set_title(f"縮む道が{round_half_up(100 * sh, 1):.1f}%、延びる道が{round_half_up(100 * lg, 1):.1f}%")
    save(fig, "a2496_field_ratio.png", SRC + "。1より左が縮んだ道")

    # ---- 図3：基本の置き方の道すじ ----
    ex1, ey1, qx1, qy1, T1 = trace(B, "pure")
    ex2, ey2, qx2, qy2, T2 = trace(B, "lead", 1.0)
    assert abs(T1 - bp) < 1e-9 and abs(T2 - basic[1]["T_lead"]) < 1e-9
    with open(DATA / "basic_tracks.csv", "w", encoding="utf-8") as f:
        f.write("rule,t,enemy_x,enemy_y,prey_x,prey_y\n")
        for name, ex, ey, qx, qy in [("pure", ex1, ey1, qx1, qy1), ("lead1", ex2, ey2, qx2, qy2)]:
            for j in range(0, len(ex), 10):
                f.write(f"{name},{j * 0.01:.2f},{ex[j]:.6f},{ey[j]:.6f},{qx[j]:.6f},{qy[j]:.6f}\n")
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.plot(qx1, qy1, color=GRAY, lw=2.5, label="印の道（まっすぐ、速さ1）")
    ax.plot(ex1, ey1, color=BLUE, lw=2, label=f"相手の方を向く決まり：{round_half_up(T1, 2):.2f}秒")
    ax.plot(ex2, ey2, color=ORANGE, lw=2, ls="--", label=f"1秒先を狙う決まり：{round_half_up(T2, 2):.2f}秒")
    for exx, eyy, qxx, qyy, c in [(ex1, ey1, qx1, qy1, BLUE), (ex2, ey2, qx2, qy2, ORANGE)]:
        ax.plot([exx[-1]], [eyy[-1]], "o", color=c, ms=6); ax.plot([qxx[-1]], [qyy[-1]], "o", color=GRAY, ms=6)
    ax.plot([0], [0], "s", color=INK, ms=6); ax.text(0.3, -0.7, "敵の出発（原点）", fontsize=9)
    ax.text(10.3, -0.7, "印の出発 (10, 0)", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-1, 13); ax.set_ylim(-1.5, 12.5)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("基本の置き方（速さの比1.5、距離1で追いつく）")
    save(fig, "a2496_tracks.png", SRC + "。点は追いついた時刻の位置")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
