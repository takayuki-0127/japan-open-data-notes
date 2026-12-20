"""2291 当たれば回数が残る決まりにすると、直る判定は1試合で何回増え、見直しの回数は何回増えるのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン＝90,000試合）で、
既定の決まり（1試合1チーム2回まで、q≥0.5 なら求める、当たっても外れても回数は1減る、見直す人1人）と、
当たれば回数が残る決まり（keep_on_success=True：覆ったら回数を減らさない）を同じ場で比べる。
数える量は1試合あたり（両チーム合わせて）の直った誤り・求めた数・正しい判定を覆した数。
確かめ：上限1回・3回でも同じ比べ、q の線0.7（上限2回）。
場面の乱数は使わない（場の乱数に決まりを当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, review, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2291
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。架空の球技のリーグ、共通の場の乱数 seed 2289、1,000シーズン＝90,000試合）"
MAXC = 20


def new_acc():
    return {"games": 0, "err": 0, "fixed": 0, "chal": 0, "over": 0, "bad": 0, "misread": 0,
            "team_chal_hist": np.zeros(MAXC + 1, np.int64)}


def tally(F, R, a):
    W, ch, ov = F["wrong"], R["chal"], R["over"]
    a["games"] += W.shape[0]
    a["err"] += int(W.sum()); a["fixed"] += int((ov & W).sum()); a["chal"] += int(ch.sum())
    a["over"] += int(ov.sum()); a["bad"] += int((ov & ~W).sum()); a["misread"] += int((ch & W & ~ov).sum())
    aih = F["against_is_home"]
    for m in ((ch & aih).sum(axis=1), (ch & ~aih).sum(axis=1)):
        a["team_chal_hist"] += np.bincount(np.minimum(m, MAXC), minlength=MAXC + 1)


def summary(a):
    n = a["games"]; h = a["team_chal_hist"]
    return {"games": n, "err": a["err"] / n, "fixed": a["fixed"] / n, "chal": a["chal"] / n, "over": a["over"] / n,
            "bad": a["bad"] / n, "misread": a["misread"] / n, "over_rate": a["over"] / a["chal"],
            "fixed_per_chal": a["fixed"] / a["chal"], "fixed_share_of_err": a["fixed"] / a["err"],
            "team_game_chal_mean": float((np.arange(MAXC + 1) * h).sum() / h.sum()),
            "team_game_chal_max": int(np.nonzero(h)[0].max()),
            "team_game_chal_ge3_share": float(h[3:].sum() / h.sum()),
            "team_game_chal_share": [float(x / h.sum()) for x in h],
            "team_game_chal_hist": [int(x) for x in h]}


def diff(b, k):
    return {"fixed": k["fixed"] - b["fixed"], "chal": k["chal"] - b["chal"], "bad": k["bad"] - b["bad"],
            "fixed_per_added_chal": (k["fixed"] - b["fixed"]) / (k["chal"] - b["chal"])}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    settings = [("limit2", dict(limit=2)), ("limit1", dict(limit=1)), ("limit3", dict(limit=3)),
                ("limit2_thr0.7", dict(limit=2, threshold=0.7))]
    accs = {(name, keep): new_acc() for name, _ in settings for keep in (False, True)}
    for F in iter_field():
        for name, kw in settings:
            for keep in (False, True):
                tally(F, review(F, keep_on_success=keep, **kw), accs[(name, keep)])
        print("chunk", int(F["season"][0]), round(time.time() - t0, 1))

    res = {}
    for name, kw in settings:
        b = summary(accs[(name, False)]); k = summary(accs[(name, True)])
        res[name] = {"setting": kw, "default": b, "keep_on_success": k, "diff": diff(b, k)}
    m = res["limit2"]
    out["main"] = {"unit": "1試合あたり（両チーム合わせて）。割合は数の合計÷数の合計",
                   "default_rule": "2回まで・q≥0.5・当たっても減る・見直す人1人",
                   "keep_rule": "2回まで・q≥0.5・覆ったら減らさない（外れたら1減る）・見直す人1人", **m}
    out["robust"] = {k: v for k, v in res.items() if k != "limit2"}
    print("main", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    cols = ["err", "fixed", "chal", "bad", "over_rate", "fixed_share_of_err", "team_game_chal_mean", "team_game_chal_max"]
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("setting,rule," + ",".join(cols) + ",diff_fixed,diff_chal,diff_bad\n")
        for name, _ in settings:
            for rk in ("default", "keep_on_success"):
                r = res[name][rk]; d = res[name]["diff"]
                f.write(f"{name},{rk}," + ",".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]) for c in cols)
                        + (f",{d['fixed']:.6f},{d['chal']:.6f},{d['bad']:.6f}" if rk == "keep_on_success" else ",,,") + "\n")
    with open(DATA / "team_game_challenges.csv", "w", encoding="utf-8") as f:
        f.write("challenges_per_team_game,team_games_default,team_games_keep_on_success\n")
        hb, hk = m["default"]["team_game_chal_hist"], m["keep_on_success"]["team_game_chal_hist"]
        for i in range(MAXC + 1):
            f.write(f"{i},{hb[i]},{hk[i]}\n")

    # ---- 図1：直った誤り・求めた数・正しい判定を覆した数 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    items = [("正しく直った誤り", "fixed"), ("見直しを求めた数", "chal"), ("正しい判定を覆した数", "bad")]
    x = np.arange(3); w = 0.38
    b = [m["default"][k] for _, k in items]; kk = [m["keep_on_success"][k] for _, k in items]
    ax.bar(x - w / 2, b, w, color=LIGHT, label="当たっても減る（既定）")
    ax.bar(x + w / 2, kk, w, color=BLUE, label="当たれば回数が残る")
    for i in range(3):
        ax.text(i - w / 2, b[i] + 0.08, f"{b[i]:.4f}", ha="center", fontsize=9)
        ax.text(i + w / 2, kk[i] + 0.08, f"{kk[i]:.4f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([a for a, _ in items])
    ax.set_ylim(0, 6.3); ax.set_ylabel("1試合あたりの回数（両チーム合わせて）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("当たれば回数が残る決まりにすると（2回まで・q≥0.5）")
    save(fig, f"a{NO}_compare.png", SRC)

    # ---- 図2：1チーム1試合で求めた数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    hb = np.array(m["default"]["team_game_chal_hist"]); hk = np.array(m["keep_on_success"]["team_game_chal_hist"])
    top = max(int(np.nonzero(hk)[0].max()), 2) + 1
    xi = np.arange(top)
    ax.bar(xi - w / 2, 100 * hb[:top] / hb.sum(), w, color=LIGHT, label="当たっても減る（既定）")
    ax.bar(xi + w / 2, 100 * hk[:top] / hk.sum(), w, color=BLUE, label="当たれば回数が残る")
    ax.set_xticks(xi); ax.set_xlabel("1チームが1試合で求めた回数"); ax.set_ylabel("チーム・試合の割合（%）")
    for i in range(top):
        both = hb[i] > 0 and 100 * hk[i] / hk.sum() >= 0.5
        if hb[i] > 0:
            ax.text(i - 0.06 if both else i - w / 2, 100 * hb[i] / hb.sum() + 1.2, f"{100 * hb[i] / hb.sum():.1f}", ha="right" if both else "center", fontsize=7.5)
        if 100 * hk[i] / hk.sum() >= 0.5:
            ax.text(i + 0.06 if both else i + w / 2, 100 * hk[i] / hk.sum() + 1.2, f"{100 * hk[i] / hk.sum():.1f}", ha="left" if both else "center", fontsize=7.5)
    ax.legend(frameon=False, fontsize=9); ax.set_ylim(0, 92)
    ax.set_title("当たれば回数が残ると、3回以上求める試合が出る")
    save(fig, f"a{NO}_team_game_challenges.png", SRC)

    # ---- 図3：上限・線を変えたときの増え ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    order = [("limit1", "1回まで"), ("limit2", "2回まで\n（主な比べ）"), ("limit3", "3回まで"), ("limit2_thr0.7", "2回まで\nq≥0.7")]
    df = [res[k]["diff"]["fixed"] for k, _ in order]; dc = [res[k]["diff"]["chal"] for k, _ in order]
    x = np.arange(len(order))
    ax.bar(x - w / 2, df, w, color=BLUE, label="直った誤りの増え")
    ax.bar(x + w / 2, dc, w, color=ORANGE, label="求めた数の増え")
    for i in range(len(order)):
        ax.text(i - w / 2, df[i] + 0.04, f"+{df[i]:.4f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, dc[i] + 0.04, f"+{dc[i]:.4f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in order])
    ax.set_ylim(0, max(dc) * 1.2); ax.set_ylabel("1試合あたりの増え（両チーム合わせて）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("当たれば回数が残る決まりの効き（上限と q の線を変える）")
    save(fig, f"a{NO}_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
