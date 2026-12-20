"""2299 リーグ10チームの順位は、見直しのない場合と比べて何チーム入れかわるのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン）で、シーズンごとに、既定の見直しの決まり
（1試合1チーム2回まで・q≥0.5・当たっても回数は減る・見直す人1人）を当てた場合と見直しなし（scores(F)）の
勝ち点（勝ち3・引き分け1・負け0）と順位（勝ち点→得失点差→チーム番号の小さい順）を作り比べる。
本当の判定どおり（scores(F, F["wrong"])）の順位とも比べる。
確かめ：勝ち点を勝ち2・引き分け1にする、並んだときの決め方を変える（得失点差を使わずチーム番号／
得失点差の代わりに総得点）、回数3回、場の種 229901〜229905（200シーズン）。
この場面は場面の乱数を使わない（場面の種2299は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, scores, season_points, ranks, field_check, FIELD_EXPECTED, N_TEAMS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2299
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画125の共通の場（乱数 seed 2289、1,000シーズン）"


def table(F, sh, sa, win=3):
    """シーズン×チームの勝ち点（勝ち win・引き分け1・負け0）・得失点差・総得点"""
    ns = int(F["season"].max() - F["season"].min() + 1); s = F["season"] - F["season"].min()
    pts = np.zeros((ns, N_TEAMS)); gd = np.zeros((ns, N_TEAMS)); gf = np.zeros((ns, N_TEAMS))
    ph = np.where(sh > sa, win, np.where(sh == sa, 1, 0)); pa = np.where(sa > sh, win, np.where(sh == sa, 1, 0))
    np.add.at(pts, (s, F["home"]), ph); np.add.at(pts, (s, F["away"]), pa)
    np.add.at(gd, (s, F["home"]), sh - sa); np.add.at(gd, (s, F["away"]), sa - sh)
    np.add.at(gf, (s, F["home"]), sh); np.add.at(gf, (s, F["away"]), sa)
    return pts, gd, gf


def rank_by(pts, second=None):
    """順位：勝ち点の多い順、並べば second の多い順（None なら使わない）、それも並べばチーム番号の小さい順"""
    r = np.zeros(pts.shape, dtype=np.int64)
    for i in range(pts.shape[0]):
        keys = (np.arange(N_TEAMS),) + ((-second[i],) if second is not None else ()) + (-pts[i],)
        order = np.lexsort(keys)
        r[i, order] = np.arange(1, N_TEAMS + 1)
    return r


def compare(seed=common.FIELD_SEED, seasons=common.SEASONS, limit=2, win=3, tie="gd", detail=False):
    rows = {k: [] for k in ("changed", "first_changed", "abs_shift", "true_vs_none", "true_vs_with",
                            "first_none_true", "first_with_true")}
    team = {k: [] for k in ("d_pts", "rank_changed", "d_rank", "pts_none", "pts_with")}
    same_as_common = True
    for F in iter_field(seed=seed, seasons=seasons):
        R = review(F, limit=limit)
        r = {}
        for nm, ov in (("none", None), ("with", R["over"]), ("true", F["wrong"])):
            sh, sa = scores(F, ov)
            pts, gd, gf = table(F, sh, sa, win=win)
            second = {"gd": gd, "num": None, "gf": gf}[tie]
            r[nm] = rank_by(pts, second)
            if nm == "with" and win == 3 and tie == "gd":
                p2, g2 = season_points(F, sh, sa)
                same_as_common &= bool(np.array_equal(p2, pts) and np.array_equal(ranks(p2, g2), r[nm]))
            r[nm + "_pts"] = pts
        ch = r["none"] != r["with"]
        rows["changed"].append(ch.sum(axis=1))
        rows["first_changed"].append(np.argmin(r["none"], axis=1) != np.argmin(r["with"], axis=1))
        rows["abs_shift"].append(np.abs(r["none"] - r["with"]).sum(axis=1))
        rows["true_vs_none"].append((r["true"] != r["none"]).sum(axis=1))
        rows["true_vs_with"].append((r["true"] != r["with"]).sum(axis=1))
        rows["first_none_true"].append(np.argmin(r["none"], axis=1) == np.argmin(r["true"], axis=1))
        rows["first_with_true"].append(np.argmin(r["with"], axis=1) == np.argmin(r["true"], axis=1))
        team["d_pts"].append(r["with_pts"] - r["none_pts"])
        team["rank_changed"].append(ch)
        team["d_rank"].append(r["with"] - r["none"])
        team["pts_none"].append(r["none_pts"]); team["pts_with"].append(r["with_pts"])
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    team = {k: np.concatenate(v, axis=0) for k, v in team.items()}
    out = {"seasons": int(len(rows["changed"])),
           "changed_teams_per_season": float(rows["changed"].mean()),
           "first_changed_pct": float(100 * rows["first_changed"].mean()),
           "abs_rank_shift_per_season": float(rows["abs_shift"].mean()),
           "seasons_no_change_pct": float(100 * np.mean(rows["changed"] == 0)),
           "true_vs_none_teams": float(rows["true_vs_none"].mean()),
           "true_vs_with_teams": float(rows["true_vs_with"].mean()),
           "first_none_eq_true_pct": float(100 * rows["first_none_true"].mean()),
           "first_with_eq_true_pct": float(100 * rows["first_with_true"].mean())}
    if detail:
        out["hist_changed"] = [int(x) for x in np.bincount(rows["changed"], minlength=N_TEAMS + 1)]
        out["by_team"] = [{"team": k, "d_pts_mean": float(team["d_pts"][:, k].mean()),
                           "rank_changed_pct": float(100 * team["rank_changed"][:, k].mean()),
                           "d_rank_mean": float(team["d_rank"][:, k].mean()),
                           "pts_none_mean": float(team["pts_none"][:, k].mean()),
                           "pts_with_mean": float(team["pts_with"][:, k].mean())} for k in range(N_TEAMS)]
        out["table_matches_common_season_points_and_ranks"] = same_as_common
        return out, rows
    return out


def main():
    t0 = time.time()
    got = field_check()
    res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))
    m, rows = compare(detail=True)
    res["main"] = m
    print("main", round(time.time() - t0, 1))

    keys = ["changed_teams_per_season", "first_changed_pct", "true_vs_none_teams", "true_vs_with_teams"]
    rob = [dict(variant="既定（勝ち3・得失点差・2回まで、主な比べ）", seed=2289, seasons=1000, **{k: m[k] for k in keys})]
    for name, kw in [("勝ち点を勝ち2・引き分け1", dict(win=2)),
                     ("並んだら得失点差を使わずチーム番号", dict(tie="num")),
                     ("並んだら得失点差の代わりに総得点", dict(tie="gf")),
                     ("回数3回", dict(limit=3))]:
        o = compare(**kw)
        rob.append(dict(variant=name, seed=2289, seasons=1000, **{k: o[k] for k in keys}))
        print(name, round(time.time() - t0, 1))
    for k in range(1, 6):
        sd = NO * 100 + k
        o = compare(seed=sd, seasons=200)
        rob.append(dict(variant=f"場の種{sd}（200シーズン）", seed=sd, seasons=200, **{kk: o[kk] for kk in keys}))
        print(sd, round(time.time() - t0, 1))
    res["robust"] = rob
    sds = [r for r in rob if r["seasons"] == 200]
    res["robust_seed_range"] = {"changed_min": min(r["changed_teams_per_season"] for r in sds),
                                "changed_max": max(r["changed_teams_per_season"] for r in sds),
                                "first_min": min(r["first_changed_pct"] for r in sds),
                                "first_max": max(r["first_changed_pct"] for r in sds)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_team.csv", m["by_team"])
    with open(DATA / "season_rank_changes.csv", "w", encoding="utf-8") as f:
        f.write("season,changed_teams,first_changed,abs_rank_shift,true_vs_none,true_vs_with\n")
        for i in range(len(rows["changed"])):
            f.write(f"{i + 1},{int(rows['changed'][i])},{int(rows['first_changed'][i])},{int(rows['abs_shift'][i])},"
                    f"{int(rows['true_vs_none'][i])},{int(rows['true_vs_with'][i])}\n")

    # ---- 図1：順位が変わったチームの数の分布 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    h = m["hist_changed"]
    ax.bar(np.arange(len(h)), h, color=BLUE, width=0.6)
    for i, v in enumerate(h):
        if v > 0:
            ax.text(i, v + 3, f"{v}", ha="center", fontsize=8.5)
    ax.set_xticks(np.arange(len(h)))
    ax.set_xlabel("見直しなしと比べて順位が変わったチームの数（10チーム中）"); ax.set_ylabel("シーズンの数（1,000シーズン）")
    ax.set_title(f"1シーズンで順位が変わるチームの数（平均{m['changed_teams_per_season']:.3f}チーム）")
    ax.set_ylim(0, max(h) * 1.12)
    save(fig, f"a{NO}_changed_teams_hist.png", SRC)

    # ---- 図2：チームごとの勝ち点の差と順位が変わったシーズンの割合 ----
    bt = m["by_team"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(N_TEAMS)
    v = [b["d_pts_mean"] for b in bt]
    axes[0].bar(x, v, color=[BLUE if vv >= 0 else ORANGE for vv in v], width=0.6)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xlabel("チーム番号（0が最も弱く、9が最も強いと置いた）")
    axes[0].set_ylabel("1シーズンの勝ち点の差（あり−なし）"); axes[0].set_title("見直しで動く勝ち点の平均", fontsize=11)
    v2 = [b["rank_changed_pct"] for b in bt]
    axes[1].bar(x, v2, color=GRAY, width=0.6)
    axes[1].set_xticks(x); axes[1].set_xlabel("チーム番号")
    axes[1].set_ylabel("順位が変わったシーズン（%）"); axes[1].set_title("順位が変わったシーズンの割合", fontsize=11)
    axes[1].set_ylim(0, max(v2) * 1.15)
    fig.suptitle("チームごと（1,000シーズン）", y=1.02)
    save(fig, f"a{NO}_by_team.png", SRC)

    # ---- 図3：確かめ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    y = np.arange(len(rob))[::-1]
    names = [r["variant"].replace("（勝ち3・得失点差・2回まで、主な比べ）", "\n（主な比べ）").replace("（200シーズン）", "\n（200シーズン）")
             for r in rob]
    for ax, key, tt, fmt in [(axes[0], "changed_teams_per_season", "順位が変わるチーム（1シーズン）", "{:.3f}"),
                             (axes[1], "first_changed_pct", "1位が変わるシーズン（%）", "{:.1f}%")]:
        vals = [r[key] for r in rob]
        ax.barh(y, vals, color=[BLUE] + [GRAY] * 4 + [LIGHT] * 5, height=0.6)
        for yy, vv in zip(y, vals):
            ax.text(vv * 1.01, yy, fmt.format(vv), va="center", fontsize=8)
        ax.set_xlim(0, max(vals) * 1.22); ax.set_title(tt, fontsize=11)
    axes[0].set_yticks(y); axes[0].set_yticklabels(names, fontsize=8)
    fig.suptitle("置き方を変えた確かめ（見直しなしと比べて）", y=1.01)
    save(fig, f"a{NO}_checks.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
