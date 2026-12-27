"""3878：主な値が作り直した5通りの幅の外に出た所を、別の種10通りで数え直す（レビューで足した確かめ）"""
from a3878_pull_back import *

four = lambda v: {k: four(a) for k, a in v.items()} if isinstance(v, dict) else round_half_up(v, 4) if isinstance(v, float) else v
NEW = [(FIELD_SEED * 100 + i, 3878 * 100 + i) for i in range(11, 21)]      # 場の種、場面の種


def values(seed, scene):
    h = draws(seed)[1]; o = {}
    for s in (3, 4):
        e = s * h[:, :L - 1]; p0 = place_on_last(e); b = out_by(p0).mean() * 100; b0 = out_by(p0, end=True).mean() * 100; o[f"{s}mm_none"] = b
        for ev in (1, 5, 7, 10):
            p = place_pull_back(e, ev); a = out_by(p).mean() * 100; o[f"{s}mm_every{ev}"] = a; o[f"{s}mm_gap{ev}"] = a - b
            if ev == 10: o[f"{s}mm_gap10_end_only"] = out_by(p, end=True).mean() * 100 - b0
        for reach in (10, 12): o[f"{s}mm_gap10_reach{reach}"] = out_by(place_pull_back(e, 10, 1, reach)).mean() * 100 - b
        o[f"{s}mm_gap5_no_limit"] = out_by(place_pull_back(e, 5, 1, 1000)).mean() * 100 - b
        f = s * h[:, :59]; l0, l5, l10 = (collapse(q)[0] for q in (place_on_last(f), place_pull_back(f, 5), place_pull_back(f, 10)))
        for n in (20, 40, 50, 60): o[f"{s}mm_gap10_by{n}"] = ((l10 <= n).mean() - (l0 <= n).mean()) * 100
        o[f"{s}mm_gap5_by20"] = ((l5 <= 20).mean() - (l0 <= 20).mean()) * 100
        for ev, l in ((5, l5), (10, l10)): o[f"{s}mm_none_above_every{ev}_from_level"] = float(next(n for n in range(12, 61) if (l0 <= n).mean() > (l <= n).mean()))
        o[f"{s}mm_gap10_half"] = out_by(place_pull_back(e, 10, .5)).mean() * 100 - b
    return o


def main_check():
    first = values(FIELD_SEED, 3878); rows = [values(*s) for s in NEW]; out = {}
    for k, m in first.items():
        v = np.array([r[k] for r in rows], float)
        e = 1.96 * v.std(ddof=1) / len(v) ** .5
        out[k] = {"main_seed_3873": float(m), "new_seeds": len(v), "mean": float(v.mean()), "mean_low": float(v.mean() - e), "mean_high": float(v.mean() + e), "min": float(v.min()), "max": float(v.max())}
    (RES / "a3878_other_seeds.json").write_text(json.dumps(four(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main_check()
