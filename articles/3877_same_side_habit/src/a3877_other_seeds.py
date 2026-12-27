"""3877：主な値が作り直した5通りの幅の外に出た所を、別の種10通りで数え直す（レビューで足した確かめ）"""
from a3877_same_side_habit import *

four = lambda v: {k: four(a) for k, a in v.items()} if isinstance(v, dict) else round_half_up(v, 4) if isinstance(v, float) else v
NEW = [(FIELD_SEED * 100 + i, 3877 * 100 + i) for i in range(11, 21)]      # 場の種、場面の種


def values(seed, scene):
    h = draws(seed)[1]; o = {}
    for habit in (0, 1, 2):
        for s in (1, 3):
            e = s * h[:, :29]; e = e + np.array([habit, 0.0]); o[f"habit{habit}mm_random{s}mm_by30"] = (collapse(place_on_last(e))[0] <= 30).mean() * 100
    return o


def main_check():
    first = values(FIELD_SEED, 3877); rows = [values(*s) for s in NEW]; out = {}
    for k, m in first.items():
        v = np.array([r[k] for r in rows], float)
        e = 1.96 * v.std(ddof=1) / len(v) ** .5
        out[k] = {"main_seed_3873": float(m), "new_seeds": len(v), "mean": float(v.mean()), "mean_low": float(v.mean() - e), "mean_high": float(v.mean() + e), "min": float(v.min()), "max": float(v.max())}
    (RES / "a3877_other_seeds.json").write_text(json.dumps(four(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main_check()
