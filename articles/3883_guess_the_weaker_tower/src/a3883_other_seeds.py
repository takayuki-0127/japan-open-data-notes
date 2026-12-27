"""3883：主な値が作り直した5通りの幅の外に出た所を、別の種10通りで数え直す（レビューで足した確かめ）"""
from a3883_weaker_tower import *

four = lambda v: {k: four(a) for k, a in v.items()} if isinstance(v, dict) else round_half_up(v, 4) if isinstance(v, float) else v
NEW = [(FIELD_SEED * 100 + i, 3883 * 100 + i) for i in range(11, 21)]      # 場の種、場面の種


def values(seed, scene):
    z = draws(seed, high=False)[0]; o = {}
    def put(name, hit):
        for k in (TOP, NEXT, WIDE): o[f"{name}_{k}"] = hit[k].mean() * 100
        o[f"{name}_gap"] = o[f"{name}_{TOP}"] - o[f"{name}_{NEXT}"]
    put("same", pairs(place_on_last(SPREAD * z))[1])
    for nm, two in (("2.5and3.5mm", (2.5, 3.5)), ("2and4mm", (2, 4))):
        rng = np.random.default_rng([scene, 1]); h = np.where(rng.random(TOWERS) < .5, two[0], two[1]) / SPREAD
        put(nm, pairs(place_on_last(SPREAD * (z * h[:, None, None])))[1])
    return o


def main_check():
    first = values(FIELD_SEED, 3883); rows = [values(*s) for s in NEW]; out = {}
    for k, m in first.items():
        v = np.array([r[k] for r in rows], float)
        e = 1.96 * v.std(ddof=1) / len(v) ** .5
        out[k] = {"main_seed_3873": float(m), "new_seeds": len(v), "mean": float(v.mean()), "mean_low": float(v.mean() - e), "mean_high": float(v.mean() + e), "min": float(v.min()), "max": float(v.max())}
    (RES / "a3883_other_seeds.json").write_text(json.dumps(four(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main_check()
