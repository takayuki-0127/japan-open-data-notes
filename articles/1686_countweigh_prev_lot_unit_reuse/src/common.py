"""共通：フォント・保存先・企画74の共通の場（架空の部品のロットと容器）・はかりの読み・個数の出し方"""
from pathlib import Path
import logging, warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---- 企画74の共通の場 ----
FIELD_SEED = 1677          # 共通の場を作る乱数（企画の最初の記事番号）
SD_A = 0.06                # 部品Aの1個の個体差（g）
N_DEFAULT, M_DEFAULT = 5000, 10
U_TOTAL, U_SAMPLE = 1.0, 0.01
TARE_LABEL = 500.0
FIELD_EXPECTED = {"lots_a_mean": 1.999633, "lightest_lot": 4, "lightest_g": 1.955359,
                  "heaviest_lot": 5, "heaviest_g": 2.046943, "tare_mean": 499.2621,
                  "tare_sd": 5.1817, "lots_b_mean": 0.499831, "lots_c_mean": 8.012570}


def make_field():
    """種1677で、部品Aのロット20個 → 容器100個 → 部品Bのロット20個 → 部品Cのロット20個 の順に引く"""
    rng = np.random.default_rng(FIELD_SEED)
    lots_a = 2.00 + 0.02 * rng.standard_normal(20)
    tares = 500 + 5 * rng.standard_normal(100)
    lots_b = 0.50 + 0.005 * rng.standard_normal(20)
    lots_c = 8.00 + 0.08 * rng.standard_normal(20)
    return {"lots_a": lots_a, "tares": tares, "lots_b": lots_b, "lots_c": lots_c}


def check_field(f):
    a = f["lots_a"]
    got = {"lots_a_mean": round(float(a.mean()), 6), "lightest_lot": int(a.argmin()) + 1,
           "lightest_g": round(float(a.min()), 6), "heaviest_lot": int(a.argmax()) + 1,
           "heaviest_g": round(float(a.max()), 6), "tare_mean": round(float(f["tares"].mean()), 4),
           "tare_sd": round(float(f["tares"].std(ddof=1)), 4), "lots_b_mean": round(float(f["lots_b"].mean()), 6),
           "lots_c_mean": round(float(f["lots_c"].mean()), 6)}
    ok = all(abs(got[k] - FIELD_EXPECTED[k]) < 1e-9 for k in FIELD_EXPECTED)
    return got, ok


def read(x, u):
    """はかりの読み：四捨五入、ちょうど半分はいつも上へ（floor(x / u + 0.5) * u）"""
    return np.floor(np.asarray(x) / u + 0.5) * u


def count_from(net, unit):
    """個数＝（全体の読み−容器の表示）÷ 1個の重さ を、小数第1位で四捨五入した整数（ちょうど半分は上へ）"""
    return np.floor(np.asarray(net) / np.asarray(unit) + 0.5).astype(np.int64)


def metrics(dev, n):
    """ずれの平均・標準偏差（n−1で割る）、|ずれ| の中央値と90%点（線形補間）、|ずれ| が n の1% を超えた回の割合"""
    dev = np.asarray(dev, dtype=float)
    a = np.abs(dev)
    return {"mean": float(dev.mean()), "sd": float(dev.std(ddof=1)),
            "abs_median": float(np.quantile(a, 0.5)), "abs_q90": float(np.quantile(a, 0.9)),
            "share_over_1pct": float((a > 0.01 * n).mean()),
            "min": float(dev.min()), "max": float(dev.max()), "reps": int(dev.size)}
