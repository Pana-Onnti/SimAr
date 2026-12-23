import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simar.evaluacion import Recalibrador, congelar, split_test  # noqa: E402
from simar.poblacion import SEMILLA_EDAD_EDUC, ipf  # noqa: E402


def test_ipf_respeta_marginales():
    f, c = np.array([0.3, 0.4, 0.3]), np.array([0.75, 0.25])
    t = ipf(SEMILLA_EDAD_EDUC, f, c)
    assert np.allclose(t.sum(1), f) and np.allclose(t.sum(0), c)


def test_split_es_deterministico():
    ids = [f"RC{i:03d}" for i in range(100)]
    assert split_test(ids) == split_test(list(reversed(ids)))


def test_test_congelado_no_se_puede_cambiar(tmp_path):
    ruta = tmp_path / "test.txt"
    congelar({"RC001", "RC002"}, ruta)
    with pytest.raises(RuntimeError):
        congelar({"RC001", "RC003"}, ruta)


def test_recalibrador_deshace_compresion_e_inclinacion():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, (50, 2))
    def a_p(z):
        e = np.exp(np.column_stack([z, np.zeros(len(z))]))
        return pd.DataFrame(e / e.sum(1, keepdims=True), columns=["A", "B", "C"])
    real, sim = a_p(z), a_p(0.5 * z - 0.3)
    out = Recalibrador().ajustar(sim, real).aplicar(sim)
    assert np.allclose(out.to_numpy(), real.to_numpy(), atol=1e-6)


def test_rastrillar_respeta_totales_y_universo():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from perfiles_eph import rama, rastrillar
    sexo = np.array(["m", "v", "m", "v"])
    r = np.array(["agro", "comercio", "comercio", "no trabaja"])
    todos, ocup = np.ones(4, bool), r != "no trabaja"
    w = rastrillar(None, np.array([1.0, 2.0, 3.0, 4.0]),
                   [(todos, sexo, {"m": 0.6, "v": 0.4}), (ocup, r, {"agro": 0.3, "comercio": 0.7})])
    assert abs(w[sexo == "m"].sum() - 0.6) < 1e-6
    assert abs(w[r == "agro"].sum() / w[ocup].sum() - 0.3) < 1e-6
    assert [rama(x) for x in (101, 1009, 4803, 97, np.nan)] == ["agro", "industria", "comercio", "domestico", "no trabaja"]
