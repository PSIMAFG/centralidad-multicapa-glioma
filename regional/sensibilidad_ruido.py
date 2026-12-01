"""Sensibilidad de la comparación incremental (multicapa + edad y sexo frente a edad y sexo) al rasgo de ruido.

En el análisis principal (shap_tipo_tumoral.py) todos los conjuntos llevan el mismo rasgo de ruido puro,
que sirve de referencia para la importancia SHAP. Aquí se repite la comparación B menos C con ese
rasgo y sin él, sobre las mismas 30 particiones comunes, para mostrar cuánto depende la diferencia de
AUC de una sola columna aleatoria con 25 pacientes. No calcula SHAP ni permutaciones.
"""
import json
import os

import numpy as np
from sklearn.base import clone

import shap_tipo_tumoral as s

AQUI = os.path.dirname(os.path.abspath(__file__))


def comparar(modelo, tabla, y, cols_b, cols_c, semillas, rng_boot):
    pb = s.evaluar(clone(modelo), np.column_stack([tabla[c] for c in cols_b]), y, None, s.REPETICIONES,
                   con_shap=False, semillas=semillas)["_probs"]
    pc = s.evaluar(clone(modelo), np.column_stack([tabla[c] for c in cols_c]), y, None, s.REPETICIONES,
                   con_shap=False, semillas=semillas)["_probs"]
    por_repeticion = s.auc_rangos(pb, y) - s.auc_rangos(pc, y)
    d = s.bootstrap_auc(pb, y, rng_boot, otra=pc)
    return {"auc_b": float(s.auc_rangos(pb, y).mean()), "auc_c": float(s.auc_rangos(pc, y).mean()),
            "diferencia": float(por_repeticion.mean()),
            "ic95_bootstrap": np.percentile(d, [2.5, 97.5]).tolist(),
            "repeticiones_con_diferencia_positiva": int(np.sum(por_repeticion > 0))}


def main():
    rng = np.random.default_rng(s.SEMILLA)
    tabla, y = s.datos()
    tabla["ruido"] = rng.normal(size=len(y))
    rng_comun = np.random.default_rng(s.SEMILLA + 2)
    semillas = [int(rng_comun.integers(1 << 30)) for _ in range(s.REPETICIONES)]
    modelos = {
        "logistica": s.make_pipeline(s.StandardScaler(), s.LogisticRegression(C=1.0, max_iter=2000)),
        "bosque_aleatorio": s.RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=2,
                                                     random_state=s.SEMILLA),
    }
    variantes = {
        "con_ruido": (s.MULTICAPA + ["edad", "sexo_m", "ruido"], ["edad", "sexo_m", "ruido"]),
        "sin_ruido": (s.MULTICAPA + ["edad", "sexo_m"], ["edad", "sexo_m"]),
    }
    salida = {"semilla": s.SEMILLA, "repeticiones": s.REPETICIONES, "bootstrap": s.BOOTSTRAP,
              "particiones_comunes": {"semilla": s.SEMILLA + 2}, "B_menos_C": {}}
    for nm, modelo in modelos.items():
        for nv, (cb, cc) in variantes.items():
            r = comparar(modelo, tabla, y, cb, cc, semillas, np.random.default_rng(s.SEMILLA + 1))
            salida["B_menos_C"][f"{nm}/{nv}"] = r
            print(nm, nv, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    with open(os.path.join(AQUI, "sensibilidad_ruido.json"), "w", encoding="utf-8") as fh:
        json.dump(salida, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
