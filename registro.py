from __future__ import annotations

import math
from typing import List, Optional


class Registro:
    """Registro numérico (vector de floats) para medir distancias y k-NN."""

    def __init__(self, valores: List[float]):
        if not isinstance(valores, list) or len(valores) == 0:
            raise ValueError("valores debe ser una lista no vacía de float.")
        self._valores: List[float] = []
        for i, v in enumerate(valores):
            if not isinstance(v, (int, float)):
                raise TypeError(f"El atributo en posición {i} no es numérico.")
            self._valores.append(float(v))

    @property
    def valores(self) -> List[float]:
        """Devuelve una copia de los valores (para evitar modificaciones externas)."""
        return list(self._valores)

    def _valida_dimensiones(self, otro: "Registro") -> None:
        if not isinstance(otro, Registro):
            raise TypeError("otro debe ser una instancia de Registro.")
        if len(self._valores) != len(otro._valores):
            raise ValueError(
                f"Dimensiones incompatibles: self={len(self._valores)} vs otro={len(otro._valores)}."
            )

    def distancia_euclidea(self, otro: "Registro") -> float:
        """Distancia Euclídea entre self y otro."""
        self._valida_dimensiones(otro)
        suma = 0.0
        for a, b in zip(self._valores, otro._valores):
            diff = a - b
            suma += diff * diff
        return math.sqrt(suma)

    def distancia_manhattan(self, otro: "Registro") -> float:
        """Distancia Manhattan entre self y otro."""
        self._valida_dimensiones(otro)
        suma = 0.0
        for a, b in zip(self._valores, otro._valores):
            suma += abs(a - b)
        return suma

    def distancia_ponderada(self, otro: "Registro", pesos: List[float]) -> float:
        """sqrt( sum_i ( w_i * (p_i - q_i)^2 ) )."""
        self._valida_dimensiones(otro)
        if pesos is None:
            raise ValueError("pesos no puede ser None en distancia_ponderada.")
        if not isinstance(pesos, list) or len(pesos) != len(self._valores):
            raise ValueError("pesos debe ser una lista con la misma longitud que los atributos.")
        suma = 0.0
        for i, (a, b) in enumerate(zip(self._valores, otro._valores)):
            w = pesos[i]
            if not isinstance(w, (int, float)):
                raise TypeError(f"El peso en posición {i} no es numérico.")
            w = float(w)
            if w < 0:
                raise ValueError(f"El peso en posición {i} es negativo; no se permite.")
            diff = a - b
            suma += w * (diff * diff)
        return math.sqrt(suma)

    @staticmethod
    def _normaliza_tipo(tipo: str) -> str:
        if not isinstance(tipo, str) or tipo.strip() == "":
            raise ValueError("tipo debe ser una cadena no vacía.")
        t = tipo.strip().lower()
        if t == "euclídea":
            t = "euclidea"
        if t == "manhattan":
            return "manhattan"
        if t == "euclidea":
            return "euclidea"
        if t == "ponderada":
            return "ponderada"
        raise ValueError('tipo debe ser "euclídea"/"euclidea", "manhattan" o "ponderada".')

    def calcula_distancia(
        self,
        otro: "Registro",
        tipo: str = "euclídea",
        pesos: Optional[List[float]] = None,
    ) -> float:
        """Calcula distancia según tipo: euclídea/euclidea, manhattan o ponderada."""
        t = self._normaliza_tipo(tipo)
        if t == "euclidea":
            return self.distancia_euclidea(otro)
        if t == "manhattan":
            return self.distancia_manhattan(otro)
        if pesos is None:
            raise ValueError('Para tipo "ponderada" debes proporcionar "pesos".')
        return self.distancia_ponderada(otro, pesos)

    def normalizar(self, minimos: List[float], maximos: List[float]) -> "Registro":
        """
        Devuelve OTRO Registro con normalización por dimensión:
        x' = (x - min) / (max - min)
        """
        if not isinstance(minimos, list) or not isinstance(maximos, list):
            raise TypeError("minimos y maximos deben ser listas de float.")
        if len(minimos) != len(self._valores) or len(maximos) != len(self._valores):
            raise ValueError("minimos/maximos deben tener la misma longitud que los atributos.")
        nuevos: List[float] = []
        for i, x in enumerate(self._valores):
            mn = minimos[i]
            mx = maximos[i]
            if not isinstance(mn, (int, float)) or not isinstance(mx, (int, float)):
                raise TypeError(f"min/max en posición {i} no es numérico.")
            mn = float(mn)
            mx = float(mx)
            if mx == mn:
                raise ValueError(f"En la dimensión {i}: max == min ({mx}); no se puede normalizar.")
            nuevos.append((x - mn) / (mx - mn))
        return Registro(nuevos)

    def k_vecinos(
        self,
        registros: List["Registro"],
        k: int,
        tipo: str = "euclídea",
        pesos: Optional[List[float]] = None,
    ) -> List[int]:
        """Devuelve índices de los k registros más cercanos a self, ordenados por distancia ascendente."""
        if not isinstance(registros, list) or len(registros) == 0:
            raise ValueError("registros debe ser una lista no vacía de Registro.")
        if not isinstance(k, int):
            raise TypeError("k debe ser un int.")
        if k < 1:
            raise ValueError("k debe ser >= 1.")
        if k > len(registros):
            raise ValueError("k no puede ser mayor que len(registros).")

        t = self._normaliza_tipo(tipo)

        distancias: List[tuple[float, int]] = []
        for idx, r in enumerate(registros):
            if not isinstance(r, Registro):
                raise TypeError(f"Elemento en registros[{idx}] no es un Registro.")
            self._valida_dimensiones(r)
            d = self.calcula_distancia(r, t, pesos)
            distancias.append((d, idx))

        distancias.sort(key=lambda par: par[0])
        return [idx for _, idx in distancias[:k]]
