from __future__ import annotations

from typing import List, Tuple, Optional

from registro import Registro


def pedir_int(mensaje: str) -> int:
    while True:
        s = input(mensaje).strip()
        try:
            return int(s)
        except ValueError:
            print("Error: introduce un número entero válido.")


def pedir_float(mensaje: str) -> float:
    while True:
        s = input(mensaje).strip().replace(",", ".")
        try:
            return float(s)
        except ValueError:
            print("Error: introduce un número float válido (ej: 3.14).")


def pedir_tipo_distancia() -> str:
    while True:
        t = input('Tipo de distancia ("euclídea"/"euclidea", "manhattan", "ponderada"): ').strip().lower()
        if t in ("euclidea", "euclídea", "manhattan", "ponderada"):
            return t
        print('Error: tipo debe ser "euclídea"/"euclidea", "manhattan" o "ponderada".')


def pedir_pesos(dimension: int) -> List[float]:
    pesos: List[float] = []
    print(f"Introduce {dimension} pesos (>=0).")
    for i in range(dimension):
        while True:
            w = pedir_float(f"  Peso[{i}]: ")
            if w < 0:
                print("Error: el peso no puede ser negativo.")
            else:
                pesos.append(w)
                break
    return pesos


def calcular_min_max(historico: List[Registro]) -> Tuple[List[float], List[float]]:
    dim = len(historico[0].valores)
    minimos = [historico[0].valores[i] for i in range(dim)]
    maximos = [historico[0].valores[i] for i in range(dim)]

    for r in historico[1:]:
        vals = r.valores
        for i in range(dim):
            if vals[i] < minimos[i]:
                minimos[i] = vals[i]
            if vals[i] > maximos[i]:
                maximos[i] = vals[i]
    return minimos, maximos


def mostrar_rangos(minimos: List[float], maximos: List[float]) -> None:
    print("\nRangos sugeridos por atributo (calculados SOLO del histórico):")
    for i, (mn, mx) in enumerate(zip(minimos, maximos)):
        print(f"  Atributo[{i}] ∈ [{mn:.3f}, {mx:.3f}]")
    print("Nota: si introduces valores fuera de rango, se aceptan, pero pueden empeorar la predicción.\n")


def clasificar_por_voto(
    idx_vecinos: List[int],
    dist_vecinos: List[float],
    etiquetas: List[str],
) -> str:
    """
    Regla:
    - Voto mayoritario.
    - Si hay empate: gana la clase con MENOR distancia total acumulada entre sus vecinos.
      (Si aún empata, gana la del vecino más cercano).
    """
    conteos = {"Leve": 0, "Grave": 0}
    suma_dist = {"Leve": 0.0, "Grave": 0.0}

    for idx, d in zip(idx_vecinos, dist_vecinos):
        et = etiquetas[idx]
        conteos[et] += 1
        suma_dist[et] += d

    if conteos["Leve"] > conteos["Grave"]:
        return "Leve"
    if conteos["Grave"] > conteos["Leve"]:
        return "Grave"

    if suma_dist["Leve"] < suma_dist["Grave"]:
        return "Leve"
    if suma_dist["Grave"] < suma_dist["Leve"]:
        return "Grave"

    return etiquetas[idx_vecinos[0]]


def pedir_paciente_nuevo(dimension: int, minimos: List[float], maximos: List[float]) -> Registro:
    print("Introduce los valores del paciente nuevo:")
    vals: List[float] = []
    for i in range(dimension):
        v = pedir_float(f"  Atributo[{i}] (sugerido [{minimos[i]:.3f}, {maximos[i]:.3f}]): ")
        if v < minimos[i] or v > maximos[i]:
            print("  Aviso: valor fuera del rango del histórico.")
        vals.append(v)
    return Registro(vals)


def ejecutar_clasificacion(historico: List[Registro], etiquetas: List[str]) -> None:
    dimension = len(historico[0].valores)

    minimos, maximos = calcular_min_max(historico)
    mostrar_rangos(minimos, maximos)

    paciente_nuevo = pedir_paciente_nuevo(dimension, minimos, maximos)

    while True:
        k = pedir_int(f"Elige k (1..{len(historico)}): ")
        if 1 <= k <= len(historico):
            break
        print("Error: k fuera de rango.")

    tipo = pedir_tipo_distancia()
    pesos: Optional[List[float]] = None
    if tipo == "ponderada":
        pesos = pedir_pesos(dimension)

    # Normalización min-max con min/max SOLO del histórico
    historico_norm = [r.normalizar(minimos, maximos) for r in historico]
    nuevo_norm = paciente_nuevo.normalizar(minimos, maximos)

    idx_vecinos = nuevo_norm.k_vecinos(historico_norm, k, tipo=tipo, pesos=pesos)

    dist_vecinos: List[float] = []
    for idx in idx_vecinos:
        d = nuevo_norm.calcula_distancia(historico_norm[idx], tipo=tipo, pesos=pesos)
        dist_vecinos.append(d)

    print("\nVecinos encontrados (índice, distancia):")
    for idx, d in zip(idx_vecinos, dist_vecinos):
        print(f"  {idx}: {d:.6f}")

    print("Etiquetas vecinas:")
    for idx in idx_vecinos:
        print(f"  {idx}: {etiquetas[idx]}")

    pred = clasificar_por_voto(idx_vecinos, dist_vecinos, etiquetas)
    print(f"\nEtiqueta predicha: {pred}\n")


def main() -> None:
    # HISTÓRICO: 10 registros de dimensión 4 (mezcla Leve/Grave).
    # (Ejemplo: [temperatura, pulso, marcador_inflamación, disnea])
    historico: List[Registro] = [
        Registro([36.7, 72.0, 0.06, 2.0]),   # 0 Leve
        Registro([37.0, 78.0, 0.08, 3.0]),   # 1 Leve
        Registro([38.4, 95.0, 0.18, 6.0]),   # 2 Grave
        Registro([39.1, 105.0, 0.28, 8.0]),  # 3 Grave
        Registro([37.2, 82.0, 0.10, 3.5]),   # 4 Leve
        Registro([38.8, 100.0, 0.22, 7.0]),  # 5 Grave
        Registro([36.9, 74.0, 0.05, 2.5]),   # 6 Leve
        Registro([39.4, 112.0, 0.32, 9.0]),  # 7 Grave
        Registro([37.4, 86.0, 0.12, 4.0]),   # 8 Leve
        Registro([38.0, 90.0, 0.16, 5.0]),   # 9 Grave (intermedio)
    ]
    etiquetas: List[str] = [
        "Leve", "Leve", "Grave", "Grave", "Leve",
        "Grave", "Leve", "Grave", "Leve", "Grave"
    ]

    while True:
        print("=== Menú k-NN (Leve/Grave) ===")
        print("1) Clasificar paciente nuevo")
        print("2) Salir")
        op = input("Opción: ").strip()

        if op == "1":
            ejecutar_clasificacion(historico, etiquetas)
        elif op == "2":
            print("Saliendo.")
            break
        else:
            print("Opción no válida.\n")


if __name__ == "__main__":
    main()
