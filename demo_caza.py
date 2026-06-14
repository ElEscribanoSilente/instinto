"""Demo: cazadores evolutivos. Agentes 2D aprenden a perseguir comida.

Sin pygame: simulación pura + render ASCII del mejor cerebro.
Corre: python demo_caza.py
"""
import math
import random

from instinto import Brain, Population

PASOS = 60          # pasos por episodio
EPISODIOS = 3       # episodios por evaluación (anti-suerte)
GENS = 40


def evaluar(brain: Brain, seed: int) -> float:
    """Fitness: acercarse a la comida. Inputs: dx, dy normalizados."""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(EPISODIOS):
        ax, ay = 0.0, 0.0
        fx, fy = rng.uniform(-1, 1), rng.uniform(-1, 1)
        comidas = 0
        for _ in range(PASOS):
            dx, dy = fx - ax, fy - ay
            vx, vy = brain.think([dx, dy])
            ax += 0.07 * vx
            ay += 0.07 * vy
            if math.hypot(fx - ax, fy - ay) < 0.08:
                comidas += 1
                fx, fy = rng.uniform(-1, 1), rng.uniform(-1, 1)
        total += comidas - math.hypot(fx - ax, fy - ay)
    return total / EPISODIOS


def render(brain: Brain, seed: int = 999, ancho: int = 41, alto: int = 17):
    """Trayectoria ASCII del mejor agente: . rastro, @ agente, * comida."""
    rng = random.Random(seed)
    ax, ay = 0.0, 0.0
    fx, fy = rng.uniform(-1, 1), rng.uniform(-1, 1)
    grid = [[" "] * ancho for _ in range(alto)]

    def punto(x, y, ch):
        c = int((x + 1) / 2 * (ancho - 1))
        r = int((1 - (y + 1) / 2) * (alto - 1))
        if 0 <= r < alto and 0 <= c < ancho and grid[r][c] in " .":
            grid[r][c] = ch

    comidas = 0
    for _ in range(PASOS):
        punto(ax, ay, ".")
        vx, vy = brain.think([fx - ax, fy - ay])
        ax += 0.07 * vx
        ay += 0.07 * vy
        if math.hypot(fx - ax, fy - ay) < 0.08:
            comidas += 1
            punto(fx, fy, str(comidas))
            fx, fy = rng.uniform(-1, 1), rng.uniform(-1, 1)
    punto(fx, fy, "*")
    punto(ax, ay, "@")
    borde = "+" + "-" * ancho + "+"
    print(borde)
    for fila in grid:
        print("|" + "".join(fila) + "|")
    print(borde)
    print(f"comidas alcanzadas: {comidas}  (@ agente, * comida, 1..n capturas)")


if __name__ == "__main__":
    pop = Population(60, n_in=2, hidden=[6], n_out=2, seed=7)
    print(f"{pop}\n{'gen':>4} {'best':>8} {'mean':>8} {'sigma':>7}")
    for g in range(GENS):
        for br in pop:
            br.fitness = evaluar(br, seed=1000 + g)  # entorno cambia por gen
        s = pop.evolve()
        if g % 5 == 0 or g == GENS - 1:
            print(f"{s['gen']:>4} {s['best']:>8.3f} {s['mean']:>8.3f} "
                  f"{s['sigma']:>7.3f}")

    mejor = pop.best
    print(f"\nMejor: {mejor}")
    render(mejor)

    blob = mejor.save()
    print(f"\nsave() -> {len(blob)} chars (pégalo en tu save de juego):")
    print(blob[:90] + "...")
    assert Brain.load(blob).act([0.5, 0.5]) == mejor.act([0.5, 0.5])
    print("roundtrip load() verificado.")
