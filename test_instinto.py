"""Anclas de test para instinto. Orden: de menor a mayor complejidad."""
import math
import unittest

from instinto import Brain, Population


class TestNucleo(unittest.TestCase):
    def test_shapes(self):
        b = Brain(3, [4], 2, seed=1)
        y = b.think([0.1, -0.2, 0.3])
        self.assertEqual(len(y), 2)
        for v in y:
            self.assertTrue(-1.0 <= v <= 1.0)  # tanh por defecto

    def test_determinismo(self):
        a = Brain(4, [6, 5], 3, seed=42)
        b = Brain(4, [6, 5], 3, seed=42)
        x = [0.5, -0.5, 0.25, 1.0]
        self.assertEqual(a.think(x), b.think(x))

    def test_softmax_estable(self):
        b = Brain(2, [], 3, out="softmax", seed=7)
        y = b.think([1000.0, -1000.0])  # no debe explotar
        self.assertAlmostEqual(sum(y), 1.0, places=9)
        self.assertFalse(any(math.isnan(v) for v in y))

    def test_act(self):
        b = Brain(3, [4], 5, out="softmax", seed=3)
        i = b.act([0.1, 0.2, 0.3])
        self.assertIn(i, range(5))
        # explore=1.0 reproducible con misma seed interna
        b2 = Brain(3, [4], 5, out="softmax", seed=3)
        seq1 = [b.act([0, 0, 0], explore=1.0) for _ in range(10)]
        seq2 = [b2.act([0, 0, 0], explore=1.0) for _ in range(10)]
        self.assertEqual(seq1, seq2)


class TestSerializacion(unittest.TestCase):
    def test_roundtrip_f16(self):
        b = Brain(4, [8], 2, seed=11)
        s = b.save()
        self.assertIsInstance(s, str)
        self.assertNotIn("\n", s)  # una sola línea
        b2 = Brain.load(s)
        x = [0.3, -0.7, 0.1, 0.9]
        for u, v in zip(b.think(x), b2.think(x)):
            self.assertAlmostEqual(u, v, delta=2e-2)  # tolerancia float16

    def test_roundtrip_f32(self):
        b = Brain(3, [5, 5], 3, out="softmax", seed=12)
        b2 = Brain.load(b.save(compact=False))
        x = [0.5, 0.5, -0.5]
        for u, v in zip(b.think(x), b2.think(x)):
            self.assertAlmostEqual(u, v, places=6)

    def test_load_corrupto(self):
        with self.assertRaises(ValueError):
            Brain.load("BASURA|no|valida")


class TestJIT(unittest.TestCase):
    def test_compile_equivalencia(self):
        b = Brain(5, [16, 8], 4, seed=21)
        x = [0.1, 0.2, -0.3, 0.4, -0.5]
        lento = b.think(x)
        b.compile()
        rapido = b.think(x)
        for u, v in zip(lento, rapido):
            self.assertAlmostEqual(u, v, places=12)

    def test_compile_softmax(self):
        b = Brain(3, [6], 3, out="softmax", seed=22).compile()
        y = b.think([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(y), 1.0, places=9)

    def test_mutate_invalida_jit(self):
        b = Brain(3, [4], 2, seed=23).compile()
        antes = b.think([1, 1, 1])
        b.mutate(rate=1.0, power=0.5)
        despues = b.think([1, 1, 1])  # debe usar pesos nuevos, no el JIT viejo
        self.assertNotEqual(antes, despues)

    def test_compile_pesos_no_finitos(self):
        # Pesos inf/nan (entrenamiento divergido) -> error claro en compile(),
        # no un NameError cripto al invocar el forward generado.
        for malo in (float("inf"), float("nan"), float("-inf")):
            b = Brain(2, [2], 1, seed=1)
            b.W[0][0] = malo
            with self.assertRaises(ValueError):
                b.compile()


class TestAprendizaje(unittest.TestCase):
    def test_xor_backprop(self):
        datos = [([0, 0], [-1]), ([0, 1], [1]), ([1, 0], [1]), ([1, 1], [-1])]
        b = Brain(2, [6], 1, seed=5)
        loss = b.learn(datos, epochs=2000, lr=0.1, momentum=0.9)
        self.assertLess(loss, 0.05)
        for x, t in datos:
            self.assertEqual(b.think(x)[0] > 0, t[0] > 0)

    def test_clasificacion_softmax(self):
        # dos nubes separables; target como índice de clase
        datos = [([-1.0, -1.0], 0), ([-0.8, -1.2], 0), ([-1.2, -0.9], 0),
                 ([1.0, 1.0], 1), ([0.9, 1.1], 1), ([1.2, 0.8], 1)]
        b = Brain(2, [4], 2, out="softmax", seed=6)
        b.learn(datos, epochs=300, lr=0.5)
        for x, t in datos:
            self.assertEqual(b.act(x), t)

    def test_loss_mse_es_medio_sse(self):
        # learn() reporta 1/2*SSE, consistente con su gradiente (y-t)*act'.
        # Regresion: antes reportaba SSE pero descendia 1/2*SSE (factor 2).
        b = Brain(2, [3], 2, out="tanh", seed=4)
        x, t = [0.5, -0.3], [0.4, -0.6]
        y = b.think(x)
        esperado = 0.5 * sum((yj - tj) ** 2 for yj, tj in zip(y, t))
        reportado = b.learn([(x, t)], epochs=1, lr=0.0, shuffle=False)
        self.assertAlmostEqual(reportado, esperado, places=9)

    def test_gradiente_coincide_con_loss(self):
        # Gradient check: el paso que aplica learn() debe ser el gradiente de
        # la loss que REPORTA (diferencias finitas), en red de 2 capas ocultas.
        b = Brain(3, [4, 4], 2, out="tanh", seed=7)
        data = [([0.3, -0.5, 0.8], [0.5, -0.5])]

        def loss_at(br):  # loss reportada sin mover pesos (lr=0)
            return br.learn(data, epochs=1, lr=0.0, momentum=0.0, shuffle=False)

        # un paso real (lr=1, sin momentum, n=1): g_aplicado = W - W'
        paso = b.clone()
        paso.learn(data, epochs=1, lr=1.0, momentum=0.0, shuffle=False)
        eps = 1e-5
        for k in range(len(b.W)):
            for i in range(len(b.W[k])):
                g_aplicado = b.W[k][i] - paso.W[k][i]
                o = b.W[k][i]
                b.W[k][i] = o + eps
                lp = loss_at(b)
                b.W[k][i] = o - eps
                lm = loss_at(b)
                b.W[k][i] = o
                g_num = (lp - lm) / (2 * eps)
                self.assertAlmostEqual(g_aplicado, g_num,
                                       delta=1e-4 + 1e-3 * abs(g_num))

    def test_reset_momentum(self):
        # Por defecto (reset=True) cada learn() arranca con velocidades a cero;
        # reset=False conserva el estado del optimizador entre llamadas.
        datos = [([0.0, 0.0], [-1.0]), ([1.0, 1.0], [1.0])]
        b = Brain(2, [4], 1, seed=8)
        b.learn(datos, epochs=5, lr=0.5, momentum=0.9)
        self.assertTrue(any(v != 0.0 for v in b._vW[0]))     # momentum acumulado
        b.learn(datos, epochs=0, momentum=0.9)               # reset=True -> limpia
        self.assertTrue(all(v == 0.0 for v in b._vW[0]))
        b.learn(datos, epochs=5, lr=0.5, momentum=0.9)
        guardado = list(b._vW[0])
        b.learn(datos, epochs=0, momentum=0.9, reset=False)  # reset=False -> conserva
        self.assertEqual(list(b._vW[0]), guardado)


class TestEvolucion(unittest.TestCase):
    def test_operadores(self):
        a = Brain(3, [4], 2, seed=1)
        b = Brain(3, [4], 2, seed=2)
        h = a.cross(b)
        self.assertEqual(h.arch, a.arch)
        c = a.clone()
        c.mutate(rate=1.0, power=1.0)
        self.assertNotEqual(a.think([1, 1, 1]), c.think([1, 1, 1]))
        with self.assertRaises(ValueError):
            a.cross(Brain(3, [5], 2, seed=3))

    def test_evolve_sin_fitness(self):
        pop = Population(10, 2, [3], 1, seed=1)
        with self.assertRaises(RuntimeError):
            pop.evolve()

    def test_evolucion_resuelve_xor(self):
        casos = [([0, 0], -1), ([0, 1], 1), ([1, 0], 1), ([1, 1], -1)]

        def fitness(brain):
            return -sum((brain.think(x)[0] - t) ** 2 for x, t in casos)

        pop = Population(80, 2, [5], 1, seed=9)
        primera = None
        for _ in range(120):
            for br in pop:
                br.fitness = fitness(br)
            stats = pop.evolve()
            if primera is None:
                primera = stats["best"]
            if stats["best"] > -0.05:
                break
        self.assertGreater(pop.best.fitness, primera)
        self.assertGreater(pop.best.fitness, -0.4)  # XOR esencialmente resuelto
        # sigma adaptativo dentro de límites sanos
        self.assertTrue(1e-3 <= stats["sigma"] <= 2.0)

    def test_determinismo_poblacion(self):
        def run():
            pop = Population(20, 2, [3], 1, seed=4)
            for _ in range(5):
                for br in pop:
                    br.fitness = -abs(br.think([1, 0])[0] - 0.5)
                pop.evolve()
            return pop.best.think([1, 0])[0]
        self.assertEqual(run(), run())

    def test_hof_estacionario_por_defecto(self):
        # noisy_fitness=False (def.): best = mejor de todos los tiempos aunque
        # las generaciones empeoren.
        pop = Population(8, 1, [2], 1, seed=3)
        for g in range(4):
            for br in pop:
                br.fitness = float(-g)   # generaciones cada vez peores
            pop.evolve()
        self.assertEqual(pop.best.fitness, 0.0)   # conserva el de la gen 0

    def test_hof_fitness_ruidoso(self):
        # Una evaluación con suerte en la gen 0 no debe clavar 'best' para siempre.
        def correr(noisy):
            pop = Population(8, 1, [2], 1, seed=3, noisy_fitness=noisy)
            for g in range(4):
                for i, br in enumerate(pop):
                    br.fitness = 100.0 if (g == 0 and i == 0) else float(i)
                pop.evolve()
            return pop.best.fitness
        self.assertEqual(correr(noisy=False), 100.0)  # se queda clavado en el 100
        self.assertEqual(correr(noisy=True), 7.0)     # sigue al top de la gen actual


if __name__ == "__main__":
    unittest.main(verbosity=2)
