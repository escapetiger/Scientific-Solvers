"""Exercise physical rendering, signed translation and declared case selection."""

import base64
import math
import struct
import unittest

from scientific_solvers import dataset as ds
from scientific_solvers.development import groups
from scientific_solvers.strategy import METHODS
from study.fields import PROBES, _field, _reference, choose, document


def _grid() -> ds.Record:
    ids = list(reversed(range(33 * 33)))
    coordinates = [[k % 33 / 32, k // 33 / 32] for k in ids]
    triangles = []
    for j in range(32):
        for i in range(32):
            a = 33 * j + i
            triangles.extend(
                [[ids[a + 34], ids[a], ids[a + 1]], [ids[a + 34], ids[a + 33], ids[a]]]
            )
    values = [2 * x + 3 * y + 4 for x, y in coordinates]
    return {
        "coordinates": coordinates,
        "triangles": triangles,
        "values": [values],
        "times": [],
    }


def _frames(field: ds.Record) -> list[tuple[float, ...]]:
    return [
        tuple(
            v[0]
            for v in struct.iter_unpack(
                "<d", base64.b64decode(ds.text(encoded), validate=True)
            )
        )
        for encoded in ds.items(field["frames"])
    ]


class PhysicalGrid(unittest.TestCase):
    def test_node_order_and_both_open_triangles(self) -> None:
        exported = _field("poisson", 1.3, _grid())
        self.assertEqual(
            _frames(exported)[0],
            tuple(2 * i / 32 + 3 * j / 32 + 4 for j in range(33) for i in range(33)),
        )
        for (x, y), v in zip(
            PROBES, ds.items(ds.items(exported["checks"])[0]), strict=True
        ):
            self.assertAlmostEqual(ds.number(v), 2 * x + 3 * y + 4, places=13)
        self.assertEqual(
            {(32 * x) % 1 > (32 * y) % 1 for x, y in PROBES}, {True, False}
        )

    def test_diagonal_and_geometry_mismatch(self) -> None:
        for bad in ("outside", "missing", "connectivity", "grid", "nan", "times"):
            field = _grid()
            xy = ds.items(field["coordinates"])
            tris = ds.items(field["triangles"])
            if bad == "outside":
                xy[0] = [1.00001, 1.0]
            if bad == "missing":
                tris.pop()
            if bad == "connectivity":
                tris[1] = tris[0]
            if bad == "grid":
                xy[1] = xy[2]
            if bad == "nan":
                ds.items(ds.items(field["values"])[0])[4] = math.inf
            if bad == "times":
                field["times"] = [0.0]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _field("poisson", 1.0, field)

    def test_cell_edges_and_complete_frames(self) -> None:
        edges = [k * 1.35 / 512 for k in range(513)]
        field: ds.Record = {
            "times": ds.TIMES,
            "edges": edges,
            "values": [[k + 3 * t for k in range(512)] for t in ds.TIMES],
        }
        exported = _field("transport", 1.35, field)
        self.assertEqual(list(map(list, _frames(exported))), field["values"])
        for t, probes in zip(ds.TIMES, ds.items(exported["checks"]), strict=True):
            self.assertEqual(probes, [math.floor(512 * x) + 3 * t for x, _ in PROBES])
        with self.assertRaises(ValueError):
            _field("transport", 1.0, field)
        with self.assertRaises(ValueError):
            _field(
                "transport", 1.35, {**field, "values": ds.items(field["values"])[1:]}
            )

    def test_analytic_coordinates_are_relative(self) -> None:
        p = dict(A=1.2, beta=-0.1, kappa=0.075, L=1.3, b=0.4)
        self.assertAlmostEqual(_reference("poisson", p, 0, 0.5, 0.5), 16.4)
        self.assertAlmostEqual(_reference("heat", p, 0, 0.5, 0.5), 1.6)
        self.assertAlmostEqual(_reference("heat", p, 0.25, 0, 0.5), 0.4)
        for c in (-1.6, 1.6):
            q = dict(A=0.75, beta=0.125, c=c, phase=0.2, L=1.4, gamma=0.33)
            self.assertAlmostEqual(
                _reference("transport", q, 0.25, 0.45 + 0.25 * c / 1.4, 0), 0.75 - 0.33
            )
            self.assertAlmostEqual(
                _reference("transport", q, 0.125, 1.0, 0),
                _reference("transport", q, 0.125, 0.0, 0),
            )


class VisibleCases(unittest.TestCase):
    def test_order_strata_ties_and_peaks(self) -> None:
        pool = [g for g in groups("integration") if g["profile"] == "id"]
        rows: list[ds.Record] = []
        for g in pool:
            f = ds.text(g["benchmark"])
            for m in METHODS:
                stratum = "all"
                if f == "transport":
                    stratum = "positive" if ds.parameters(g)["c"] > 0 else "negative"
                rows.append(
                    {
                        "group": g["group_id"],
                        "method": m,
                        "stratum": stratum,
                        "intervention": None,
                        "error": float(ds.integer(g["index"]))
                        if m == "neural"
                        else 0.1,
                    }
                )
        chosen = choose(pool, rows[::-1])
        for g in pool:
            tags = chosen[ds.text(g["group_id"])]
            self.assertEqual("Largest neural error" in tags, g["index"] == 1)
            self.assertEqual("Largest hybrid error" in tags, g["index"] == 0)
            self.assertEqual(
                any(t.startswith("First") for t in tags),
                g["index"] == 0 or g["benchmark"] == "transport",
            )
        with self.assertRaises(ValueError):
            choose(pool, rows[1:])
        with self.assertRaises(ValueError):
            choose(pool, rows + rows[:1])
        with self.assertRaises(PermissionError):
            choose([{**pool[0], "purpose": "final_id"}], rows)

    def test_embedded_data_cannot_close_a_script(self) -> None:
        payload = document({"trace": "</script><img src=x>&"})
        self.assertEqual(payload.count(b"</script>"), 2)
        self.assertNotIn(b"<img src=x>", payload)
        self.assertNotIn(b"{{DATA}}", payload)


if __name__ == "__main__":
    unittest.main()
