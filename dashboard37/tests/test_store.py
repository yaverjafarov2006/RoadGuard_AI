"""Storage-only tests. Fixtures are synthetic coordinates with no camera images or weights."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import store


def box(x=.1, code="D40"):
    return dict(code=code, box=[x, .1, x+.1, .2], confidence=.8)


def meta(*items, gps=None, model="team-s", source="live"):
    return dict(source=source, gps=gps, model=model, boxes=list(items), stamp=1000)


class Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"test.sqlite3"
        self.now = 0.
        self.s = store.Store(self.path, lambda raw: b"t", lambda: self.now)

    def save(self, rec, stream="camera"):
        self.now += .125
        return self.s.observe(rec, b"raw", stream)["state"]

    def test_validation(self):
        self.assertTrue(store.sane_box(box()))
        self.assertFalse(store.sane_box(box(1)))
        self.assertFalse(store.sane_box(box(code="other")))
        self.assertFalse(store.sane_box(dict(box(), confidence=float("nan"))))

    def test_tracks(self):
        self.assertEqual(self.save(meta()), "empty")
        self.assertEqual(self.s.count, 0)
        self.assertEqual(self.save(meta(box())), "saved")
        for _ in range(15):
            self.assertEqual(self.save(meta(box(.11))), "repeat")
        self.assertEqual(self.save(meta(box(.51))), "saved")
        self.assertEqual(self.save(meta(box(.51), box(.71))), "saved")
        self.assertEqual(self.save(meta(box(.71), box(.51))), "repeat")
        self.assertEqual(self.save(meta(box(.71,"D20"))), "saved")
        self.now += 3
        self.assertEqual(self.save(meta(box(.71,"D20"))), "saved")
        self.assertEqual(self.s.count, 5)

    def test_streams(self):
        for m, key in [(meta(box()),"a"),(meta(box()),"b"),
                       (meta(box(),model="team-n"),"b"),
                       (meta(box(),source="photo"),"b"),
                       (meta(box(),source="sample"),"b")]:
            self.assertEqual(self.save(m, key), "saved")
        self.assertTrue(self.s.snapshot("")["signal"])
        self.now += 7
        self.assertFalse(self.s.snapshot("")["signal"])

    def test_new_fix_and_motion(self):
        a = dict(lat=0., lon=0., accuracy=6)
        self.assertEqual(self.save(meta(box())), "saved")
        self.assertEqual(self.save(meta(box(),gps=a)), "saved")
        self.assertEqual(self.save(meta(box(),gps=dict(a,lat=.00001))), "repeat")
        self.assertEqual(self.save(meta(box(),gps=dict(a,lat=.001))), "saved")

    def test_reopen(self):
        self.save(meta(box()))
        info = self.s.snapshot("")
        self.assertNotIn("rows", self.s.snapshot(info["rev"]))
        self.assertTrue(self.s.edit(1, "checked"))
        s2 = store.Store(self.path, lambda raw: b"t")
        self.assertEqual(s2.read(1, "image"), b"raw")
        self.assertEqual(json.loads(s2.read(1,"meta")), meta(box()))
        self.assertEqual(s2.snapshot(info["rev"])["rows"][0]["state"], "checked")
        self.assertRaises(ValueError, s2.edit, 1, "bad")
        self.assertRaises(KeyError, s2.read, 1, "unused")
        self.assertTrue(s2.edit(1, "delete"))
        self.assertFalse(s2.edit(1, "delete"))
        self.assertEqual(s2.used, 0)
        self.assertIsNone(s2.read(1, "image"))

    def test_no_overwrite(self):
        self.save(meta(box()))
        with patch.object(store, "BYTE_LIMIT", 7):
            self.assertEqual(self.save(meta(box(.3))), "full")
        with patch.object(store, "ROW_LIMIT", 1):
            self.assertEqual(self.save(meta(box(.4))), "full")
        self.assertEqual(self.s.read(1, "image"), b"raw")
        self.assertEqual(self.s.count, 1)

    def test_concurrent(self):
        with ThreadPoolExecutor(4) as exe:
            done = list(exe.map(lambda n: self.s.observe(meta(box()), b"x", "a"), range(20)))
        self.assertEqual(sum(d["state"] == "saved" for d in done), 1)
        self.assertEqual(self.s.count, 1)


if __name__=="__main__":
    unittest.main()
