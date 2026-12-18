"""Build an isolated zip application from an explicit list of source files."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import hashlib
import sys

HERE = Path(__file__).resolve().parent
FILES = ("__main__.py","roadguard_rtx.py","panel.py","store.py","sync.js","board.html","board.css","board.js")


def build(destination):
    inputs = {key: (HERE / "src" / key).read_bytes() for key in FILES if key != "roadguard_rtx.py"}
    helper = (HERE.parent / "roadguard_rtx.py").read_bytes()
    if hashlib.sha256(helper).hexdigest() != "354fd5fda812c972c14522fc4f14f2a030ef0b0d89b7b9bec0c24462e70f2564":
        raise ValueError("The original RoadGuard RTX helper has changed. Review compatibility before rebuilding.")
    inputs["roadguard_rtx.py"] = helper
    for name in FILES:
        content = inputs[name]
        if name.endswith(".py"):
            compile(content, name, "exec")
    with ZipFile(destination, "x") as z:
        for name in FILES:
            content = inputs[name]
            item = ZipInfo(name, (2026, 12, 17, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(destination) as z:
        assert z.testzip() is None and z.namelist() == list(FILES)
    print(hashlib.sha256(destination.read_bytes()).hexdigest(), destination.name)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"RoadGuard_Panel37.pyz"
    build(out)
