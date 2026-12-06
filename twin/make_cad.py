"""Build the FreeCAD documents in cad/ from the kDB: one document and STL mesh per link, and the assembly ar4.FCStd.

Each link is a cube centred on its DH frame. Its edge is the link page's size quantity, held in a spreadsheet labeled
kDB and bound to the box with expressions, so no dimension is typed in. The assembly places a copy of each link at its
DH frame at q = 0, computed from the joint pages with twin_tools.dh.

Run it in the project container:  docker/run.sh freecadcmd twin/make_cad.py
"""

from pathlib import Path

import FreeCAD as App
import Mesh
import Part
from twin_tools import dh
from twin_tools import kdb as K

CAD = Path("/work/cad")
STEMS = ["base"] + [f"link-{n}" for n in range(1, 7)]


def link_document(stem: str):
    size = K.quantities(f"links/{stem}.md")["size"]
    doc = App.newDocument(stem.replace("-", "_"))
    sheet = doc.addObject("Spreadsheet::Sheet", "kDB")
    sheet.Label = "kDB"
    sheet.set("A1", f"/links/{stem}.md#size")
    sheet.set("B1", str(size["value"]))
    sheet.setAlias("B1", "size")
    sheet.set("C1", size["unit"])
    doc.recompute()
    box = doc.addObject("Part::Box", "Body")
    for prop in ("Length", "Width", "Height"):
        box.setExpression(prop, "kDB.size")
    # Centre the cube on the document origin, which is the link's DH frame.
    for axis in ("x", "y", "z"):
        box.setExpression(f".Placement.Base.{axis}", "-kDB.size / 2")
    doc.recompute()
    doc.saveAs(str(CAD / f"{stem}.FCStd"))
    Mesh.export([box], str(CAD / f"{stem}.stl"))
    return doc, box


def main() -> None:
    CAD.mkdir(exist_ok=True)
    rows = [dh.row(f"joints/j{n}.md") for n in range(1, 7)]
    frames = dh.frames(rows, [0.0] * 6)
    assembly = App.newDocument("ar4")
    for n, stem in enumerate(STEMS):
        doc, box = link_document(stem)
        T = frames[n].copy()
        T[:3, 3] *= 1000.0  # the DH frames are in metres; FreeCAD works in millimetres
        part = assembly.addObject("Part::Feature", stem.replace("-", "_"))
        part.Label = stem
        part.Shape = box.Shape.copy()
        part.Placement = App.Placement(App.Matrix(*[float(v) for v in T.flatten()]))
        App.closeDocument(doc.Name)
    assembly.recompute()
    assembly.saveAs(str(CAD / "ar4.FCStd"))
    print("wrote", ", ".join(f"{s}.FCStd" for s in STEMS), "and ar4.FCStd")


main()