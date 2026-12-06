"""ingest <document>: read the manual, a datasheet or a spreadsheet and add its numbers to the kDB.

What the starter does: it reads a PDF a few pages at a time, or a spreadsheet one sheet at a time,
with the extraction agent from kdb-tools. Its output is typed quantities, each with a unit from
twin_tools.units. A quantity read from text is a kdb_tools.agent.Quote and one read from a
spreadsheet is a kdb_tools.agent.CellValue, so the agent sends back any quote that is not on its
page and any cell that does not hold its value. What is yours: better instructions, which pages
to read, tables in the PDFs, merging the same part across documents, formulas for derived values
such as a joint's velocity limit, and writing the kDB pages, index, log and highlights.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Literal

import pdfplumber
import yaml
import csv
from kdb_tools import guard
from kdb_tools.annotate import highlight
from kdb_tools.agent import CellValue, Chunk, Quote, extraction_agent, pdf_chunks, sheet_chunks
from kdb_tools.config import Config, model_from, settings_from
from kdb_tools.ground import ground
from kdb_tools.locate import find_quote
from kdb_tools.sheet import SUFFIXES as SHEETS
from kdb_tools.validate import validate
from pydantic import BaseModel, Field
from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.messages import RetryPromptPart
from pydantic_ai.usage import UsageLimits
from twin_tools.units import UNITS

Unit = Literal[tuple(UNITS)]


class Stated(BaseModel):
    entity: str = Field(description="the part the number belongs to, named as the document names it, such as J2")
    page_type: Literal["Joint", "Link", "Motor", "Gearbox", "Material"]
    name: str = Field(description="the quantity in snake_case, such as upper_limit, rated_torque, ratio or density")
    number: float = Field(description="the number the document states")
    unit: Unit = Field(description="its unit, written exactly as in the list")


class FromText(Quote, Stated):
    pass


class FromCell(CellValue, Stated):
    pass


class Found(BaseModel):
    from_text: list[FromText] = Field(default_factory=list)
    from_cells: list[FromCell] = Field(default_factory=list)


INSTRUCTIONS = (
    "You read part of a document about the Annin Robotics AR4 robot arm and return every number that a simulation "
    "of the arm needs: joint limits, speeds, torques, gear ratios, masses, dimensions and material densities. "
    "Cite each number: from a PDF, the text copied word for word and its page; from a spreadsheet, the cell "
    "that holds it and the value exactly as the cell shows it. "
    "A spreadsheet chunk already shows every cell next to its value, such as 'D13: 169.77', so read the cell from "
    "the chunk. "
    "When a number sits inside a text cell, such as a joint limit in 'J2 * ( -42  /  90 )', give the whole cell "
    "text exactly as shown, every space included, as the value, and put the number itself in number. "
    "In a PDF table, a label and its value are separate cells with a gap between them, so quote only the value "
    "cell exactly as printed, such as '25.00', and use the row's label to name the quantity. Never quote a label "
    "and its value together. "
    "From a motor datasheet, return only these rows: gear ratio, max permissible torque, holding torque, gear "
    "efficiency, amps per phase, and for a linear motor its lead. Skip the drawing's dimensions. "
    "Skip numbers that are only worked examples or intermediate results, such as transformation matrices. "
    "Return everything in one answer."
)  # yours to improve


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, Found]:
    """The chunk agent. Given the kDB root, it can also call find_quote, find_value, find_cell and check_pages."""
    return extraction_agent(model, Found, INSTRUCTIONS, root=root, settings=settings)


def chunks(document: Path, pages_per_chunk: int = 3):
    if document.suffix.lower() in SHEETS:
        return sheet_chunks(document)
    return pdf_chunks(document, pages_per_chunk)


def ingest(root: Path, document: Path, cfg: Config) -> Found:
    agent = make_agent(model_from(cfg), None, settings_from(cfg))
    found = Found()
    saved = root / "found" / f"{document.stem}.json"
    saved.parent.mkdir(parents=True, exist_ok=True)
    for chunk, prompt in chunks(document):
        where = chunk.sheet or f"pages {chunk.pages}"
        with capture_run_messages() as messages:
            try:
                guard.check(prompt, cfg.context)
                out = agent.run_sync(prompt, deps=chunk, usage_limits=UsageLimits(request_limit=150)).output
            except Exception as e:
                # One bad chunk should not end the whole run: note it, show why the model was sent back, move on.
                print(f"skipped {where}: {type(e).__name__}: {e}")
                retries = [p for m in messages for p in getattr(m, "parts", []) if isinstance(p, RetryPromptPart)]
                if retries:
                    print(f"  last reason it was sent back: {str(retries[-1].content)[:600]}")
                continue
        found.from_text += out.from_text
        found.from_cells += out.from_cells
        print(f"{where}: {len(out.from_text) + len(out.from_cells)} numbers")
        # Save after every chunk, so a crash keeps everything found so far.
        saved.write_text(found.model_dump_json(indent=1))
    write_pages(root, document, found)
    return found


# Which numbers go into the kDB, and under which page and name. The model names quantities in its own
# words, so each is matched by the names it tends to use. Everything else it found is skipped.
DH_NAMES = {"lower_limit": "lower_limit", "upper_limit": "upper_limit", "theta_offset": "dh_theta_offset",
            "dh_theta_offset": "dh_theta_offset", "alpha": "dh_alpha", "dh_alpha": "dh_alpha", "d": "dh_d",
            "dh_d": "dh_d", "a": "dh_a", "dh_a": "dh_a"}
DATASHEET_NAMES = {"max_permissible_torque": ("gearboxes", "max_output_torque"),
                   "gear_ratio": ("gearboxes", "gearhead_ratio"), "ratio": ("gearboxes", "gearhead_ratio"),
                   "holding_torque": ("motors", "holding_torque"),
                   "holding_torque_without_gearbox": ("motors", "holding_torque"),
                   "lead": ("motors", "lead")}
PAGE_TYPES = {"joints": "Joint", "gearboxes": "Gearbox", "motors": "Motor", "materials": "Material"}


def place(document: Path, item: Stated) -> tuple[str, str, str] | None:
    """The page folder, joint number and quantity name for one number, or None to skip it."""
    stem = document.stem.lower()
    joint = re.search(r"j(\d)", item.entity.lower())
    if stem.startswith("ar4-dh") and joint and item.name in DH_NAMES:
        return "joints", joint.group(1), DH_NAMES[item.name]
    if stem.startswith("ar4-motor-steps") and joint and item.name == "total_reduction":
        return "gearboxes", joint.group(1), "ratio"
    if stem.startswith("aluminum") and item.name == "density":
        return "materials", "aluminum", "density"
    if stem.startswith("petg") and item.name == "density":
        return "materials", "petg", "density"
    from_file = re.match(r"j(\d)-motor", stem)  # a datasheet: its joint comes from the file name, not the model
    if from_file and item.name in DATASHEET_NAMES:
        folder, name = DATASHEET_NAMES[item.name]
        return folder, from_file.group(1), name
    return None


def source_for(root: Path, document: Path, item, sid: str) -> dict | None:
    """The source entry for one number: a spreadsheet cell, or a quote on a PDF page with its bbox."""
    resource = f"/documents/{document.name}"
    if isinstance(item, CellValue):
        out = {"id": sid, "resource": resource, "cell": item.cell, "value": item.value}
        if item.sheet:
            out["sheet"] = item.sheet
        return out
    with pdfplumber.open(document) as pdf:
        boxes = find_quote(pdf.pages[item.page - 1], item.quote)
    if not boxes:
        return None
    # The annotated copy needs a highlight that matches this bbox, or okf-ground rejects the source.
    highlight(document, root / "annotated" / document.name, [(item.page, item.quote, sid, boxes[0])])
    return {"id": sid, "resource": resource, "page": item.page, "quote": item.quote, "bbox": boxes[0]}


def read_frontmatter(path: Path) -> dict:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {}
    return yaml.safe_load(text[4:text.index("\n---", 3)]) or {}


def write_pages(root: Path, document: Path, found: Found) -> None:
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    pages: dict[str, dict] = {}
    for item in found.from_cells + found.from_text:
        where = place(document, item)
        if where is None:
            continue
        folder, joint, name = where
        slug = joint if folder == "materials" else f"j{joint}"
        rel = f"{folder}/{slug}.md"
        if rel not in pages:
            fm = read_frontmatter(root / rel)
            fm.setdefault("type", PAGE_TYPES[folder])
            fm["title"] = {"joints": f"J{joint}", "gearboxes": f"J{joint} gearbox", "motors": f"J{joint} motor", "materials": {"aluminum": "Aluminum", "petg": "PETG"}.get(joint, joint)}[folder]
            if folder == "joints":
                fm.setdefault("parent", f"/links/link-{int(joint) - 1}.md")
                fm.setdefault("child", f"/links/link-{joint}.md")
            fm.setdefault("quantities", {})
            fm.setdefault("sources", [])
            pages[rel] = fm
        fm = pages[rel]
        where_in = item.cell if isinstance(item, CellValue) else f"p{item.page}"
        sid = re.sub(r"[^a-z0-9-]", "-", f"{document.stem}-{where_in}-{name}".lower())
        source = source_for(root, document, item, sid)
        if source is None:
            print(f"  not written, quote not found on its page: {rel} {name}")
            continue
        # A number found again replaces the old one, so a rerun does not leave duplicates.
        fm["sources"] = [s for s in fm["sources"] if s.get("id") != sid] + [source]
        fm["quantities"][name] = {"value": item.number, "unit": item.unit, "source": sid}
        fm["generated"] = {"by": "twin ingest", "at": now}

    for rel, fm in pages.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        # The body lists each quantity with a footnote to its source, so every source is cited.
        lines = [f"- {n}: {q['value']} {q['unit']}[^{q['source']}]" for n, q in fm["quantities"].items() if "source" in q]
        notes = [f"[^{s['id']}]: {s['resource']}, " + (f"{s.get('sheet', '')}!{s['cell']}" if "cell" in s else f"page {s['page']}")
                 for s in fm["sources"]]
        body = f"# {fm['title']}\n\n" + "\n".join(lines) + "\n\n" + "\n".join(notes) + "\n"
        path.write_text("---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True) + "---\n\n" + body,
                        encoding="utf-8")

    # index.md lists every page; log.md records what this run wrote, under today's date.
    listed = sorted(p.relative_to(root).as_posix() for p in root.glob("*/*.md")
                    if p.parent.name not in ("documents", "annotated", "found"))
    (root / "index.md").write_text("# AR4 kDB\n\n" + "".join(f"- [{r}]({r})\n" for r in listed), encoding="utf-8")
    log = root / "log.md"
    text = log.read_text(encoding="utf-8") if log.is_file() else "# Log\n"
    heading = f"## {now[:10]}"
    if heading not in text:
        text += f"\n{heading}\n\n"
    text += f"- ingest {document.name}: wrote {', '.join(sorted(pages)) or 'no pages'}\n"
    log.write_text(text, encoding="utf-8")

    # Check what was just written. The ar4 profile's rules run with the core rules.
    written = sorted(pages)
    if written:
        validate(root, pages=written).print(False)
        ground(root, pages=written).print(False)

def write_links(root: Path) -> None:
    """The Link pages: base (DH frame 0) and link-1 to link-6, each made of aluminum.

    Each link is modelled as a cube centered on its DH frame. Its edge is a formula over the kDB, a fifth of the
    upper arm's length (J2's DH a), so the size changes with the arm and has no number typed in by hand.
    Joint J1's parent is the base; joint n's parent is link n-1 and its child is link n.
    """
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    upper_arm = read_frontmatter(root / "joints" / "j2.md")["quantities"]["dh_a"]
    for stem in ["base"] + [f"link-{n}" for n in range(1, 7)]:
        title = "Base" if stem == "base" else f"Link {stem.split('-')[1]}"
        size = {"value": 0.2 * upper_arm["value"], "unit": upper_arm["unit"], "formula": "0.2 * /joints/j2.md#dh_a"}
        fm = {"type": "Link", "title": title, "material": "/materials/aluminum.md", "quantities": {"size": size},
              "generated": {"by": "twin links", "at": now}}
        path = root / "links" / f"{stem}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("---\n" + yaml.safe_dump(fm, sort_keys=False) + "---\n\n# " + title + "\n\n"
                        + f"- size: {size['value']} {size['unit']} = {size['formula']}\n", encoding="utf-8")
    old = root / "links" / "link-0.md"
    if old.exists():
        old.unlink()
    # J1 turns the base, so its parent is the base page.
    j1 = root / "joints" / "j1.md"
    j1.write_text(j1.read_text(encoding="utf-8").replace("/links/link-0.md", "/links/base.md"), encoding="utf-8")
    listed = sorted(p.relative_to(root).as_posix() for p in root.glob("*/*.md")
                    if p.parent.name not in ("documents", "annotated", "found"))
    (root / "index.md").write_text("# AR4 kDB\n\n" + "".join(f"- [{r}]({r})\n" for r in listed), encoding="utf-8")

def write_limits(root: Path, csv_name: str = "driver-values.csv") -> None:
    """Each Joint's velocity_limit, cited from the firmware CSV, and its effort_limit, as a formula.

    The CSV holds one row per joint: joint, value, unit, file, commit, line, key. The value is in column B.
    The effort limit is the gearbox's permitted output torque scaled by the pulley stage (total ratio over the
    gearhead's ratio). J5 has a lead screw and no gearhead, so its limit is the motor's holding torque times
    its total ratio.
    """
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    rows = list(csv.DictReader((root / "documents" / csv_name).open(encoding="utf-8")))
    for n, row in enumerate(rows, start=2):  # row 1 is the header, so the first joint is on row 2
        joint = row["joint"].lower()
        path = root / "joints" / f"{joint}.md"
        fm = read_frontmatter(path)
        sid = f"driver-values-b{n}-velocity-limit"
        fm["sources"] = [s for s in fm.get("sources", []) if s.get("id") != sid] + [
            {"id": sid, "resource": f"/documents/{csv_name}", "cell": f"B{n}", "value": row["value"]}]
        fm.setdefault("quantities", {})["velocity_limit"] = {"value": float(row["value"]), "unit": row["unit"],
                                                            "source": sid}
        gearbox = read_frontmatter(root / "gearboxes" / f"{joint}.md").get("quantities", {})
        motor = read_frontmatter(root / "motors" / f"{joint}.md").get("quantities", {})
        if "max_output_torque" in gearbox and "gearhead_ratio" in gearbox:
            torque = gearbox["max_output_torque"]
            formula = (f"/gearboxes/{joint}.md#max_output_torque * /gearboxes/{joint}.md#ratio"
                       f" / /gearboxes/{joint}.md#gearhead_ratio")
            value = torque["value"] * gearbox["ratio"]["value"] / gearbox["gearhead_ratio"]["value"]
        else:
            torque = motor["holding_torque"]
            formula = f"/motors/{joint}.md#holding_torque * /gearboxes/{joint}.md#ratio"
            value = torque["value"] * gearbox["ratio"]["value"]
        fm["quantities"]["effort_limit"] = {"value": value, "unit": torque["unit"], "formula": formula}
        fm["generated"] = {"by": "twin limits", "at": now}
        # Rewrite the body so the new source is cited too.
        lines = [f"- {k}: {q['value']} {q['unit']}" + (f"[^{q['source']}]" if "source" in q else f" = {q['formula']}")
                 for k, q in fm["quantities"].items()]
        notes = [f"[^{s['id']}]: {s['resource']}, " + (f"{s.get('sheet', '')}!{s['cell']}" if "cell" in s else f"page {s['page']}")
                 for s in fm["sources"]]
        body = f"# {fm['title']}\n\n" + "\n".join(lines) + "\n\n" + "\n".join(notes) + "\n"
        path.write_text("---\n" + yaml.safe_dump(fm, sort_keys=False, allow_unicode=True) + "---\n\n" + body,
                        encoding="utf-8")


def write_gripper(root: Path, csv_name: str = "gripper-values.csv") -> None:
    """The Gripper page: the values measured from Annin's gripper CAD and read from the gripper driver, cited from
    the CSV that records where each came from, and the three jaw quantities as formulas over them.

    jaw_stroke: each jaw rides a rack on the servo's pinion, so it travels the pinion's radius times the servo's turn.
    jaw_force: the servo's torque over the pinion's radius, shared by the two racks.
    jaw_speed: a full stroke within one refresh of the Arduino Servo library, the fastest the command can change.
    """
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    page = "/grippers/servo.md"
    rows = list(csv.DictReader((root / "documents" / csv_name).open(encoding="utf-8")))
    quantities, sources = {}, []
    for n, row in enumerate(rows, start=2):  # row 1 is the header
        sid = f"gripper-values-b{n}-{row['quantity'].replace('_', '-')}"
        sources.append({"id": sid, "resource": f"/documents/{csv_name}", "cell": f"B{n}", "value": row["value"]})
        quantities[row["quantity"]] = {"value": float(row["value"]), "unit": row["unit"], "source": sid}
    v = {k: q["value"] for k, q in quantities.items()}
    stroke = v["pinion_radius"] * (v["servo_open_angle"] - v["servo_closed_angle"]) * 3.141592653589793 / 180
    quantities["jaw_stroke"] = {"value": stroke, "unit": "mm", "formula":
        f"{page}#pinion_radius * ({page}#servo_open_angle - {page}#servo_closed_angle) * 3.141592653589793 / 180"}
    quantities["jaw_force"] = {"value": v["servo_torque"] * 9.80665 * 10 / (2 * v["pinion_radius"]), "unit": "N",
                               "formula": f"{page}#servo_torque * 9.80665 * 10 / (2 * {page}#pinion_radius)"}
    quantities["jaw_speed"] = {"value": stroke / (v["servo_refresh"] / 1000000), "unit": "mm/s",
                               "formula": f"{page}#jaw_stroke / ({page}#servo_refresh / 1000000)"}
    fm = {"type": "Gripper", "title": "Servo gripper", "material": "/materials/petg.md", "quantities": quantities,
          "sources": sources, "generated": {"by": "twin gripper", "at": now}}
    lines = [f"- {k}: {q['value']} {q['unit']}" + (f"[^{q['source']}]" if "source" in q else f" = {q['formula']}")
             for k, q in quantities.items()]
    notes = [f"[^{s['id']}]: {s['resource']}, !{s['cell']}" for s in sources]
    path = root / "grippers" / "servo.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("---\n" + yaml.safe_dump(fm, sort_keys=False) + "---\n\n# Servo gripper\n\n" + "\n".join(lines)
                    + "\n\n" + "\n".join(notes) + "\n", encoding="utf-8")
    listed = sorted(p.relative_to(root).as_posix() for p in root.glob("*/*.md")
                    if p.parent.name not in ("documents", "annotated", "found"))
    (root / "index.md").write_text("# AR4 kDB\n\n" + "".join(f"- [{r}]({r})\n" for r in listed), encoding="utf-8")