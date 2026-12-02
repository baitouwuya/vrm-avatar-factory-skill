#!/usr/bin/env python3
"""Refresh the offline playbook from the canonical skill with the Python standard library.

The existing page supplies the graph layout, browser code, and comparison gallery.
--check reports stale sections and exits 1. --index selects a copy for testing.
The timestamp changes with the source snapshot and honors SOURCE_DATE_EPOCH.
"""

from __future__ import annotations

import argparse
import ast
import base64
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap

REPO = Path(__file__).resolve().parents[1]
SKILL = REPO / "skills" / "vrm-avatar-factory"
REPO_URL = "https://github.com/baitouwuya/vrm-avatar-factory-skill"
PAGES_URL = "https://baitouwuya.github.io/vrm-avatar-factory-skill/"
PLAYBOOK_VERSION = "v1.3.0"
QA_DOC = "references/02-invariants-and-qa-gates.md"
PLAYBOOK = "references/01-stage-playbook.md"
RECIPES = "references/03-recipes-and-specs.md"
TOOLS = "references/04-external-tools-setup.md"
EXAMPLE_SPEC = "templates/character_spec.example.json"
SOURCE_TYPES = {
    "references": {".md"}, "scripts": {".py", ".cs"}, "templates": {".json"},
    "config": {".json"}, "assets": {".png", ".jpg", ".jpeg", ".webp", ".svg"},
}
EXCLUDED_DIRS = {"__pycache__", "characters"}
LAYER_IDS = {
    "l0": "agent-reading-map", "l1": "agent-knowledge-pack",
    "l2a": "agent-l2-pitfalls-qa", "l2b": "agent-l2-recipes-tools",
    "l3": "agent-l3-deep-dives", "manifest": "agent-manifest",
    "ui": "ui-domain-json", "scripts": "bundled-scripts-json",
    "skill_extras": "bundled-skill-extras-json", "images": "bundled-images-json",
}
STAGE_CATEGORIES = {
    "Shared": "Core / Shared", "Stage 0": "Stage 0 · Base & Ref",
    "Stage 1": "Stage 1 · 3D Asset Gen", "Stage 2": "Stage 2 · Fit, Rig & VRM",
    "Stage 3": "Stage 3 · QA & Gates", "Stage 4": "Stage 4 · Warudo Runtime",
    "Helpers": "Helpers · Visual & Strip",
}
SCRIPT_STAGES = {
    "env_check": "Shared", "common": "Shared", "vrm_glb": "Shared",
    "skirt_physics": "Stage 2", "apply_cel_shader": "Stage 2", "underskirt_leg_textures": "Stage 2",
    "qa_high_contrast": "Stage 3", "stitch_contact_sheet": "Stage 3",
    "factory_safe_pose_runtime": "Stage 4",
}
DIVE_IDS = {
    "wig-head-fit-trilemma": "dd_wig_fit", "warudo-gravity-flip": "dd_warudo_gravity",
    "lateral-ears-cartilage": "dd_lateral_ears", "ahoge-and-ghost-sleeve": "dd_ahoge_sleeve",
    "aline-skirt-and-high-knee": "dd_aline_skirt", "oneshot-3x-speedup": "dd_oneshot_speed",
    "high-contrast-qa-and-hair-combing": "dd_high_contrast_watertight",
}
RECIPE_IDS = (
    ("vroid base", "vroid_sculpt"), ("oversized outerwear", "oversized"),
    ("fitted outfit", "fitted"), ("long curly hair", "long_hair"),
    ("long skirt", "aline_skirt"), ("skin parity", "skin"),
    ("long back-combed hair", "high_contrast_watertight"), ("chibi recipe", "chibi"),
)
HTML_SCRIPT = re.compile(
    r'^<script type="(?P<type>text/markdown|application/json)" id="(?P<id>[\w-]+)">\r?\n'
    r'(?P<body>.*?)^</script>', re.MULTILINE | re.DOTALL,
)
JSON_FENCE = re.compile(r"^```json[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
EXTRACT = '''import base64, json, re, sys
from pathlib import Path
page = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/index.html").read_text(encoding="utf-8")
for bid, key in (("bundled-scripts-json", "base64_utf8"), ("bundled-skill-extras-json", "base64")):
    block = re.search(rf'^<script type="application/json" id="{bid}">(.*?)^</' r'script>', page, re.M | re.S)
    for item in json.loads(block[1]):
        path = Path("vrm-avatar-factory") / item["rel_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(item[key]))'''


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_files(root: Path) -> tuple[dict[str, bytes], int]:
    paths = [root / "SKILL.md"]
    for directory, extensions in SOURCE_TYPES.items():
        for parent, folders, files in os.walk(root / directory):
            folders[:] = sorted(name for name in folders if name.casefold() not in EXCLUDED_DIRS
                                and not name.startswith(".") and not (Path(parent) / name).is_symlink())
            paths.extend(Path(parent) / name for name in files if Path(name).suffix.lower() in extensions
                         and not name.startswith("."))
    sources = {}
    newest = 0
    for path in sorted(paths, key=lambda file: file.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix()
        if name.casefold() == "config/env.json" or path.is_symlink() or not path.resolve().is_relative_to(root):
            continue
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            contents = stream.read()
            after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed while reading {name}")
        sources[name] = contents
        newest = max(newest, after.st_mtime_ns // 1_000_000_000)
    return sources, newest


def file_row(name: str, data: bytes) -> dict:
    return {"rel_path": name, "bytes": len(data), "lines": len(data.splitlines()), "sha256": sha256(data)}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def plain(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return " ".join(text.replace("**", "").replace("`", "").split())


def clipped(text: str, length: int = 250) -> str:
    return textwrap.shorten(plain(text), width=length, placeholder="…")


def cli_flags(tree: ast.Module) -> list[dict]:
    def value(expr):
        if expr is None:
            return None
        try:
            return ast.literal_eval(expr)
        except (ValueError, TypeError):
            return ast.unparse(expr)

    items = []
    calls = (node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument")
    for call in sorted(calls, key=lambda node: (node.lineno, node.col_offset)):
        flags = [arg.value for arg in call.args if isinstance(arg, ast.Constant)
                 and isinstance(arg.value, str) and arg.value.startswith("-")]
        if not flags:
            continue
        kws = {arg.arg: value(arg.value) for arg in call.keywords}
        default = kws.get("default", {"store_true": False, "store_false": True}.get(kws.get("action")))
        row = {"flags": flags, "default": default, "required": kws.get("required", False),
               "help": kws.get("help", "")}
        if "choices" in kws:
            row["choices"] = kws["choices"]
        if row not in items:
            items.append(row)
    return items


def script_rows(sources: dict[str, bytes]) -> list[dict]:
    scripts = []
    for name, data in sources.items():
        if not name.startswith("scripts/"):
            continue
        path = Path(name)
        script_id = re.sub(r"(?<!^)(?=[A-Z])", "_", path.stem).lower()
        match = re.match(r"stage([0-4])_", script_id)
        stage = f"Stage {match[1]}" if match else SCRIPT_STAGES.get(script_id, "Helpers")
        language = "python" if path.suffix.lower() == ".py" else "csharp"
        if language == "python":
            tree = ast.parse(data, filename=name)
            doc = ast.get_docstring(tree) or ""
            flags = cli_flags(tree)
        else:
            summary = re.search(r"<summary>(.*?)</summary>", data.decode("utf-8-sig"), re.S)
            doc = re.sub(r"(?m)^\s*///[ \t]?", "", summary[1]).strip() if summary else ""
            flags = []
        scripts.append(dict(file_row(name, data), id=script_id, filename=path.name,
                            source_path=f"skills/vrm-avatar-factory/{name}", language=language, stage=stage,
                            category=STAGE_CATEGORIES[stage], summary=clipped(doc.split("\n\n", 1)[0]) or path.name,
                            docstring=doc, cli_flags=flags, base64_utf8=base64.b64encode(data).decode("ascii")))
    script_ids = {entry["id"] for entry in scripts}
    if not scripts or len(script_ids) != len(scripts):
        raise ValueError("Missing scripts or duplicate script IDs")
    return scripts


def sections(markdown: str, level: int) -> list[tuple[str, str]]:
    # The canonical references use ATX headings and fenced code blocks.
    headings = re.compile(rf"^{re.escape('#' * level)}[ \t]+([^\n]+)\n", re.M)
    fences = [m.span() for m in re.finditer(r"^```[^\n]*\n.*?^```[ \t]*$", markdown, re.M | re.S)]
    starts = [m for m in headings.finditer(markdown) if not any(a <= m.start() < b for a, b in fences)]
    return [(m[1], markdown[m.end():starts[i + 1].start() if i + 1 < len(starts) else len(markdown)].strip())
            for i, m in enumerate(starts)]


def section(markdown: str, level: int, title: str) -> str:
    matches = [body for heading, body in sections(markdown, level) if title.casefold() in heading.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Expected one Markdown section containing {title!r}")
    return matches[0]


def table_rows(markdown: str, columns: int):
    for line in markdown.splitlines():
        if line.startswith("|") and line.endswith("|"):
            # Canonical table separators have surrounding whitespace. Bare |x| and \| are content.
            cells = re.split(r"\s+\|\s+", line[1:-1].strip())
            if len(cells) == columns and not all(re.fullmatch(r"[:\s-]+", cell) for cell in cells):
                yield [plain(cell) for cell in cells]


def recipe_cards(markdown: str, sources: dict[str, bytes]) -> list[dict]:
    rows = []
    for heading, body in sections(markdown, 2):
        title = plain(re.sub(r"^\d+\.\s*", "", heading))
        words = title.casefold().replace("-", " ")
        prefix = next((key for match, key in RECIPE_IDS if match.replace("-", " ") in words), slug(title))
        for index, block in enumerate(JSON_FENCE.finditer(body), 1):
            key = prefix if index == 1 else f"{prefix}_{index}"
            code = block[1].strip()
            json.loads(code)
            rules = [plain(line[2:]) for line in body[:block.start()].splitlines() if line.startswith("- ")]
            rows.append(dict(id=key, label=title if index == 1 else f"{title} ({index})", badge="Spec",
                             summary=clipped(body[:block.start()].split("\n\n", 1)[0]) or title,
                             bounds=[dict(k="Guidance", v=rule) for rule in rules[:4]], code=code))
    if not any(row["id"] == "physics" for row in rows):
        example = json.loads(sources[EXAMPLE_SPEC])
        rows.append(dict(id="physics", label="SpringBone physics", badge="Spec template",
                         summary="Physics values from the canonical character spec example.", bounds=[],
                         code=json.dumps({"physics_spec": example["physics_spec"]}, ensure_ascii=False, indent=2)))
    return rows


def dive_cards(docs: dict[str, str], previous: list[dict]) -> list[dict]:
    old = {row["id"]: row for row in previous}
    dives = []
    for name, markdown in docs.items():
        if not name.startswith("references/deep-dives/"):
            continue
        stem = Path(name).stem
        identifier = DIVE_IDS.get(stem, "dd_" + slug(stem))
        title, _, body = markdown.partition("\n")
        intro = body.strip().split("\n\n", 1)[0]
        chapters = sections(markdown, 2)
        entry = old.get(identifier, {})
        dives.append(dict(id=identifier, source=name, title=plain(title.removeprefix("# ")),
                          rounds=f"{len(chapters)} sections", stage_tag=entry.get("stage_tag", "Deep dive"),
                          nodes=entry.get("nodes", ["flow_fit_strip", "flow_qa"]), summary=clipped(intro),
                          when_to_open=plain(intro), formula=f"See {name} in the L3 reading pack.",
                          iterations=[dict(step=plain(heading), detail=clipped(content.split("```", 1)[0], 500))
                                      for heading, content in chapters]))
    return dives


def tool_cards(markdown: str, previous: list[dict]) -> list[dict]:
    old = {row["url"]: row for row in previous}
    old_by_name = {row["name"]: row for row in previous}
    rows = table_rows(markdown, 7)
    is_seven = bool(rows)
    if not rows:
        rows = table_rows(markdown, 6)
    tools = []
    for row in rows:
        if is_seven:
            name, stage, required, install_mode, version, purpose, link_text = row
        else:
            name, stage, required, version, purpose, link_text = row
            install_mode = ""
        urls = re.findall(r"https?://[^\s)>,]+", link_text)
        if not urls:
            continue
        url, *alternates = urls
        entry = old.get(url) or old_by_name.get(name, {})
        role_text = f"{purpose} [{install_mode}]" if install_mode else purpose
        tools.append(dict(id=entry.get("id", slug(name)), name=name, role=role_text, stages=stage,
                          tested=version, required=required.startswith("Required"), accent=entry.get("accent", "blue"),
                          url=url, url_label=url, alt_url=alternates[0] if alternates else None,
                          alt_label=alternates[0] if alternates else None))
    return tools


def refresh_ui(ui: dict, docs: dict[str, str], sources: dict[str, bytes], scripts: list[dict]) -> dict:
    qa = docs[QA_DOC]
    invariants = {row["id"]: row for row in ui["invariants"]}
    pitfalls = {row["id"]: row for row in ui["pitfalls"]}
    ui["invariants"] = []
    for number, title, principle, gate in table_rows(section(qa, 2, "Garment-Agnostic Invariants"), 4):
        match = re.fullmatch(r"Inv\s+(\d+)", number, re.I)
        if match:
            entry = invariants[f"inv{int(match[1])}"]
            entry.update(en_title=title, summary=clipped(principle), principle=principle, gate=gate)
            ui["invariants"].append(entry)
    ui["pitfalls"] = []
    for number, name, cause, signal, fix in table_rows(section(qa, 2, "Root-Cause Failure Modes"), 5):
        match = re.fullmatch(r"PF\s*(\d+)", number, re.I)
        if match:
            identifier = f"pf{int(match[1])}"
            entry = pitfalls.get(identifier, {"id": identifier, "invariant": "inv4", "invariant_label": "Invariant 04"})
            entry.update(name=name, symptom=signal, root_cause=cause, signal=signal, fix=fix)
            ui["pitfalls"].append(entry)
    ui["deep_dives"] = dive_cards(docs, ui["deep_dives"])
    ui["required_tools"] = tool_cards(docs[TOOLS], ui["required_tools"])
    ui["recipes"] = recipe_cards(docs[RECIPES], sources)
    ui["scripts_index"] = [{k: v for k, v in row.items() if k not in {"base64_utf8", "docstring"}} for row in scripts]
    if not ui["invariants"] or not ui["pitfalls"] or not ui["recipes"] or not ui["required_tools"]:
        raise ValueError("Canonical reference tables or recipes could not be read")

    export = section(qa, 2, "Garment & Export Invariants")
    long_skirt = section(export, 3, "Long-skirt physics").split("\n- ")
    skirt_gates = [plain(line.lstrip("- ")) for line in long_skirt if line.strip()]
    materials = section(export, 3, "Post-export lookdev")
    lookdev_gates = [f"{key}. {details}" for key, details in table_rows(materials, 2) if key.startswith("lookdev.")]
    release = plain(section(qa, 2, "Stage 3 Release Gates").split("\n\n", 1)[0])
    if not skirt_gates or len(lookdev_gates) != 2 or "qa_report.passed" not in release:
        raise ValueError("Canonical V5, lookdev, or release contracts are missing from the QA reference")

    stage_cards = {row["id"]: row for row in ui["stages"] + ui["flow_nodes"]}
    for identifier in ("stage2b", "flow_rig_physics"):
        stage_cards[identifier].update(
            summary="Normalized VRM 1.0 export, root-inclusive clearance, and long-skirt V5.",
            principle=" ".join(skirt_gates), gates=skirt_gates,
        )
    stage_cards["flow_rig_physics"].update(exec_tip="Validate physics on the normalized export.", watchouts=skirt_gates)
    stage_cards["flow_mtoon_skin"].update(
        summary="Optional lossless MToon 1.0 cel shading and anatomical leg-cavity cleanup.",
        principle=" ".join(lookdev_gates), gates=lookdev_gates, watchouts=lookdev_gates,
        exec_tip="Apply cel shading before leg cleanup and publish the validated VRM hash.",
    )
    for identifier in ("stage3", "flow_qa"):
        stage = stage_cards[identifier]
        stage["gates"] = [release, *[gate for gate in stage["gates"] if gate != release and "qa_report.passed" not in gate]]
        if "exec_tip" in stage:
            stage["exec_tip"] = release
    deliver_card = stage_cards["flow_deliver"]
    deliver_card["gates"] = [release, *[gate for gate in deliver_card["gates"] if gate != release and "qa_report.passed" not in gate]]
    deliver_card["exec_tip"] = (
        "Direct delivery once Stage 3 qa_report.json confirms passed=true and qa_complete=true for the exact vrm_sha256 "
        "(Stage 4 Warudo recording is optional and Windows-only)."
    )
    warudo_summary = "Optional single-avatar Warudo capture (Windows only). Choose dual-camera studio or 1920×1080 centered open stage."
    for identifier in ("stage4", "flow_warudo"):
        stage = stage_cards[identifier]
        stage.update(summary=warudo_summary,
                     inputs=["Stage 3-approved VRM with matching qa_report.json SHA-256"],
                     outputs=["Showcase MP4 or centered stage MP4 and contact sheet", "Optional center-stage scene JSON"])
    stage_cards["flow_warudo"]["exec_tip"] = "Optional (Windows only): use --scene-only to review center-stage JSON; add --install to deploy."

    additions = {
        "stage2b": ("vrm_glb", "skirt_physics", "apply_cel_shader", "underskirt_leg_textures"),
        "flow_rig_physics": ("vrm_glb", "skirt_physics"),
        "flow_mtoon_skin": ("apply_cel_shader", "underskirt_leg_textures"),
        "stage3": ("vrm_glb", "skirt_physics", "underskirt_leg_textures"),
        "flow_qa": ("vrm_glb", "skirt_physics", "underskirt_leg_textures"),
        "stage4": ("stage4_center_stage",), "flow_warudo": ("stage4_center_stage",),
        "inv4": ("vrm_glb", "underskirt_leg_textures"), "inv5": ("vrm_glb", "skirt_physics"),
    }
    script_ids = {row["id"] for row in scripts}
    recipe_ids = {row["id"] for row in ui["recipes"]}
    for card in (*ui["stages"], *ui["flow_nodes"], *ui["invariants"]):
        identifier = card["id"]
        card["scripts"] = list(dict.fromkeys([*card["scripts"], *additions.get(identifier, ())]))
        unknown_scripts = set(card["scripts"]) - script_ids
        if unknown_scripts:
            raise ValueError(f"Unknown scripts in {identifier}: {sorted(unknown_scripts)}")
        if card.get("recipe_key") and card["recipe_key"] not in recipe_ids:
            raise ValueError(f"Unknown recipe in {identifier}: {card['recipe_key']}")
    return ui


def blocks(page: str) -> dict:
    by_id = {}
    for match in HTML_SCRIPT.finditer(page):
        identifier = match["id"]
        if identifier in by_id:
            raise ValueError(f"Duplicate script block {identifier}")
        by_id[identifier] = match
    missing = set(LAYER_IDS.values()) - by_id.keys()
    if missing:
        raise ValueError(f"Missing HTML payload markers: {sorted(missing)}")
    return {key: by_id[identifier] for key, identifier in LAYER_IDS.items()}


def replace_bodies(page: str, replacements: dict[str, str]) -> str:
    located = blocks(page)
    newline = "\r\n" if "\r\n" in page else "\n"
    patches = []
    for key, content in replacements.items():
        start, end = located[key].span("body")
        patches.append((start, end, (content.rstrip("\n") + "\n").replace("\n", newline)))
    for start, end, body in sorted(patches, reverse=True):
        page = page[:start] + body + page[end:]
    return page


def json_body(value, *, indent=None) -> str:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=indent,
                      separators=(",", ":") if indent is None else None)
    return text.translate(str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026",
                                        "\u2028": r"\u2028", "\u2029": r"\u2029"}))


def markdown_body(text: str) -> str:
    # Markdown is script raw text. Escape tokens that can end it or change the tokenizer state.
    return re.sub(r"<(?=/script(?=[\s/>])|!--)", "&lt;", text, flags=re.I)


def make_packs(docs: dict[str, str], sources: dict[str, bytes], dives: list[dict], scripts: list[dict]) -> dict[str, str]:
    diagnosis = (QA_DOC, "references/self-audit-and-emergence.md")
    tool_docs = [name for name in docs if name.startswith("references/") and name not in diagnosis
                 and not name.startswith("references/deep-dives/")]
    core = docs["SKILL.md"]
    # Keep the routing guide's inventory count tied to the bundled source files.
    python_count = sum(row["language"] == "python" for row in scripts)
    core = re.sub(r"(?im)^(## .*Integrated Executable Scripts.*?)\b\d+(?= Python Scripts)",
                  lambda match: match[1] + str(python_count), core)

    def joined(paths):
        return "\n\n---\n\n".join(f"Source `{name}`\n\n{docs[name].strip()}" for name in paths)

    inventory = ["## Canonical script inventory", "", "| File | Stage | Lines | SHA-256 |", "| --- | --- | ---: | --- |"]
    inventory.extend(f"| `{row['rel_path']}` | {row['stage']} | {row['lines']} | `{row['sha256']}` |" for row in scripts)
    examples = [f"## `{name}`\n\n```json\n{data.decode('utf-8-sig').strip()}\n```"
                for name, data in sources.items() if name.startswith("templates/")]
    dive_docs = [f"## [L3-{index}] {dive['title']}\n\nSource `{dive['source']}`\n\n{docs[dive['source']].strip()}"
                 for index, dive in enumerate(dives, 1)]
    return {
        "l1": markdown_body("# [L1] Skill routing guide\n\n" + core),
        "l2a": markdown_body("# [L2-A] QA gates and diagnosis\n\n" + joined(diagnosis)),
        "l2b": markdown_body("\n\n".join(["# [L2-B] Stage playbook, specs and tools", joined(tool_docs),
                                           *examples, "\n".join(inventory)])),
        "l3": markdown_body("# [L3] Symptom-triggered guides\n\n" + "\n\n---\n\n".join(dive_docs)),
    }


def measure(page: str, dives: list[dict]) -> dict:
    tags = blocks(page)

    def line(offset):
        return page.count("\n", 0, offset) + 1

    layers = {key: {"start_line": line(tag.start()), "end_line": line(tag.end()),
                    "bytes": len(tag[0].encode("utf-8"))}
              for key, tag in tags.items()}
    deep = tags["l3"]
    anchors = list(re.finditer(r"^## \[L3-(\d+)\] ", deep["body"], re.M))
    if [int(anchor[1]) for anchor in anchors] != list(range(1, len(dives) + 1)):
        raise ValueError("The L3 map does not match the source guides")
    starts = [line(deep.start("body") + anchor.start()) for anchor in anchors]
    ends = [value - 1 for value in [*starts[1:], layers["l3"]["end_line"]]]
    return dict(stop_reading_at_line=layers["manifest"]["end_line"] + 1,
                total_lines=page.count("\n") + int(not page.endswith("\n")), layers=layers,
                l3_deep_dives={row["id"]: {"start_line": start, "end_line": end}
                               for row, start, end in zip(dives, starts, ends)})


def reading_map(layout: dict, dives: list[dict], script_count: int, image_count: int, manifest: dict) -> str:
    short_sha = manifest["source_sha256"][:12]
    header = ["# [L0] Progressive reading map", "",
              f"Playbook version: `{PLAYBOOK_VERSION}` (schema `{manifest['schema_version']}`, snapshot `{short_sha}`, updated `{manifest['generated_at']}`).",
              f"Upstream repository: {REPO_URL} · Live playbook: {PAGES_URL}",
              f"The page embeds {script_count} scripts, {manifest['file_count']} canonical skill files, and {image_count} comparison images.",
              f"Stop reading at line L{layout['stop_reading_at_line']:04d} for the agent reference.", "",
              "| Layer | HTML ID | Exact lines | Size | Content |", "| --- | --- | --- | ---: | --- |"]
    labels = {
        "l0": ("L0", "Reading routes"), "l1": ("L1", "Skill routing guide"),
        "l2a": ("L2-A", "QA gates and diagnosis"), "l2b": ("L2-B", "Stage playbook, specs and tools"),
        "l3": ("L3", "Symptom-triggered guides"), "manifest": ("JSON", "Source and verification manifest"),
        "ui": ("Skip", "Browser metadata"), "scripts": ("Skip", "Script downloads"),
        "skill_extras": ("Skip", "Companion skill docs, configs & assets"), "images": ("Skip", "Gallery"),
    }
    for key, (label, purpose) in labels.items():
        row = layout["layers"][key]
        header.append(f"| {label} | `#{LAYER_IDS[key]}` | `L{row['start_line']:04d}-L{row['end_line']:04d}` | "
                      f"{row['bytes'] / 1024:.1f} KiB | {purpose} |")
    header.extend(["", "## Deep-dive routes", "", "| Guide | Exact lines | When to read |", "| --- | --- | --- |"])
    for dive in dives:
        row = layout["l3_deep_dives"][dive["id"]]
        title = dive["title"].replace("|", r"\|")
        trigger = dive["summary"].replace("|", r"\|")
        header.append(f"| {title} | `L{row['start_line']:04d}-L{row['end_line']:04d}` | {trigger} |")
    header.extend(["", "## Extract the scripts", "", "```python", EXTRACT, "```"])
    return markdown_body("\n".join(header))


def refresh_visible_metadata(page: str, ui: dict, script_count: int, image_count: int, manifest: dict) -> str:
    tags = blocks(page)
    start, end = tags["manifest"].end(), tags["ui"].start()
    chrome = page[start:end]
    short_sha = manifest["source_sha256"][:12]
    build_date = manifest["generated_at"][:10]
    for elem_id, val in (
        ("html-version-badge", f"Distill · {PLAYBOOK_VERSION}"),
        ("toc-version-label", PLAYBOOK_VERSION),
        ("provenance-version", PLAYBOOK_VERSION),
        ("provenance-hash", short_sha),
        ("provenance-date", build_date),
    ):
        chrome = re.sub(rf'(<(?:span|code|strong)[^>]*id="{elem_id}"[^>]*>)[^<]*(</(?:span|code|strong)>)',
                        lambda m, v=val: m[1] + v + m[2], chrome)
    for anchor, count in {
        "invariants": len(ui["invariants"]), "pipeline": len(ui["stages"]), "pitfalls": len(ui["pitfalls"]),
        "deep-dives": len(ui["deep_dives"]), "recipes": len(ui["recipes"]), "gallery": image_count,
        "tools": len(ui["required_tools"]), "script-vault": script_count,
    }.items():
        chrome, matches = re.subn(rf'(href="#{anchor}"><span>.*?</span><span class="toc-count">)\d+',
                                  lambda m: m[1] + str(count), chrome)
        if matches != 1:
            raise ValueError(f"Expected one table-of-contents count for {anchor}")
    counts = {
        r"\d+(?= 份(?:可运行生产脚本|脚本|核心脚本|原码直装|核心 Python / C# 脚本)| 个脚本 \(\.zip\))": script_count,
        r"\d+(?= 张(?:实证|关键阶段内嵌 WebP))": image_count,
        r"\d+(?= 类高频缺陷)": len(ui["pitfalls"]),
        r"\d+(?= 条(?:跨款式通用|不变量|核心规律))": len(ui["invariants"]),
        r"\d+(?= 阶段(?:卡片)?(?:</div>|流程</h2>))": len(ui["stages"]),
    }
    for pattern, count in counts.items():
        chrome = re.sub(pattern, str(count), chrome)
    chrome = re.sub(r"(Everything below is Human Browser CSS, DOM, JS &) [\d.]+ MB (Base64 Payloads)", r"\1 \2", chrome)
    chrome = chrome.replace("3 行 Python", "Python")
    newline = "\r\n" if "\r\n" in page else "\n"
    chrome, matches = re.subn(r'(<pre id="py-extract-code"[^>]*>).*?(</pre>)',
                              lambda m: m[1] + html.escape(EXTRACT).replace("\n", newline) + m[2], chrome, flags=re.S)
    if matches != 1:
        raise ValueError("Expected the script extraction example")
    return page[:start] + chrome + page[end:].replace("已复制 Python 3 行自提取命令", "已复制 Python 提取命令")


def image_inventory(images: dict) -> list[dict]:
    rows = []
    for image in images.values():
        header, data = image["data_uri"].split(",", 1)
        if header != "data:image/webp;base64":
            raise ValueError(f"Invalid gallery data URI for {image['key']}")
        raw = base64.b64decode(data, validate=True)
        if not raw.startswith(b"RIFF") or raw[8:12] != b"WEBP":
            raise ValueError(f"Invalid gallery WebP for {image['key']}")
        rows.append({**{key: image[key] for key in ("key", "stage", "title", "width", "height")},
                     "webp_bytes": len(raw), "sha256": sha256(raw)})
    return rows


def build_manifest(previous: dict, ui: dict, docs: dict[str, str], files: list[dict],
                   images: list[dict], newest_source: int) -> dict:
    snapshot = sha256(json.dumps(files, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch is not None:
        generated_at = datetime.fromtimestamp(int(epoch), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elif snapshot == previous.get("source_sha256"):
        generated_at = previous["generated_at"]
    else:
        generated_at = datetime.fromtimestamp(newest_source, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Retain the original field names used by manifest consumers wherever the schema matches.
    old_stage_keys = ("id", "code", "title", "en_title", "inputs", "outputs", "gates", "invariants", "scripts", "image_key")
    old_invariant_keys = ("id", "code", "title", "en_title", "gate", "targets", "scripts")
    old_pitfall_keys = ("id", "name", "root_cause", "signal", "fix", "invariant")
    old_node_keys = ("id", "step", "code", "title", "exec_mode", "exec_badge", "exec_tip", "watchouts", "gates")
    old_dive_keys = ("id", "title", "rounds", "nodes", "when_to_open", "formula", "source")
    old_tool_keys = ("id", "name", "stages", "required", "tested", "role", "url", "alt_url")

    def pick(rows, keys):
        return [{key: row[key] for key in keys} for row in rows]

    manifest = dict(previous)
    qa_trinity = dict(manifest["high_contrast_qa_trinity"])
    qa_trinity.update(renderer="scripts/qa_high_contrast.py", stitcher="scripts/stitch_contact_sheet.py",
                      auto_invoked_by="scripts/stage3_qa.py", reference=QA_DOC)
    bounds = section(docs[QA_DOC], 2, "Empirical Numeric Bounds")
    fast_path = dict(manifest["fast_path_playbook"])
    playbook_outline, _, _ = docs[PLAYBOOK].partition("\n## 2.")
    fast_path.update(reference=PLAYBOOK,
                     golden_rules=[plain(line) for line in playbook_outline.splitlines() if line.startswith(("- ", "> "))])
    manifest.update(
        schema_version="1.3.0", playbook_version=PLAYBOOK_VERSION,
        repository=REPO_URL, pages_url=PAGES_URL,
        generated_at=generated_at, source_sha256=snapshot,
        source_root="skills/vrm-avatar-factory", file_count=len(files), file_index=files,
        high_contrast_qa_trinity=qa_trinity, fast_path_playbook=fast_path,
        stages=pick(ui["stages"], old_stage_keys), invariants=pick(ui["invariants"], old_invariant_keys),
        pitfalls=pick(ui["pitfalls"], old_pitfall_keys),
        empirical_bounds={name: {"bound": bound, "notes": notes}
                          for name, bound, notes in table_rows(bounds, 3) if name != "Metric / Parameter"},
        execution_dag=pick(ui["flow_nodes"], old_node_keys), deep_dives_index=pick(ui["deep_dives"], old_dive_keys),
        required_tools=pick(ui["required_tools"], old_tool_keys),
        scripts_index=ui["scripts_index"], script_count=len(ui["scripts_index"]), images_index=images, image_count=len(images),
    )
    return manifest


def skill_extra_rows(sources: dict[str, bytes]) -> list[dict]:
    rows = []
    for name, data in sources.items():
        if name.startswith("scripts/"):
            continue
        rows.append({
            "rel_path": name,
            "bytes": len(data),
            "sha256": sha256(data),
            "base64": base64.b64encode(data).decode("ascii"),
        })
    return rows


def refresh(page: str, source_root: Path = SKILL) -> tuple[str, dict]:
    tags = blocks(page)
    previous = json.loads(tags["manifest"]["body"])
    ui = json.loads(tags["ui"]["body"])
    images = image_inventory(json.loads(tags["images"]["body"]))
    sources, newest = source_files(source_root.resolve())
    docs = {name: data.decode("utf-8-sig").replace("\r\n", "\n") for name, data in sources.items()
            if name.endswith(".md")}
    scripts = script_rows(sources)
    skill_extras = skill_extra_rows(sources)
    ui = refresh_ui(ui, docs, sources, scripts)
    files = [file_row(name, data) for name, data in sources.items()]
    manifest = build_manifest(previous, ui, docs, files, images, newest)
    dives = ui["deep_dives"]
    bodies = make_packs(docs, sources, dives, scripts)
    bodies.update(ui=json_body(ui), scripts=json_body(scripts), skill_extras=json_body(skill_extras), l0="")
    page = refresh_visible_metadata(page, ui, len(scripts), len(images), manifest)
    baseline = replace_bodies(page, bodies)
    # The map describes its own bytes and the manifest's lines. Iterate to a stable layout.
    layout = measure(baseline, dives)
    for _ in range(12):
        manifest["ai_reading_map"] = layout
        result = replace_bodies(baseline, {
            "manifest": json_body(manifest, indent=2), "l0": reading_map(layout, dives, len(scripts), len(images), manifest),
        })
        measured = measure(result, dives)
        if measured == layout:
            return result, manifest
        layout = measured
    raise ValueError("The generated reading map did not converge")


def changed_sections(before: str, after: str) -> list[str]:
    old, new = blocks(before), blocks(after)
    changed = [identifier for key, identifier in LAYER_IDS.items() if old[key]["body"] != new[key]["body"]]
    if replace_bodies(before, {key: "" for key in old}) != replace_bodies(after, {key: "" for key in new}):
        changed.append("HTML labels and extraction example")
    return changed


def atomic_update(path: Path, before: bytes, after: bytes) -> None:
    # A failed refresh must leave a complete old page available to offline and Pages readers.
    mode = path.stat().st_mode
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            staged = Path(stream.name)
            stream.write(after)
        staged.chmod(mode)
        if path.read_bytes() != before:
            raise ValueError(f"The page changed during refresh: {path}")
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check without writing and return 1 when the page is stale")
    parser.add_argument("--index", type=Path, default=REPO / "docs" / "index.html", help="HTML page or an isolated copy")
    args = parser.parse_args(argv)
    try:
        path = args.index.resolve(strict=True)
        original = path.read_bytes()
        page = original.decode("utf-8")
        updated, manifest = refresh(page)
        counts = f"{manifest['script_count']} scripts, {manifest['file_count']} canonical files"
        if page == updated:
            print(f"Current {path} ({counts})")
            return 0
        if args.check:
            print(f"Stale {path} ({counts})")
            print("Changed sections: " + ", ".join(changed_sections(page, updated)))
            return 1
        atomic_update(path, original, updated.encode("utf-8"))
        print(f"Refreshed {path} ({counts})")
        return 0
    except (OSError, ValueError, KeyError, SyntaxError) as exc:
        print(f"Refresh failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
