from dataclasses import dataclass, field
from pathlib import Path
import random
import re
import yaml
from prot_tensors.vocab import AA_1_TO_3, AA_3_TO_IDX, UNK_AA


@dataclass
class ProteinEntitySpec:
    id: str
    sequence: str
    cyclic: bool = False


@dataclass
class LigandEntitySpec:
    id: str
    ccd: str | None = None
    smiles: str | None = None


@dataclass
class StructureGroupSpec:
    id: str
    visibility: int = 1
    res_index: list[int] | None = None


@dataclass
class BindingTypeSpec:
    chain_id: str
    binding: str | list[int] | None = None
    not_binding: str | list[int] | None = None


@dataclass
class FileEntitySpec:
    path: str
    include_chains: list[str] = field(default_factory=list)
    structure_groups: list[StructureGroupSpec] = field(default_factory=list)
    binding_types: list[BindingTypeSpec] = field(default_factory=list)


@dataclass
class BondConstraintSpec:
    atom1: tuple[str, int, str]
    atom2: tuple[str, int, str]


@dataclass
class BoltzGenSpec:
    proteins: list[ProteinEntitySpec] = field(default_factory=list)
    ligands: list[LigandEntitySpec] = field(default_factory=list)
    files: list[FileEntitySpec] = field(default_factory=list)
    bonds: list[BondConstraintSpec] = field(default_factory=list)


def parse_res_index(value: int | str | list[int] | None) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple)):
        out: list[int] = []
        for x in value:
            out.extend(parse_res_index(x))
        return out
    out = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part:
            lo_s, hi_s = part.split("..", 1)
            if not lo_s.strip() or not hi_s.strip():
                raise ValueError(f"open-ended res_index not supported: {part!r}")
            out.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            out.append(int(part))
    return out


def parse_selector(value) -> str | list[int] | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "all":
        return "all"
    return parse_res_index(value)


def parse_design_sequence(seq_str: str) -> list[tuple[int, float]]:
    text = str(seq_str).strip()
    if text.isdigit():
        return [(UNK_AA, 1.0)] * int(text)
    if re.fullmatch(r"\d+\.\.\d+", text):
        low_s, high_s = text.split("..", 1)
        return [(UNK_AA, 1.0)] * int(high_s)
    tokens: list[tuple[int, float]] = []
    pos = 0
    pattern = re.compile(r"(\d+\.\.\d+|\d+|[A-Za-z]+)")
    for match in pattern.finditer(text):
        part = match.group(1)
        if ".." in part:
            _, high_s = part.split("..", 1)
            tokens.extend([(UNK_AA, 1.0)] * int(high_s))
        elif part.isdigit():
            tokens.extend([(UNK_AA, 1.0)] * int(part))
        else:
            for ch in part.upper():
                if ch in AA_1_TO_3:
                    tokens.append((AA_3_TO_IDX[AA_1_TO_3[ch]], 0.0))
                else:
                    tokens.append((UNK_AA, 1.0))
        pos = match.end()
    return tokens


def parse_design_sequence_mapped(
    seq_str: str, rng: random.Random | None = None
) -> tuple[list[tuple[int, float]], dict[int, int]]:
    rng = rng or random.Random()
    tokens: list[tuple[int, float]] = []
    spec_to_actual: dict[int, int] = {}
    spec_pos = 0
    pattern = re.compile(r"(\d+\.\.\d+|\d+|[A-Za-z]+)")
    for match in pattern.finditer(str(seq_str).strip()):
        part = match.group(1)
        if ".." in part:
            lo_s, hi_s = part.split("..", 1)
            lo, hi = int(lo_s), int(hi_s)
            new = [(UNK_AA, 1.0)] * rng.randint(lo, hi)
            spec_count = lo
        elif part.isdigit():
            new = [(UNK_AA, 1.0)] * int(part)
            spec_count = len(new)
        else:
            new = []
            for ch in part.upper():
                if ch in AA_1_TO_3:
                    new.append((AA_3_TO_IDX[AA_1_TO_3[ch]], 0.0))
                else:
                    new.append((UNK_AA, 1.0))
            spec_count = len(new)
        for k in range(spec_count):
            spec_to_actual[spec_pos + k + 1] = len(tokens) + k + 1
        spec_pos += spec_count
        tokens.extend(new)
    return tokens, spec_to_actual


def load_spec(path: str | Path) -> BoltzGenSpec:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    spec = BoltzGenSpec()

    entries = raw.get("sequences", raw.get("entities"))
    if entries is None:
        raise ValueError("spec must contain 'sequences' or 'entities'")

    for entry in entries:
        if "protein" in entry:
            p = entry["protein"]
            spec.proteins.append(
                ProteinEntitySpec(
                    id=str(p["id"]),
                    sequence=str(p["sequence"]),
                    cyclic=bool(p.get("cyclic", False)),
                )
            )
        elif "ligand" in entry:
            lig = entry["ligand"]
            spec.ligands.append(
                LigandEntitySpec(
                    id=str(lig["id"]),
                    ccd=lig.get("ccd"),
                    smiles=lig.get("smiles"),
                )
            )
        elif "file" in entry:
            f = entry["file"]
            include_chains: list[str] = []
            for inc in f.get("include", []):
                if "chain" in inc and "id" in inc["chain"]:
                    include_chains.append(str(inc["chain"]["id"]))

            sg_list: list[StructureGroupSpec] = []
            for sg_entry in f.get("structure_groups", []):
                g = sg_entry.get("group", sg_entry)
                sg_list.append(
                    StructureGroupSpec(
                        id=str(g["id"]),
                        visibility=int(g.get("visibility", 1)),
                        res_index=parse_res_index(g.get("res_index")),
                    )
                )

            bt_list: list[BindingTypeSpec] = []
            for bt_entry in f.get("binding_types", []):
                ch = bt_entry.get("chain", bt_entry)
                bt_list.append(
                    BindingTypeSpec(
                        chain_id=str(ch["id"]),
                        binding=parse_selector(ch.get("binding")),
                        not_binding=parse_selector(ch.get("not_binding")),
                    )
                )

            spec.files.append(
                FileEntitySpec(
                    path=str(f["path"]),
                    include_chains=include_chains,
                    structure_groups=sg_list,
                    binding_types=bt_list,
                )
            )

    for c_entry in raw.get("constraints", []):
        if "bond" in c_entry:
            b = c_entry["bond"]
            a1 = b["atom1"]
            a2 = b["atom2"]
            spec.bonds.append(
                BondConstraintSpec(
                    atom1=(str(a1[0]), int(a1[1]), str(a1[2])),
                    atom2=(str(a2[0]), int(a2[1]), str(a2[2])),
                )
            )

    return spec