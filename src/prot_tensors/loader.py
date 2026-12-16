from pathlib import Path
import gemmi


def load_structure(
    path: str | Path,
    chains: list[str] | None = None,
) -> list[tuple[str, gemmi.ResidueSpan]]:
    structure = gemmi.read_structure(str(path))
    if len(structure) == 0:
        raise ValueError(f"No models found in {path}")
    model = structure[0]
    allowed = set(chains) if chains is not None else None
    result: list[tuple[str, gemmi.ResidueSpan]] = []
    for chain in model:
        if allowed is not None and chain.name not in allowed:
            continue
        poly = chain.get_polymer()
        if len(poly) == 0:
            continue
        poly_type = poly.check_polymer_type()
        if poly_type not in (
            gemmi.PolymerType.PeptideL,
            gemmi.PolymerType.PeptideD,
        ):
            continue
        result.append((chain.name, poly))
    return result