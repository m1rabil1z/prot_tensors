import random
from pathlib import Path
import torch
from prot_tensors.conditioning import (
    compute_binding_type,
    compute_ss_conditioning,
    compute_structure_group_conditioning,
)
from prot_tensors.featurize import _encode_atom_name
from prot_tensors.loader import load_structure
from prot_tensors.spec import (
    BindingTypeSpec,
    BoltzGenSpec,
    StructureGroupSpec,
    load_spec,
    parse_design_sequence_mapped,
)
from prot_tensors.vocab import (
    AA_3_TO_IDX,
    ATOM14_BACKBONE,
    ATOM14_VIRTUAL_COUNTS,
    ELEMENT_TO_IDX,
    IDX_TO_ATOM_NAMES,
    UNK_AA,
    UNK_ELEMENT,
)


def _append_atom14_virtual_residue(
    r_idx: int,
    token_idx: int,
    atom_coords: list[list[float]],
    atom_elements: list[int],
    atom_charges: list[float],
    atom_name_chars: list[list[int]],
    atom_resolved_mask: list[float],
    atom_to_token: list[int],
    atom_lookup: dict[tuple[str, int, str], int],
    chain_id: str,
    res_num: int,
    backbone_coords: dict[str, list[float]] | None = None,
) -> tuple[int, int]:
    start_atom = len(atom_coords)
    bb = backbone_coords or {name: [0.0, 0.0, 0.0] for name in ATOM14_BACKBONE}
    n_pos = bb.get("N", [0.0, 0.0, 0.0])
    o_pos = bb.get("O", [0.0, 0.0, 0.0])
    n_count, o_count = ATOM14_VIRTUAL_COUNTS.get(r_idx, (0, 0))

    for name in ATOM14_BACKBONE:
        pos = bb.get(name, [0.0, 0.0, 0.0])
        el = "C" if name in ("CA", "C") else name
        atom_coords.append(list(pos))
        atom_elements.append(ELEMENT_TO_IDX.get(el, UNK_ELEMENT))
        atom_charges.append(0.0)
        atom_name_chars.append(_encode_atom_name(name))
        atom_resolved_mask.append(1.0 if backbone_coords is not None else 0.0)
        atom_to_token.append(token_idx)
        atom_lookup[(chain_id, res_num, name)] = len(atom_coords) - 1

    side_slots = 14 - len(ATOM14_BACKBONE)
    virtual_total = n_count + o_count
    real_side_slots = max(0, side_slots - virtual_total)

    for s in range(real_side_slots):
        sname = f"SC{s + 1}"
        atom_coords.append([0.0, 0.0, 0.0])
        atom_elements.append(UNK_ELEMENT)
        atom_charges.append(0.0)
        atom_name_chars.append(_encode_atom_name(sname))
        atom_resolved_mask.append(0.0)
        atom_to_token.append(token_idx)

    for _ in range(n_count):
        atom_coords.append(list(n_pos))
        atom_elements.append(UNK_ELEMENT)
        atom_charges.append(0.0)
        atom_name_chars.append(_encode_atom_name("VN"))
        atom_resolved_mask.append(0.0)
        atom_to_token.append(token_idx)

    for _ in range(o_count):
        atom_coords.append(list(o_pos))
        atom_elements.append(UNK_ELEMENT)
        atom_charges.append(0.0)
        atom_name_chars.append(_encode_atom_name("VO"))
        atom_resolved_mask.append(0.0)
        atom_to_token.append(token_idx)

    return start_atom, start_atom + 2


def _append_fixed_residue_atoms(
    r_idx: int,
    token_idx: int,
    atom_coords: list[list[float]],
    atom_elements: list[int],
    atom_charges: list[float],
    atom_name_chars: list[list[int]],
    atom_resolved_mask: list[float],
    atom_to_token: list[int],
    atom_lookup: dict[tuple[str, int, str], int],
    chain_id: str,
    res_num: int,
) -> tuple[int, int]:
    n_atom = c_atom = -1
    for name in IDX_TO_ATOM_NAMES.get(r_idx, list(ATOM14_BACKBONE)):
        atom_coords.append([0.0, 0.0, 0.0])
        atom_elements.append(ELEMENT_TO_IDX.get(name[0], UNK_ELEMENT))
        atom_charges.append(0.0)
        atom_name_chars.append(_encode_atom_name(name))
        atom_resolved_mask.append(0.0)
        atom_to_token.append(token_idx)
        idx = len(atom_coords) - 1
        atom_lookup[(chain_id, res_num, name)] = idx
        if name == "N":
            n_atom = idx
        elif name == "C":
            c_atom = idx
    return n_atom, c_atom


def build_from_spec(
    spec: BoltzGenSpec, base_dir: Path | None = None, seed: int | None = None
) -> dict[str, torch.Tensor]:
    rng = random.Random(seed)
    spec_pos_maps: dict[str, dict[int, int]] = {}
    res_types: list[list[float]] = []
    residue_indices: list[int] = []
    asym_ids: list[int] = []
    entity_ids: list[int] = []
    design_flags: list[float] = []
    chain_names: list[str] = []

    atom_coords: list[list[float]] = []
    atom_elements: list[int] = []
    atom_charges: list[float] = []
    atom_name_chars: list[list[int]] = []
    atom_resolved_mask: list[float] = []
    atom_to_token: list[int] = []

    token_bond_edges: list[tuple[int, int]] = []
    atom_bond_edges: list[tuple[int, int]] = []

    atom_lookup: dict[tuple[str, int, str], int] = {}
    chain_token_indices: dict[str, list[int]] = {}
    chain_nc_atoms: dict[str, tuple[int, int]] = {}

    all_binding_specs: list[BindingTypeSpec] = []
    all_sg_specs: list[StructureGroupSpec] = []

    next_asym_id = 0
    next_entity_id = 0
    token_cursor = 0

    for file_spec in spec.files:
        fpath = Path(file_spec.path)
        if not fpath.is_absolute() and base_dir is not None:
            fpath = base_dir / fpath
        chains = load_structure(fpath, chains=file_spec.include_chains or None)
        all_binding_specs.extend(file_spec.binding_types)
        if file_spec.structure_groups:
            all_sg_specs.extend(file_spec.structure_groups)
        else:
            all_sg_specs.extend(
                StructureGroupSpec(id=cname, visibility=1) for cname, _ in chains
            )

        seq_to_eid: dict[tuple[str, ...], int] = {}
        for cname, poly in chains:
            seq_key = tuple(res.name for res in poly)
            if seq_key not in seq_to_eid:
                seq_to_eid[seq_key] = next_entity_id
                next_entity_id += 1
            eid = seq_to_eid[seq_key]

            prev_tok: int | None = None
            prev_c_atom: int | None = None
            first_n_atom: int | None = None
            last_c_atom: int | None = None

            for res in poly:
                r_idx = AA_3_TO_IDX.get(res.name, UNK_AA)
                oh = [0.0] * (UNK_AA + 1)
                oh[r_idx] = 1.0
                res_types.append(oh)

                r_num = res.label_seq if res.label_seq is not None else res.seqid.num
                residue_indices.append(r_num)
                asym_ids.append(next_asym_id)
                entity_ids.append(eid)
                design_flags.append(0.0)
                chain_names.append(cname)
                chain_token_indices.setdefault(cname, []).append(token_cursor)

                if prev_tok is not None:
                    token_bond_edges.append((prev_tok, token_cursor))

                cur_n_atom: int | None = None
                cur_c_atom: int | None = None

                for atom in res:
                    el_sym = atom.element.name.upper()
                    if el_sym in ("H", "D"):
                        continue
                    aname = atom.name.strip()
                    atom_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                    atom_elements.append(ELEMENT_TO_IDX.get(el_sym, UNK_ELEMENT))
                    atom_charges.append(float(atom.charge))
                    atom_name_chars.append(_encode_atom_name(aname))
                    atom_resolved_mask.append(1.0)
                    atom_to_token.append(token_cursor)

                    a_idx = len(atom_coords) - 1
                    atom_lookup[(cname, r_num, aname)] = a_idx
                    if aname == "N":
                        cur_n_atom = a_idx
                    elif aname == "C":
                        cur_c_atom = a_idx

                if prev_c_atom is not None and cur_n_atom is not None:
                    atom_bond_edges.append((prev_c_atom, cur_n_atom))
                if first_n_atom is None and cur_n_atom is not None:
                    first_n_atom = cur_n_atom
                if cur_c_atom is not None:
                    last_c_atom = cur_c_atom

                prev_tok = token_cursor
                prev_c_atom = cur_c_atom
                token_cursor += 1

            if first_n_atom is not None and last_c_atom is not None:
                chain_nc_atoms[cname] = (first_n_atom, last_c_atom)
            next_asym_id += 1

    for prot_spec in spec.proteins:
        parsed, spec_to_actual = parse_design_sequence_mapped(prot_spec.sequence, rng)
        if not parsed:
            continue
        cname = prot_spec.id
        spec_pos_maps[cname] = spec_to_actual
        eid = next_entity_id
        next_entity_id += 1

        prev_tok = None
        prev_c_atom = None
        first_n_atom = None
        last_c_atom = None

        for pos, (r_idx, d_flag) in enumerate(parsed, start=1):
            oh = [0.0] * (UNK_AA + 1)
            oh[r_idx] = 1.0
            res_types.append(oh)
            residue_indices.append(pos)
            asym_ids.append(next_asym_id)
            entity_ids.append(eid)
            design_flags.append(d_flag)
            chain_names.append(cname)
            chain_token_indices.setdefault(cname, []).append(token_cursor)

            if prev_tok is not None:
                token_bond_edges.append((prev_tok, token_cursor))

            append_fn = (
                _append_atom14_virtual_residue if d_flag == 1.0 else _append_fixed_residue_atoms
            )
            cur_n_atom, cur_c_atom = append_fn(
                r_idx=r_idx,
                token_idx=token_cursor,
                atom_coords=atom_coords,
                atom_elements=atom_elements,
                atom_charges=atom_charges,
                atom_name_chars=atom_name_chars,
                atom_resolved_mask=atom_resolved_mask,
                atom_to_token=atom_to_token,
                atom_lookup=atom_lookup,
                chain_id=cname,
                res_num=pos,
            )

            if prev_c_atom is not None:
                atom_bond_edges.append((prev_c_atom, cur_n_atom))
            if first_n_atom is None:
                first_n_atom = cur_n_atom
            last_c_atom = cur_c_atom

            prev_tok = token_cursor
            prev_c_atom = cur_c_atom
            token_cursor += 1

        if prot_spec.cyclic and first_n_atom is not None and last_c_atom is not None:
            atom_bond_edges.append((last_c_atom, first_n_atom))
            idxs = chain_token_indices[cname]
            if len(idxs) > 1:
                token_bond_edges.append((idxs[-1], idxs[0]))

        next_asym_id += 1

    def _resolve_atom(ref: tuple[str, int, str]) -> int:
        cname, pos, aname = ref
        pos = spec_pos_maps.get(cname, {}).get(pos, pos)
        idx = atom_lookup.get((cname, pos, aname))
        if idx is None:
            raise ValueError(f"bond atom not found: {ref} (resolved residue {pos})")
        return idx

    for b in spec.bonds:
        a1 = _resolve_atom(b.atom1)
        a2 = _resolve_atom(b.atom2)
        atom_bond_edges.append((a1, a2))
        token_bond_edges.append((atom_to_token[a1], atom_to_token[a2]))

    n_tok = token_cursor
    n_atom = len(atom_coords)

    coords_t = torch.tensor(atom_coords, dtype=torch.float32).reshape(n_atom, 3)
    elem_t = torch.tensor(atom_elements, dtype=torch.long)
    chg_t = torch.tensor(atom_charges, dtype=torch.float32)
    name_t = torch.tensor(atom_name_chars, dtype=torch.long).reshape(n_atom, 4)
    res_mask_t = torch.tensor(atom_resolved_mask, dtype=torch.float32)
    a2t_t = torch.tensor(atom_to_token, dtype=torch.long)

    r_idx_t = torch.tensor(residue_indices, dtype=torch.long)
    design_mask_t = torch.tensor(design_flags, dtype=torch.float32)

    token_bonds_t = torch.zeros((n_tok, n_tok), dtype=torch.float32)
    for i, j in token_bond_edges:
        token_bonds_t[i, j] = 1.0
        token_bonds_t[j, i] = 1.0

    atom_bonds_t = torch.zeros((n_atom, n_atom), dtype=torch.float32)
    for i, j in atom_bond_edges:
        atom_bonds_t[i, j] = 1.0
        atom_bonds_t[j, i] = 1.0

    binding_type_t = compute_binding_type(
        n_tokens=n_tok,
        coords=coords_t,
        atom_to_token=a2t_t,
        design_mask=design_mask_t,
        chain_names=chain_names,
        residue_indices=r_idx_t,
        explicit_specs=all_binding_specs or None,
    )

    sg_t, pair_dist_t, pair_dist_mask_t = compute_structure_group_conditioning(
        n_tokens=n_tok,
        coords=coords_t,
        atom_to_token=a2t_t,
        atom_name_chars=name_t,
        design_mask=design_mask_t,
        chain_names=chain_names,
        residue_indices=r_idx_t,
        group_specs=all_sg_specs or None,
        atom_resolved_mask=res_mask_t,
    )

    ss_type_t, design_ss_mask_t = compute_ss_conditioning(
        n_tokens=n_tok,
        design_mask=design_mask_t,
    )

    return {
        "res_type": torch.tensor(res_types, dtype=torch.float32),
        "residue_index": r_idx_t,
        "asym_id": torch.tensor(asym_ids, dtype=torch.long),
        "entity_id": torch.tensor(entity_ids, dtype=torch.long),
        "design_mask": design_mask_t,
        "binding_type": binding_type_t,
        "ss_type": ss_type_t,
        "design_ss_mask": design_ss_mask_t,
        "structure_group": sg_t,
        "pair_dist": pair_dist_t,
        "pair_dist_mask": pair_dist_mask_t,
        "token_bonds": token_bonds_t,
        "coords": coords_t,
        "ref_element": elem_t,
        "ref_charge": chg_t,
        "ref_atom_name_chars": name_t,
        "atom_resolved_mask": res_mask_t,
        "atom_to_token": a2t_t,
        "atom_bonds": atom_bonds_t,
    }


def build_from_yaml(yaml_path: str | Path, seed: int | None = None) -> dict[str, torch.Tensor]:
    path = Path(yaml_path)
    spec = load_spec(path)
    return build_from_spec(spec, base_dir=path.parent, seed=seed)