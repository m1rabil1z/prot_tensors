import gemmi
import torch
from prot_tensors.vocab import (
    AA_3_TO_IDX,
    ELEMENT_TO_IDX,
    UNK_AA,
    UNK_ELEMENT,
)


def _encode_atom_name(name: str) -> list[int]:
    padded = name.strip().ljust(4)[:4]
    return [ord(ch) for ch in padded]


def build_base_tensors(
    chains: list[tuple[str, gemmi.ResidueSpan]],
) -> dict[str, torch.Tensor]:
    res_types: list[list[float]] = []
    residue_indices: list[int] = []
    asym_ids: list[int] = []
    entity_ids: list[int] = []
    token_to_chain_res: list[tuple[str, int]] = []

    atom_coords: list[list[float]] = []
    atom_elements: list[int] = []
    atom_charges: list[float] = []
    atom_name_chars: list[list[int]] = []
    atom_resolved_mask: list[float] = []
    atom_to_token: list[int] = []

    token_bond_edges: list[tuple[int, int]] = []
    atom_bond_edges: list[tuple[int, int]] = []

    seq_to_entity: dict[tuple[str, ...], int] = {}
    next_entity_id = 0
    token_cursor = 0
    atom_cursor = 0

    for asym_id, (chain_name, poly) in enumerate(chains):
        seq_key = tuple(res.name for res in poly)
        if seq_key not in seq_to_entity:
            seq_to_entity[seq_key] = next_entity_id
            next_entity_id += 1
        entity_id = seq_to_entity[seq_key]

        prev_tok: int | None = None
        prev_c_atom: int | None = None

        for res in poly:
            r_idx = AA_3_TO_IDX.get(res.name, UNK_AA)
            oh = [0.0] * (UNK_AA + 1)
            oh[r_idx] = 1.0
            res_types.append(oh)

            r_num = res.label_seq if res.label_seq is not None else res.seqid.num
            residue_indices.append(r_num)
            asym_ids.append(asym_id)
            entity_ids.append(entity_id)
            token_to_chain_res.append((chain_name, r_num))

            if prev_tok is not None:
                token_bond_edges.append((prev_tok, token_cursor))

            cur_n_atom: int | None = None
            cur_c_atom: int | None = None

            for atom in res:
                el_sym = atom.element.name.upper()
                if el_sym in ("H", "D"):
                    continue
                atom_coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                atom_elements.append(ELEMENT_TO_IDX.get(el_sym, UNK_ELEMENT))
                atom_charges.append(float(atom.charge))
                atom_name_chars.append(_encode_atom_name(atom.name))
                atom_resolved_mask.append(1.0)
                atom_to_token.append(token_cursor)

                aname = atom.name.strip()
                if aname == "N":
                    cur_n_atom = atom_cursor
                elif aname == "C":
                    cur_c_atom = atom_cursor

                atom_cursor += 1

            if prev_c_atom is not None and cur_n_atom is not None:
                atom_bond_edges.append((prev_c_atom, cur_n_atom))

            prev_tok = token_cursor
            prev_c_atom = cur_c_atom
            token_cursor += 1

    n_tok = token_cursor
    n_atom = atom_cursor

    token_bonds = torch.zeros((n_tok, n_tok), dtype=torch.float32)
    for i, j in token_bond_edges:
        token_bonds[i, j] = 1.0
        token_bonds[j, i] = 1.0

    atom_bonds = torch.zeros((n_atom, n_atom), dtype=torch.float32)
    for i, j in atom_bond_edges:
        atom_bonds[i, j] = 1.0
        atom_bonds[j, i] = 1.0

    return {
        "res_type": torch.tensor(res_types, dtype=torch.float32),
        "residue_index": torch.tensor(residue_indices, dtype=torch.long),
        "asym_id": torch.tensor(asym_ids, dtype=torch.long),
        "entity_id": torch.tensor(entity_ids, dtype=torch.long),
        "token_bonds": token_bonds,
        "coords": torch.tensor(atom_coords, dtype=torch.float32).reshape(n_atom, 3),
        "ref_element": torch.tensor(atom_elements, dtype=torch.long),
        "ref_charge": torch.tensor(atom_charges, dtype=torch.float32),
        "ref_atom_name_chars": torch.tensor(atom_name_chars, dtype=torch.long).reshape(n_atom, 4),
        "atom_resolved_mask": torch.tensor(atom_resolved_mask, dtype=torch.float32),
        "atom_to_token": torch.tensor(atom_to_token, dtype=torch.long),
        "atom_bonds": atom_bonds,
    }