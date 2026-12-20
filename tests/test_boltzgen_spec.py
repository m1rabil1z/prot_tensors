import torch
from prot_tensors.builder import build_from_spec
from prot_tensors.conditioning import compute_binding_type, compute_ss_conditioning
from prot_tensors.spec import (
    BindingTypeSpec,
    BoltzGenSpec,
    BondConstraintSpec,
    ProteinEntitySpec,
    StructureGroupSpec,
    load_spec,
    parse_design_sequence,
)
from prot_tensors.vocab import (
    AA_3_TO_IDX,
    ATOM14_VIRTUAL_COUNTS,
    BINDING_YES,
    SS_HELIX,
    SS_UNSPECIFIED,
    UNK_AA,
)


def _decode_name(row: torch.Tensor) -> str:
    return "".join(chr(int(c)) for c in row.tolist()).strip()


def test_parse_design_sequence_ranges_and_fixed():
    tokens = parse_design_sequence("3..7C6C3..7")
    assert len(tokens) == 7 + 1 + 6 + 1 + 7
    assert tokens[7] == (AA_3_TO_IDX["CYS"], 0.0)
    assert tokens[14] == (AA_3_TO_IDX["CYS"], 0.0)
    assert tokens[0] == (UNK_AA, 1.0)


def test_atom14_virtual_counts_for_designed_residues():
    spec = BoltzGenSpec(
        proteins=[ProteinEntitySpec(id="B", sequence="T", cyclic=False)]
    )
    out = build_from_spec(spec)
    assert out["res_type"].shape == (1, 21)
    assert out["coords"].shape == (14, 3)
    assert out["atom_to_token"].shape == (14,)
    assert (out["atom_to_token"] == 0).all()

    names = [_decode_name(row) for row in out["ref_atom_name_chars"]]
    assert names[:4] == ["N", "CA", "C", "O"]
    n_count, o_count = ATOM14_VIRTUAL_COUNTS[AA_3_TO_IDX["THR"]]
    assert names.count("VN") == n_count
    assert names.count("VO") == o_count


def test_cyclic_and_atom_level_bond_symmetry():
    spec = BoltzGenSpec(
        proteins=[
            ProteinEntitySpec(id="B", sequence="4", cyclic=True),
            ProteinEntitySpec(id="C", sequence="2", cyclic=False),
        ],
        bonds=[
            BondConstraintSpec(atom1=("B", 1, "N"), atom2=("C", 2, "C"))
        ],
    )
    out = build_from_spec(spec)

    token_bonds = out["token_bonds"]
    atom_bonds = out["atom_bonds"]

    assert torch.equal(token_bonds, token_bonds.T)
    assert torch.equal(atom_bonds, atom_bonds.T)

    assert token_bonds[0, 3].item() == 1.0
    assert token_bonds[3, 0].item() == 1.0

    b1_n_idx = 0
    c2_c_idx = 4 * 14 + 14 + 2
    assert atom_bonds[b1_n_idx, c2_c_idx].item() == 1.0
    assert atom_bonds[c2_c_idx, b1_n_idx].item() == 1.0
    assert token_bonds[0, 5].item() == 1.0


def test_yaml_spec_loader(tmp_path):
    yaml_text = """
sequences:
  - protein:
      id: B
      sequence: 4..6
      cyclic: true
  - file:
      path: target.cif
      include:
        - chain:
            id: A
      structure_groups:
        - group:
            id: A
            visibility: 1
        - group:
            id: A
            visibility: 0
            res_index: 32..42
      binding_types:
        - chain:
            id: A
            binding: "all"
constraints:
  - bond:
      atom1: [B, 1, N]
      atom2: [A, 1, C]
"""
    spec_path = tmp_path / "design.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    spec = load_spec(spec_path)
    assert len(spec.proteins) == 1
    assert spec.proteins[0].id == "B"
    assert spec.proteins[0].cyclic is True
    assert len(spec.files) == 1
    assert spec.files[0].include_chains == ["A"]
    assert len(spec.files[0].structure_groups) == 2
    assert spec.files[0].structure_groups[1].visibility == 0
    assert spec.files[0].structure_groups[1].res_index == list(range(32, 43))
    assert spec.files[0].binding_types[0].binding == "all"
    assert spec.bonds[0].atom1 == ("B", 1, "N")
    assert spec.bonds[0].atom2 == ("A", 1, "C")


def test_binding_type_and_ss_mask():
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    a2t = torch.tensor([0, 1, 2], dtype=torch.long)
    design_mask = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    chains = ["B", "A", "A"]
    ridx = torch.tensor([1, 1, 2], dtype=torch.long)

    bt = compute_binding_type(3, coords, a2t, design_mask, chains, ridx)
    assert bt[0].item() == 0
    assert bt[1].item() == BINDING_YES
    assert bt[2].item() == 0

    bt_explicit = compute_binding_type(
        3,
        coords,
        a2t,
        design_mask,
        chains,
        ridx,
        explicit_specs=[BindingTypeSpec(chain_id="A", binding="all")],
    )
    assert bt_explicit[1].item() == BINDING_YES
    assert bt_explicit[2].item() == BINDING_YES

    ss_in = torch.tensor([SS_HELIX, SS_HELIX, SS_UNSPECIFIED], dtype=torch.long)
    ss_out, ss_mask = compute_ss_conditioning(3, design_mask, ss_in)
    assert torch.equal(ss_out, ss_in)
    assert ss_mask.tolist() == [1.0, 0.0, 0.0]


def test_structure_group_pair_dist_mask():
    spec = BoltzGenSpec(
        proteins=[
            ProteinEntitySpec(id="A", sequence="AA", cyclic=False),
            ProteinEntitySpec(id="B", sequence="AA", cyclic=False),
        ]
    )
    out = build_from_spec(spec)
    assert out["structure_group"].tolist() == [1, 1, 2, 2]
    mask = out["pair_dist_mask"]
    assert mask[0, 1].item() == 1.0
    assert mask[2, 3].item() == 1.0
    assert mask[0, 2].item() == 0.0
    assert mask[1, 3].item() == 0.0