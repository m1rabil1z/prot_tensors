import torch
from prot_tensors.builder import build_from_spec
from prot_tensors.conditioning import (
    compute_binding_type,
    compute_ss_conditioning,
    compute_structure_group_conditioning,
)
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
    BINDING_NO,
    BINDING_UNSPECIFIED,
    BINDING_YES,
    IDX_TO_ATOM_NAMES,
    SS_HELIX,
    SS_UNSPECIFIED,
    UNK_AA,
)


def test_parse_design_sequence_ranges_and_fixed():
    tokens = parse_design_sequence("3..7C6C3..7")
    assert len(tokens) == 7 + 1 + 6 + 1 + 7
    assert tokens[7] == (AA_3_TO_IDX["CYS"], 0.0)
    assert tokens[14] == (AA_3_TO_IDX["CYS"], 0.0)
    assert tokens[0] == (UNK_AA, 1.0)


def test_atom14_virtual_counts_for_designed_residues():
    spec = BoltzGenSpec(
        proteins=[ProteinEntitySpec(id="B", sequence="1", cyclic=False)]
    )
    out = build_from_spec(spec)
    assert out["res_type"].shape == (1, 21)
    assert out["design_mask"].tolist() == [1.0]
    assert out["coords"].shape == (14, 3)
    assert out["atom_to_token"].tolist() == [0] * 14
    assert out["atom_resolved_mask"].sum().item() == 0.0


def test_cyclic_and_atom_level_bond_symmetry():
    spec = BoltzGenSpec(
        proteins=[
            ProteinEntitySpec(id="B", sequence="4", cyclic=True),
            ProteinEntitySpec(id="C", sequence="2", cyclic=False),
        ],
        bonds=[BondConstraintSpec(atom1=("B", 1, "N"), atom2=("C", 2, "C"))],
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


def test_yaml_entities_key_and_not_binding(tmp_path):
    yaml_text = """
entities:
  - file:
      path: target.cif
      binding_types:
        - chain:
            id: A
            binding: 5..7,13
        - chain:
            id: B
            not_binding: "all"
"""
    spec_path = tmp_path / "design.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")
    spec = load_spec(spec_path)
    bts = spec.files[0].binding_types
    assert bts[0].binding == [5, 6, 7, 13] and bts[0].not_binding is None
    assert bts[1].binding is None and bts[1].not_binding == "all"


def test_binding_type_and_ss_mask():
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=torch.float32
    )
    a2t = torch.tensor([0, 1, 2], dtype=torch.long)
    design_mask = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    chains = ["B", "A", "A"]
    ridx = torch.tensor([1, 1, 2], dtype=torch.long)

    bt = compute_binding_type(3, coords, a2t, design_mask, chains, ridx)
    assert bt.tolist() == [BINDING_UNSPECIFIED] * 3

    specs = [BindingTypeSpec(chain_id="A", binding=[1], not_binding=[2])]
    bt = compute_binding_type(3, coords, a2t, design_mask, chains, ridx, explicit_specs=specs)
    assert bt.tolist() == [BINDING_UNSPECIFIED, BINDING_YES, BINDING_NO]

    specs = [BindingTypeSpec(chain_id="B", binding="all")]
    bt = compute_binding_type(3, coords, a2t, design_mask, chains, ridx, explicit_specs=specs)
    assert bt.tolist() == [BINDING_UNSPECIFIED] * 3

    ss_in = torch.tensor([SS_HELIX, SS_HELIX, SS_HELIX], dtype=torch.long)
    _, ss_mask = compute_ss_conditioning(3, design_mask, ss_in)
    assert ss_mask.tolist() == [1.0, 0.0, 0.0]
    _, ss_mask = compute_ss_conditioning(3, design_mask)
    assert ss_mask.tolist() == [0.0, 0.0, 0.0]


def _sg_call(group_specs=None, resolved=None):
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [10.0, 0.0, 0.0], [13.0, 0.0, 0.0]]
    )
    names = torch.tensor([[ord("C"), ord("A"), 32, 32]] * 4, dtype=torch.long)
    return compute_structure_group_conditioning(
        n_tokens=4,
        coords=coords,
        atom_to_token=torch.arange(4),
        atom_name_chars=names,
        design_mask=torch.zeros(4),
        chain_names=["A", "A", "B", "B"],
        residue_indices=torch.tensor([1, 2, 1, 2]),
        group_specs=group_specs,
        atom_resolved_mask=torch.ones(4) if resolved is None else resolved,
    )


def test_structure_group_pair_dist_mask():
    sg, dist, mask = _sg_call()
    assert sg.tolist() == [1, 1, 2, 2]
    assert mask[0, 1].item() == 1.0 and mask[0, 2].item() == 0.0
    assert abs(dist[0, 1].item() - 3.0) < 1e-5

    sg, _, _ = _sg_call([StructureGroupSpec("A", 1), StructureGroupSpec("B", 1)])
    assert sg.tolist() == [1, 1, 1, 1]

    sg, _, _ = _sg_call([StructureGroupSpec("A", 1), StructureGroupSpec("B", 2)])
    assert sg.tolist() == [1, 1, 2, 2]

    sg, _, _ = _sg_call([StructureGroupSpec("A", 1), StructureGroupSpec("A", 0, [2])])
    assert sg.tolist() == [1, 0, 0, 0]

    sg, _, _ = _sg_call(resolved=torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert sg.tolist() == [1, 1, 0, 0]


def test_fixed_residue_uses_real_atom_names():
    spec = BoltzGenSpec(proteins=[ProteinEntitySpec(id="B", sequence="T")])
    out = build_from_spec(spec)
    assert out["design_mask"].tolist() == [0.0]
    assert out["coords"].shape == (7, 3)
    assert out["atom_resolved_mask"].sum().item() == 0.0


def test_fig9_counts_sum_to_14():
    for r_idx, names in IDX_TO_ATOM_NAMES.items():
        n, o = ATOM14_VIRTUAL_COUNTS[r_idx]
        assert len(names) + n + o == 14, (r_idx, names, n, o)


def test_bond_positions_use_min_length_indexing():
    spec = BoltzGenSpec(
        proteins=[ProteinEntitySpec(id="S", sequence="3..5C6C3")],
        bonds=[BondConstraintSpec(atom1=("S", 4, "SG"), atom2=("S", 11, "SG"))],
    )
    cys = AA_3_TO_IDX["CYS"]
    for seed in range(5):
        out = build_from_spec(spec, seed=seed)
        is_cys = (out["res_type"].argmax(dim=1) == cys) & (out["design_mask"] == 0.0)
        a, b = is_cys.nonzero().flatten().tolist()
        assert out["token_bonds"][a, b].item() == 1.0