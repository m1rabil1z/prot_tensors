import subprocess
import sys
import torch
from prot_tensors.builder import build_from_yaml
from prot_tensors.vocab import BINDING_YES


MINI_PDB = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00 20.00           C
ATOM      6  N   GLY A   2       3.320   1.520   0.000  1.00 20.00           N
ATOM      7  CA  GLY A   2       3.960   2.820   0.000  1.00 20.00           C
ATOM      8  C   GLY A   2       5.470   2.700   0.000  1.00 20.00           C
ATOM      9  O   GLY A   2       6.100   1.650   0.000  1.00 20.00           O
TER
END
"""


def test_build_from_yaml_with_pdb_file(tmp_path):
    pdb_path = tmp_path / "target.pdb"
    pdb_path.write_text(MINI_PDB, encoding="utf-8")

    yaml_text = """
sequences:
  - file:
      path: target.pdb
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
            res_index: 2
      binding_types:
        - chain:
            id: A
            binding: "all"
  - protein:
      id: B
      sequence: 2
      cyclic: false
constraints:
  - bond:
      atom1: [A, 1, CB]
      atom2: [B, 1, N]
"""
    spec_path = tmp_path / "design.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    out = build_from_yaml(spec_path)

    assert out["res_type"].shape == (4, 21)
    assert out["design_mask"].tolist() == [0.0, 0.0, 1.0, 1.0]

    assert out["coords"].shape == (5 + 4 + 14 + 14, 3)
    assert (out["atom_to_token"] == 0).sum().item() == 5
    assert (out["atom_to_token"] == 1).sum().item() == 4
    assert (out["atom_to_token"] == 2).sum().item() == 14
    assert (out["atom_to_token"] == 3).sum().item() == 14

    assert out["binding_type"][0].item() == BINDING_YES
    assert out["binding_type"][1].item() == BINDING_YES

    assert out["structure_group"].tolist() == [1, 0, 0, 0]
    assert out["pair_dist_mask"][0, 0].item() == 1.0
    assert out["pair_dist_mask"][0, 1].item() == 0.0

    a1_cb_idx = 4
    b1_n_idx = 9
    assert out["atom_bonds"][a1_cb_idx, b1_n_idx].item() == 1.0
    assert out["atom_bonds"][b1_n_idx, a1_cb_idx].item() == 1.0
    assert out["token_bonds"][0, 2].item() == 1.0
    assert out["token_bonds"][2, 0].item() == 1.0


def test_cli_writes_pt_file(tmp_path):
    pdb_path = tmp_path / "target.pdb"
    pdb_path.write_text(MINI_PDB, encoding="utf-8")

    yaml_text = """
sequences:
  - file:
      path: target.pdb
      include:
        - chain:
            id: A
  - protein:
      id: B
      sequence: 2
      cyclic: true
"""
    spec_path = tmp_path / "design.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")
    out_path = tmp_path / "out.pt"

    proc = subprocess.run(
        [sys.executable, "-m", "prot_tensors.cli", str(spec_path), str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_path.exists()
    assert "Saved to" in proc.stdout

    loaded = torch.load(out_path, weights_only=True)
    assert loaded["res_type"].shape == (4, 21)
    assert loaded["token_bonds"][2, 3].item() == 1.0