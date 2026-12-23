# prot_tensors

A lightweight, BoltzGen-style featurization pipeline that converts YAML design specifications and `.pdb` target structures into aligned PyTorch tensor dictionaries (`.pt`) for protein modeling and diffusion prototyping.

---

## Features

* **Dual-level representation:** Produces aligned **token-level** (per-residue) and **atom-level** (per-heavy-atom) tensors linked by `atom_to_token`.
* **Known vs. designed handling:**
  * Target PDB residues retain real heavy atoms (excluding `H`/`D`), coordinates, elements, and formal charges.
  * Designed residues from YAML `protein:` entries use the **14-atom (`atom14`) virtual placeholder** layout with `UNK` token identity and `design_mask = 1.0`.
* **Covalent & geometric conditioning:**
  * Symmetric `token_bonds` and `atom_bonds` matrices (peptide `C → N`, cyclic wraparound, and explicit YAML bonds).
  * `binding_type` (`0` = unspecified, `1` = binding, `2` = not-binding).
  * `structure_group` → `pair_dist_mask` and masked `CA–CA` `pair_dist`.
* **Variable-length design support:** Automatically expands `lo..hi` sequence length ranges and maps bond indices accordingly.

---

## Pipeline Overview

1. **Parse YAML (`spec.py`):** Loads PDB paths, chain selections, designed `protein:` chains, `binding_types`, `structure_groups`, and explicit `bonds`.
2. **Load PDBs (`loader.py`):** Reads model `0` with `gemmi`, filters to requested chains, and keeps `PeptideL` / `PeptideD` polymers.
3. **Flatten atoms & tokens (`builder.py`):** Appends real PDB residues and `atom14` designed residues into flat arrays and resolves bond edge lists.
4. **Compute conditioning (`conditioning.py`):** Builds `binding_type`, `pair_dist_mask`, `pair_dist`, and `ss_type` / `design_ss_mask` (currently stubbed as zeros).
5. **Save output (`cli.py`):** Prints a tensor summary and writes the 19-tensor dictionary via `torch.save()`.

---

## Usage

### 1. Create a YAML specification (`spec.yaml`)

```yaml
files:
  - path: target.pdb
    include:
      - A
    binding_types:
      - chain: A
        residues: [1, 2, 3]
        type: binding
    structure_groups:
      - chain: A
        group: 1

proteins:
  - id: B
    sequence: 10..15   # variable length or fixed integer/string
    cyclic: false

bonds:
  - - [A, 1, CB]
    - [B, 1, N]
```

> **Note:** PDB paths in `files` are resolved relative to the folder containing the YAML file.

### 2. Run the CLI

```bash
python -m prot_tensors.cli spec.yaml -o out.pt
```

*(Adjust the module/script invocation if your entrypoint is configured differently.)*

### 3. Load the tensors in PyTorch

```python
import torch

batch = torch.load("out.pt")

print(batch["res_types"].shape)      # (N_tok, 21)
print(batch["coords"].shape)         # (N_atom, 3)
print(batch["atom_to_token"].shape)  # (N_atom,)
```

---

## Output Tensor Dictionary

### Token-Level Tensors (`N_tok`)
| Key | Shape | Description |
| :--- | :--- | :--- |
| `res_types` | `(N_tok, 21)` | One-hot amino acid type (`20` standard + `UNK` at index `20`). |
| `residue_index` | `(N_tok,)` | Position index within each chain. |
| `asym_id` | `(N_tok,)` | Unique ID per physical chain instance. |
| `entity_id` | `(N_tok,)` | Unique ID per distinct sequence. |
| `design_mask` | `(N_tok,)` | `0.0` = fixed target, `1.0` = designed residue. |
| `binding_type` | `(N_tok,)` | `0` = unspecified, `1` = binding, `2` = not-binding. |
| `ss_type` | `(N_tok,)` | Secondary structure label (currently all `0`). |
| `design_ss_mask` | `(N_tok,)` | Secondary structure conditioning mask (currently all `0.0`). |

### Atom-Level Tensors (`N_atom`)
| Key | Shape | Description |
| :--- | :--- | :--- |
| `coords` | `(N_atom, 3)` | Real PDB `(x, y, z)` coordinates; `[0, 0, 0]` for virtual `atom14` slots. |
| `ref_element` | `(N_atom,)` | Atomic number (`0` for masked/designed atoms). |
| `ref_charge` | `(N_atom,)` | Formal charge per atom. |
| `atom_resolved_mask` | `(N_atom,)` | `1.0` for real PDB atoms, `0.0` for placeholders. |
| `atom_to_token` | `(N_atom,)` | Maps each atom index to its parent token index. |

### Pairwise & Conditioning Tensors
| Key | Shape | Description |
| :--- | :--- | :--- |
| `structure_group` | `(N_tok,)` | Non-zero groups lock relative `CA–CA` distances; `0` is unconstrained. |
| `pair_dist_mask` | `(N_tok, N_tok)` | `1.0` where two resolved tokens share the same non-zero `structure_group`. |
| `pair_dist` | `(N_tok, N_tok)` | Masked `CA–CA` distance matrix in Ångströms. |
| `token_bonds` | `(N_tok, N_tok)` | Symmetric binary covalent adjacency matrix at residue level. |
| `atom_bonds` | `(N_atom, N_atom)` | Symmetric binary covalent adjacency matrix at atom level. |

---

## Limitations

* **Protein-only:** Does not currently featurize RNA/DNA, small-molecule ligands, or modified residues.
* **Not drop-in for official `HannesStark/boltzgen` weights:** Missing Boltz-2 trunk features (MSAs, templates, relative position encodings) and uses simplified key names.
* **Secondary structure:** `ss_type` and `design_ss_mask` are currently stubbed as zeros.
* **YAML fixed residues:** Fixed residues defined directly under `protein:` receive `[0, 0, 0]` placeholder coordinates rather than template coordinates.