import torch
from prot_tensors.spec import BindingTypeSpec, StructureGroupSpec
from prot_tensors.vocab import BINDING_NO, BINDING_UNSPECIFIED, BINDING_YES, SS_UNSPECIFIED


def compute_binding_type(
    n_tokens: int,
    coords: torch.Tensor,
    atom_to_token: torch.Tensor,
    design_mask: torch.Tensor,
    chain_names: list[str],
    residue_indices: torch.Tensor,
    explicit_specs: list[BindingTypeSpec] | None = None,
    contact_cutoff: float = 5.0,
) -> torch.Tensor:
    binding_type = torch.full((n_tokens,), BINDING_UNSPECIFIED, dtype=torch.long)

    if explicit_specs:
        for bt in explicit_specs:
            if bt.binding == "all":
                for i in range(n_tokens):
                    if chain_names[i] == bt.chain_id:
                        binding_type[i] = BINDING_YES
            elif bt.binding == "none":
                for i in range(n_tokens):
                    if chain_names[i] == bt.chain_id:
                        binding_type[i] = BINDING_NO
            elif isinstance(bt.binding, list):
                target_res = set(int(x) for x in bt.binding)
                for i in range(n_tokens):
                    if chain_names[i] == bt.chain_id and int(residue_indices[i].item()) in target_res:
                        binding_type[i] = BINDING_YES
        return binding_type

    design_atom_mask = design_mask[atom_to_token] == 1.0
    target_atom_mask = ~design_atom_mask
    if design_atom_mask.any() and target_atom_mask.any():
        d_coords = coords[design_atom_mask]
        t_coords = coords[target_atom_mask]
        t_tokens = atom_to_token[target_atom_mask]
        dists = torch.cdist(t_coords, d_coords)
        in_contact = dists.min(dim=1).values < contact_cutoff
        contact_tokens = torch.unique(t_tokens[in_contact])
        binding_type[contact_tokens] = BINDING_YES

    return binding_type


def compute_structure_group_conditioning(
    n_tokens: int,
    coords: torch.Tensor,
    atom_to_token: torch.Tensor,
    atom_name_chars: torch.Tensor,
    design_mask: torch.Tensor,
    chain_names: list[str],
    residue_indices: torch.Tensor,
    group_specs: list[StructureGroupSpec] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    structure_group = torch.zeros(n_tokens, dtype=torch.long)

    if group_specs:
        next_group_id = 1
        id_map: dict[str, int] = {}
        for sg in group_specs:
            if sg.visibility == 0:
                res_set = set(sg.res_index) if sg.res_index is not None else None
                for i in range(n_tokens):
                    if chain_names[i] != sg.id:
                        continue
                    if res_set is None or int(residue_indices[i].item()) in res_set:
                        structure_group[i] = 0
            else:
                if sg.id not in id_map:
                    id_map[sg.id] = next_group_id
                    next_group_id += 1
                gid = id_map[sg.id]
                res_set = set(sg.res_index) if sg.res_index is not None else None
                for i in range(n_tokens):
                    if chain_names[i] != sg.id:
                        continue
                    if res_set is None or int(residue_indices[i].item()) in res_set:
                        structure_group[i] = gid
    else:
        chain_to_gid: dict[str, int] = {}
        next_gid = 1
        for i in range(n_tokens):
            if design_mask[i].item() == 0.0:
                cname = chain_names[i]
                if cname not in chain_to_gid:
                    chain_to_gid[cname] = next_gid
                    next_gid += 1
                structure_group[i] = chain_to_gid[cname]

    pair_dist_mask = (
        (structure_group[:, None] == structure_group[None, :])
        & (structure_group[:, None] > 0)
    ).to(torch.float32)

    token_coords = torch.zeros((n_tokens, 3), dtype=torch.float32)
    ca_code = torch.tensor([ord("C"), ord("A"), ord(" "), ord(" ")], dtype=torch.long)
    for tok in range(n_tokens):
        tok_mask = atom_to_token == tok
        if not tok_mask.any():
            continue
        tok_names = atom_name_chars[tok_mask]
        is_ca = (tok_names == ca_code).all(dim=1)
        if is_ca.any():
            token_coords[tok] = coords[tok_mask][is_ca][0]
        else:
            token_coords[tok] = coords[tok_mask].mean(dim=0)

    pair_dist = torch.cdist(token_coords, token_coords) * pair_dist_mask
    return structure_group, pair_dist, pair_dist_mask


def compute_ss_conditioning(
    n_tokens: int,
    design_mask: torch.Tensor,
    ss_type: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if ss_type is None:
        ss_out = torch.full((n_tokens,), SS_UNSPECIFIED, dtype=torch.long)
    else:
        ss_out = ss_type.clone().to(torch.long)

    design_ss_mask = ((design_mask == 1.0) & (ss_out != SS_UNSPECIFIED)).to(torch.float32)
    return ss_out, design_ss_mask