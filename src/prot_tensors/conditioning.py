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

    for bt in explicit_specs or []:
        for sel, value in ((bt.binding, BINDING_YES), (bt.not_binding, BINDING_NO)):
            if sel is None:
                continue
            res_set = None if sel == "all" else set(int(x) for x in sel)
            for i in range(n_tokens):
                if design_mask[i].item() != 0.0 or chain_names[i] != bt.chain_id:
                    continue
                if res_set is None or int(residue_indices[i].item()) in res_set:
                    binding_type[i] = value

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
    atom_resolved_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    structure_group = torch.zeros(n_tokens, dtype=torch.long)

    if group_specs:
        for sg in group_specs:
            res_set = set(sg.res_index) if sg.res_index is not None else None
            gid = sg.visibility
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

    if atom_resolved_mask is not None:
        resolved_tok = torch.zeros(n_tokens, dtype=torch.bool)
        resolved_tok[atom_to_token[atom_resolved_mask > 0]] = True
        structure_group[~resolved_tok] = 0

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