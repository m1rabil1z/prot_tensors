AA_3_LIST = [
    "GLY", "ALA", "CYS", "SER", "PRO",
    "THR", "VAL", "ILE", "ASN", "ASP",
    "LEU", "MET", "GLN", "GLU", "LYS",
    "HIS", "PHE", "ARG", "TYR", "TRP",
]

AA_3_TO_IDX = {aa: i for i, aa in enumerate(AA_3_LIST)}
UNK_AA = len(AA_3_LIST)

AA_1_TO_3 = {
    "G": "GLY", "A": "ALA", "C": "CYS", "S": "SER", "P": "PRO",
    "T": "THR", "V": "VAL", "I": "ILE", "N": "ASN", "D": "ASP",
    "L": "LEU", "M": "MET", "Q": "GLN", "E": "GLU", "K": "LYS",
    "H": "HIS", "F": "PHE", "R": "ARG", "Y": "TYR", "W": "TRP",
}

ATOM14_BACKBONE = ("N", "CA", "C", "O")

ATOM14_VIRTUAL_COUNTS = {
    0: (0, 10),
    1: (0, 9),
    2: (0, 8),
    3: (8, 0),
    4: (0, 7),
    5: (3, 4),
    6: (7, 0),
    7: (0, 6),
    8: (1, 5),
    9: (2, 4),
    10: (0, 6),
    11: (6, 0),
    12: (0, 5),
    13: (2, 3),
    14: (5, 0),
    15: (0, 4),
    16: (0, 3),
    17: (3, 0),
    18: (0, 2),
    19: (0, 0),
}

ELEMENTS = ["C", "N", "O", "S", "P", "SE", "F", "CL", "BR", "I"]
ELEMENT_TO_IDX = {el: i for i, el in enumerate(ELEMENTS)}
UNK_ELEMENT = len(ELEMENTS)

BINDING_UNSPECIFIED = 0
BINDING_YES = 1
BINDING_NO = 2

SS_UNSPECIFIED = 0
SS_HELIX = 1
SS_SHEET = 2
SS_LOOP = 3
SS_CHAR_TO_IDX = {
    "U": SS_UNSPECIFIED,
    "H": SS_HELIX,
    "E": SS_SHEET,
    "C": SS_LOOP,
    "L": SS_LOOP,
}

_ATOM14_SIDECHAIN_NAMES = {
    "GLY": [], "ALA": ["CB"], "CYS": ["CB", "SG"], "SER": ["CB", "OG"],
    "PRO": ["CB", "CG", "CD"], "THR": ["CB", "OG1", "CG2"],
    "VAL": ["CB", "CG1", "CG2"], "ILE": ["CB", "CG1", "CG2", "CD1"],
    "ASN": ["CB", "CG", "OD1", "ND2"], "ASP": ["CB", "CG", "OD1", "OD2"],
    "LEU": ["CB", "CG", "CD1", "CD2"], "MET": ["CB", "CG", "SD", "CE"],
    "GLN": ["CB", "CG", "CD", "OE1", "NE2"], "GLU": ["CB", "CG", "CD", "OE1", "OE2"],
    "LYS": ["CB", "CG", "CD", "CE", "NZ"],
    "HIS": ["CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "PHE": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "ARG": ["CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "TYR": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "TRP": ["CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
}

IDX_TO_ATOM_NAMES = {
    AA_3_TO_IDX[aa]: ["N", "CA", "C", "O"] + sc
    for aa, sc in _ATOM14_SIDECHAIN_NAMES.items()
    if aa in AA_3_TO_IDX
}