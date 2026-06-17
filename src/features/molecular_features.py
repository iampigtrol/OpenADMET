"""
src/features/molecular_features.py
------------------------------------
Molecular featurisation utilities using RDKit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


def morgan_fingerprints(smiles: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Compute Morgan (ECFP) fingerprints for a list of SMILES strings."""
    fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            fps.append(np.zeros(n_bits, dtype=np.uint8))
        else:
            fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            fps.append(np.array(fp, dtype=np.uint8))
    return np.vstack(fps)


def physicochemical_descriptors(smiles: list[str]) -> pd.DataFrame:
    """Compute a set of physicochemical descriptors (MW, LogP, TPSA, HBD, HBA)."""
    records = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            records.append({})
            continue
        records.append({
            "mw":   Descriptors.MolWt(mol),
            "logp": Descriptors.MolLogP(mol),
            "tpsa": Descriptors.TPSA(mol),
            "hbd":  rdMolDescriptors.CalcNumHBD(mol),
            "hba":  rdMolDescriptors.CalcNumHBA(mol),
        })
    return pd.DataFrame(records)
