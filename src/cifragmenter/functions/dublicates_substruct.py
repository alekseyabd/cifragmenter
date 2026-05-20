from .properties import average_nested_props, search_name_ccdc


from rdkit import Chem
from rdkit.Chem import AllChem, MolStandardize, rdDetermineBonds, rdFMCS
import pandas as pd
import ast
import re

def remove_duplicates_and_substructures(mol_list, chem_uniq, fragment_type, average_values, cif_name, db_code, chemical_name_systematic, property):
    try:
        records = []
        for mol in mol_list:
            if mol is None: continue
            smiles = Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=True)
            mol.SetProp("cif_name", cif_name)
            mol.SetProp("db_code", db_code)
            mol.SetProp("compound_name", chemical_name_systematic)
            mol.SetProp("property", property)
            mol.SetProp("smiles", smiles)
            if fragment_type == 'coord':
                sa_raw = mol.GetProp('SA') if mol.HasProp('SA') else None
                metals_raw = mol.GetProp('Metals') if mol.HasProp('Metals') else None
                sa_clean = [round(float(x), 4) for x in re.findall(r"[\d.]+", sa_raw)]
                metals_clean = ast.literal_eval(metals_raw)
                if metals_clean:
                    records.append({'smiles': smiles, 'SA': sa_clean, 'Metals': str(metals_clean), 'NumAtoms': mol.GetNumAtoms(), '_mol': mol})
            else:
                mol_no_h = Chem.RemoveHs(mol, sanitize=False)
                records.append({'smiles': Chem.MolToSmiles(mol_no_h, kekuleSmiles=False, canonical=True), 'NumAtoms': mol_no_h.GetNumAtoms(), '_mol': mol, 'SA': '', 'Metals':''})
        
        if not records:
            return pd.DataFrame(columns=['cif_name', 'smiles', 'SA', 'Metals', 'NumAtoms'])
        df = pd.DataFrame(records).sort_values('NumAtoms', ascending=False, ignore_index=True)
        keep = [True] * len(df)
        for i in range(len(df)):
            if not keep[i]: continue
            for j in range(i + 1, len(df)):
                if not keep[j]: continue
                mol_no_h = Chem.RemoveHs(df.loc[j, '_mol'], sanitize=False)
                mcs = rdFMCS.FindMCS((df.loc[i, '_mol'], mol_no_h), bondCompare=rdFMCS.BondCompare.CompareAny)
                new_mol = Chem.MolFromSmarts(mcs.smartsString)
                if fragment_type == 'mols':
                    if new_mol.GetNumAtoms() == mol_no_h.GetNumAtoms(): keep[j] = False
                elif new_mol.GetNumAtoms() == mol_no_h.GetNumAtoms() and set(df.loc[j, 'SA']).issubset(set(df.loc[i, 'SA'])):
                    keep[j] = False
                else:
                    continue

        df = df.loc[keep].reset_index(drop=True)
        if chem_uniq == 'chem' or fragment_type == 'mols':
            grouped = df.groupby(['smiles', 'Metals'], sort=False)
            rows_to_drop = []
            for smiles, group in grouped:
                if len(group) <= 1: continue
                indices = group.index.tolist()
                rows_to_drop.extend(indices[1:])
                main_mol = df.loc[indices[0], '_mol']
                dup_mols = [df.loc[idx, '_mol'] for idx in indices[1:]]
                #Metals_atom = main_mol.GetProp('Metals').strip()
                for prop in ['SA', 'Dist', 'PolyVolumes']:
                    all_vals = []
                    for m in [main_mol] + dup_mols:
                        if not m.HasProp(prop):
                            all_vals.append(None)
                            continue
                        raw = m.GetProp(prop).strip()
                        try:
                            parsed = ast.literal_eval(raw)
                            all_vals.append(parsed)
                        except Exception as e:
                            all_vals.append(None)
                    
                    list_len = max(len(v) for v in all_vals) if all_vals else 0
                    
                    merged = []
                    for k in range(list_len):
                        vals = [v[k] for v in all_vals if k < len(v) and v[k] != None]
                        merged.append(vals if vals else None)
                    if average_values == 'y':
                        processed = average_nested_props(merged)
                        sdf_prop_str = "[" + ", ".join(f"'{x}'" for x in processed) + "]"
                        main_mol.SetProp(prop, sdf_prop_str)
                    else: main_mol.SetProp(prop, str(merged))
                main_mol.SetProp('compound_name', chemical_name_systematic)
            if rows_to_drop: df = df.drop(rows_to_drop).reset_index(drop=True)
        
        return df
    except:
        df = pd.DataFrame(columns=["cif_name", "mol", "smiles", "NumAt"])
        return(df)