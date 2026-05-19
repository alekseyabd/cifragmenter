# CIFragmenter
A tool for searching molecules and ligands in CIF files
CIFragmenter is an algorithm for automated fragmentation of CIF files while preserving the geometry of organic molecules and coordination ligands in mol format.

## Environment Activation for macOS/Linux
1. In the terminal, navigate to the project folder
2. Create environment from YAML file

```conda env create -f environment.yml```

3. Activation

```conda activate cifragmenter```

## Environment Activation for Windows
1. Via cmd.exe, navigate to the project folder
2. Initialize Conda for cmd (execute once)

```conda init cmd.exe```

⚠️ Completely close and reopen cmd

3. Create environment

```conda env create -f environment.yml```

4. Activation

```conda activate cifragmenter```

## Usage
Add a folder containing CIF files to the project directory
Run fragmentation with the command

```cifragmenter <input_dir> --fragment-type <coord/mols>```

- ```<input_dir>``` - name of the folder with CIF files
- ```<coord/mols>``` - fragmentation mode: search for "unique molecules" (mols) or "ligands with breaking coordination bonds" (coord)

### "Unique Molecules" Search Mode
In this mode, all unique molecules comprising the crystal structures will be found and saved in the done folder in mol and sdf formats.

### "Ligands with Breaking Coordination Bonds" Search Mode
In this mode, all ligands coordinated by metal atoms will be found. Information about the nature and volume of the Voronoi-Dirichlet polyhedra of the metal atoms to which donor atoms were bonded, as well as bond lengths and solid angle values, will be saved in the properties of mol and sdf files.

## Additional Fragmentation Settings
```--ccdc-chemical-name```: label of the CIF file line containing the substance name (default: _chemical_name_systematic)

```--db-code-pattern```: label of the CIF file line containing the structure Ref-code in the database (default: _database_code_depnum_ccdc_archive)

```--min-occ```: threshold value for atomic position occupancy. Positions containing elements with occupancy below this threshold are excluded from further analysis, as they likely correspond to partially occupied positions (default: 0.5)

```--property```: label of the CIF file line containing information about a certain property of the substance (default: melting_point)

```--timeout```: maximum time in seconds spent on fragmenting one CIF file. Files whose processing time exceeds this value will be skipped and moved to the timeout folder
```--n_jobs```: the number of processor cores that will be used to perform parallel tasks

```--uniq_fragments```: duplicate fragment removal mode. In `"cryst"` mode, all crystallographically distinct fragments are preserved. In `"chem"` mode, for fragments with the same composition and structure, the properties are preserved on the atoms of one of the members of the detected duplicate group. The remaining fragments of the group are removed.

```--average_values```: Averaging values. In the `"--uniq_fragments chem"` mode, you can save all the values ​​of the characteristics of the coordination links in the properties of one of the representatives of the group of duplicates (```"y"```) or average them (```"n"```).


## Saving Fragmentation Results
The following will be created in the folder with CIF files:
- ```done``` folder: successfully processed files will be moved here
- ```error``` folder: files that failed to process will be moved here
- ```timeout``` folder: files that took longer to process than specified in --timeout will be moved here
- ```mols``` folder: geometry of found molecules or ligands will be saved here in mol format
- ```SDF.sdf``` file: a set of molecules and properties