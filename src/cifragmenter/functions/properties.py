def average_nested_props(data: list[list[str]]) -> list[str]:
    result = []
    for atom_vals in data:
        nums = []
        for val in atom_vals:
            if val.strip() == '[]':
                continue
            try:
                clean = val.strip("[] '\"")
                if clean:
                    nums.append(float(clean))
            except ValueError:
                continue  
        if not nums:
            result.append('[]')
        else:
            avg = sum(nums) / len(nums)
            avg_str = f"{avg:.4f}".rstrip('0').rstrip('.')
            result.append(f'[{avg_str}]')
    return result

def search_name_ccdc(file_name, ccdc_chemical_name_systematic, db_code_pattern, property):
    chemical_name_systematic, db_code, property_arr = "", "", ""
    with open(file_name, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for n, line in enumerate(lines):
        if ccdc_chemical_name_systematic in line:
            if chemical_name_systematic: chemical_name_systematic += "//"
            if lines[n+1][0] != '_':
                z = 1
                while z < len(lines) - n:
                    st = lines[n+z]
                    if ";" in st: break
                    chemical_name_systematic += st.replace("\n", "").replace("  ", "")
                    z += 1
            else:
                chemical_name_systematic += line.split(line.split(' ')[0], 1)[1].replace("\n", "").replace("  ", "")
        if db_code_pattern in line: db_code = ''.join(line.strip().split()[1:])
        if property in line: property_arr = ''.join(line.strip().split()[1:])
    return chemical_name_systematic, db_code, property_arr