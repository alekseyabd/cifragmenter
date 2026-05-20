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
    """
    Извлекает значения полей из CIF-файла.
    
    Параметры:
    ----------
    file_name : str
        Путь к .cif файлу
    ccdc_chemical_name_systematic : str
        Имя поля для систематического названия (напр. '_chemical_name_systematic')
    db_code_pattern : str
        Имя поля для кода базы (напр. '_database_code_CSD')
    property : str
        Имя дополнительного поля для извлечения
    
    Возвращает:
    -----------
    tuple : (chemical_name_systematic, db_code, property_value)
    """
    chemical_name_systematic = ""
    db_code = ""
    property_val = ""
    
    with open(file_name, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Пропускаем пустые строки и комментарии
        if not line or line.startswith('#'):
            i += 1
            continue
        
        # =========================================================
        # Обработка _chemical_name_systematic
        # =========================================================
        if line.startswith(ccdc_chemical_name_systematic):
            # Проверяем, есть ли значение на той же строке после имени поля
            parts = line.split(None, 1)  # split by whitespace, max 2 parts
            if len(parts) > 1:
                # Значение на той же строке
                value = parts[1].strip()
                # Если значение в кавычках — убираем их
                if (value.startswith("'") and value.endswith("'")) or \
                   (value.startswith('"') and value.endswith('"')):
                    value = value[1:-1]
                chemical_name_systematic = value
            else:
                # Значение на следующих строках — проверяем на многострочный формат
                i += 1
                # Пропускаем пустые строки после имени поля
                while i < len(lines) and not lines[i].strip():
                    i += 1
                
                if i < len(lines) and lines[i].strip() == ';':
                    # === Многострочное значение (начинается с ;) ===
                    i += 1  # пропускаем открывающую ;
                    value_lines = []
                    while i < len(lines):
                        current = lines[i].rstrip('\n\r')
                        # Проверяем на закрывающую ; (может быть с пробелами)
                        if current.strip() == ';':
                            break
                        # Убираем ведущие пробелы, если они есть (стандарт CIF)
                        # Но сохраняем внутренние пробелы!
                        if value_lines:  # не первая строка — добавляем пробел между строками
                            value_lines.append(' ')
                        value_lines.append(current.strip())
                        i += 1
                    chemical_name_systematic = ''.join(value_lines).strip()
                else:
                    # === Однострочное значение на следующей строке ===
                    value = lines[i].strip()
                    if (value.startswith("'") and value.endswith("'")) or \
                       (value.startswith('"') and value.endswith('"')):
                        value = value[1:-1]
                    chemical_name_systematic = value
            
            i += 1
            continue
        
        # =========================================================
        # Обработка db_code (обычно однострочное значение)
        # =========================================================
        if line.startswith(db_code_pattern):
            parts = line.split(None, 1)
            if len(parts) > 1:
                db_code = parts[1].strip()
                if (db_code.startswith("'") and db_code.endswith("'")) or \
                   (db_code.startswith('"') and db_code.endswith('"')):
                    db_code = db_code[1:-1]
            i += 1
            continue
        
        # =========================================================
        # Обработка дополнительного property
        # =========================================================
        if line.startswith(property):
            parts = line.split(None, 1)
            if len(parts) > 1:
                property_val = parts[1].strip()
                if (property_val.startswith("'") and property_val.endswith("'")) or \
                   (property_val.startswith('"') and property_val.endswith('"')):
                    property_val = property_val[1:-1]
            i += 1
            continue
        
        i += 1
    
    return chemical_name_systematic, db_code, property_val