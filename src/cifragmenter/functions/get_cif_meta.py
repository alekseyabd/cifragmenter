"""Извлечение метаданных из строк CIF без преобразования значений."""

from os import PathLike
from pathlib import Path


def get_cif_meta(
    cif_path: str | PathLike[str],
    db_code: str,
    name: str,
    cell_volume: str,
    space_group: str,
) -> dict[str, str | None]:
    """Найти четыре поля CIF и сохранить имя исходного файла.

    cif_filename содержит имя файла с расширением, без пути к каталогу.

    Для каждого поля используется первое совпадение. После имени поля
    должен следовать пробельный символ или конец строки. Отступы перед
    именем поля не допускаются. Разделителем может быть пробел или табуляция.

    Если значение отсутствует, а следующая строка равна ';', читается
    многострочный блок до следующей строки, равной ';'. Переносы строк,
    отступы и пустые строки внутри блока сохраняются (переносы — '\\n').

    Все значения остаются строками, включая числа, '?' и '.'. Одна пара
    внешних одинаковых кавычек (одинарных или двойных) удаляется.
    Ненайденное поле возвращается как None, найденное пустое — как ''.
    Незакрытый многострочный блок вызывает ValueError.
    """
    tags = {
        "db_code": db_code,
        "name": name,
        "cell_volume": cell_volume,
        "space_group": space_group,
    }
    for key, tag in tags.items():
        if not isinstance(tag, str) or not tag or any(c.isspace() for c in tag):
            raise ValueError(f"{key} должен быть непустым тегом без пробелов")

    path = Path(cif_path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    result: dict[str, str | None] = dict.fromkeys(tags)
    result["cif_filename"] = path.name

    for key, tag in tags.items():
        for index, line in enumerate(lines):
            if not line.startswith(tag):
                continue
            remainder = line[len(tag):]
            if remainder and not remainder[0].isspace():
                continue

            value = remainder.strip()
            if not value and index + 1 < len(lines) and lines[index + 1] == ";":
                start = index + 2
                end = start
                while end < len(lines) and lines[end] != ";":
                    end += 1
                if end == len(lines):
                    raise ValueError(f"Не закрыт многострочный блок поля {tag}")
                value = "\n".join(lines[start:end])

            if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                value = value[1:-1]

            result[key] = value
            break

    return result
