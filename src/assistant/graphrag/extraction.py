"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

_DIRECTIONS = "\n".join(f"{a} -{rel}-> {b}" for rel, (a, b) in RELATION_SIGNATURES.items())
_PROMPT = f"""Извлеки из текста только явные факты в JSON. Направления:
{_DIRECTIONS}
Названия точно из текста. В entities только сущности без связей. Пример для отказа компрессора в AR-900:
{{"entities":[],"relations":[{{"subject_type":"Model","subject":"AR-900","type":"FAILED",
"object_type":"Component","object":"компрессор"}}]}}"""


def _hint(text: str) -> str:
    if "## Состав узлов" in text and "## Коды ошибок" in text:
        return "Извлеки BELONGS_TO, для первой строки узлов HAS_PART, IS_A, SUPPLIED_BY, для первой ошибки INDICATES."
    if "## Состав узлов" in text:
        return (
            "Верни четыре связи: модель BELONGS_TO линейка, модель HAS_PART деталь, "
            "деталь IS_A узел, деталь SUPPLIED_BY поставщик. В entities оставь []."
        )
    if "## Коды ошибок" in text:
        return "Только одна связь: ErrorCode INDICATES Component. Бери название узла из кавычек."
    if text.startswith("# Отчёт"):
        return "Извлеки FAILED от модели оборудования к отказавшему узлу."
    if text.startswith("# Регламент"):
        return (
            "Верни две связи: ErrorCode FIXED_BY Procedure (значение object — код SP из заголовка), "
            "ErrorCode INDICATES Component. Если кода ошибки нет, верни два пустых списка."
        )
    if text.startswith("# Сервисный бюллетень"):
        return (
            "Узел в скобках: Part IS_A Component. При замене: старая Part REPLACED_BY новая Part. "
            "Указанная деталь поставщика: Part SUPPLIED_BY Supplier. Сохраняй буквенный суффикс артикула."
        )
    return "Извлеки все факты по схеме."


def _sample(text: str) -> str:
    """Длинная таблица провоцирует обрыв JSON. Оставляем по одному образцу из каждого списка."""
    if "## Состав узлов" in text or "## Коды ошибок" in text:
        lines = text.splitlines()
        return "\n".join(
            line for i, line in enumerate(lines) if not (i and line.startswith("- ") and lines[i - 1].startswith("- "))
        )
    if text.startswith("# Регламент"):
        return text.partition("## Порядок работ")[0].strip()
    return text


def _parse(content: str) -> dict:
    """Проверяем оба массива, включая типы полей и перечисления из схемы сервера."""
    data = json.loads(content)
    for key, spec in EXTRACTION_SCHEMA["properties"].items():
        if not isinstance(data[key], list):
            raise ValueError(f"{key} должен быть списком")
        for item in data[key]:
            for field, rule in spec["items"]["properties"].items():
                value = item[field]
                if not isinstance(value, str) or ("enum" in rule and value not in rule["enum"]):
                    raise ValueError(f"Недопустимое поле {field}")
    return data


def _expand_list(text: str, codes: list[str], relations: list[Relation]) -> list[Relation]:
    """Переносим только подтверждённые моделью связи между колонками однотипных строк."""
    models = [Entity("Model", code) for code in codes if code_type(code) == "Model"]
    if len(models) != 1:
        return []
    rows = []
    for line in text.splitlines():
        if not line.startswith("- "):
            continue
        description = line.split("отказ узла")[-1]
        names = [
            (kind, name)
            for kind, name in find_names(description, vocabulary())
            if re.search(rf"\b{re.escape(name)}\b", description, re.I)
        ]
        row = [*models, *(Entity(code_type(code), code) for code in find_codes(line))]
        row.extend(Entity(kind, name) for kind, name in names)
        columns = {entity.type: entity for entity in row}
        if len(columns) == len(row):  # Строку с неоднозначным значением колонки пропускаем.
            rows.append(columns)

    expanded = []
    for rel in relations:
        if rel.type not in {"HAS_PART", "IS_A", "SUPPLIED_BY", "INDICATES"}:
            continue
        left, right = RELATION_SIGNATURES[rel.type]
        for sample in rows:
            if sample.get(left) == rel.subject and sample.get(right) == rel.object:
                for row in rows:
                    if row.keys() == sample.keys():
                        expanded.append(Relation(row[left], rel.type, row[right]))
                        # В списке состава название узла — отдельное поле той же строки.
                        # Модель иногда пишет «узел» вместо конкретного значения IS_A.
                        if rel.type == "HAS_PART" and "Component" in row and "## Состав узлов" in text:
                            expanded.append(Relation(row["Part"], "IS_A", row["Component"]))
                break
    return expanded


def _bulletin_links(text: str, data: dict, result: ExtractionResult) -> list[Relation]:
    """Сверяем направление замены с явным указанием старой и новой деталей в бюллетене."""
    if not text.startswith("# Сервисный бюллетень"):
        return []
    before, marker, after = text.partition("Вместо неё устанавливается")
    if not marker or "снята с производства" not in before:
        return []
    parts = [e for e in result.entities if e.type == "Part"]
    old = {e for e in parts if e.name in find_codes(before)}
    new = {e for e in parts if e.name in find_codes(after.partition(".")[0])}
    if len(old) != 1 or len(new) != 1 or old == new:
        return []
    source, target = old.pop(), new.pop()
    replacement = Relation(source, "REPLACED_BY", target)
    links = []
    # Опечатку внутри связи отклоняем. Для независимого восстановления нужны обе
    # извлечённые сущности, тип замены от модели и поставщик именно новой детали.
    if replacement not in result.relations:
        proposed = any(r["type"] == "REPLACED_BY" and r["subject"] == source.name for r in data["relations"])
        supplied = any(r.type == "SUPPLIED_BY" and r.subject == target for r in result.relations)
        if not (proposed and supplied):
            return []
        links.append(replacement)
    for kind, name in find_names(before, vocabulary()):
        if kind == "Component" and f"({name})" in before.lower():
            links.append(Relation(source, "IS_A", Entity(kind, name)))
    return links


def _ground(chunk: Chunk, codes: list[str], data: dict) -> ExtractionResult:
    def checked(kind: str, raw: str) -> Entity | None:
        name = canonical_name(kind, raw, vocabulary())
        if not name or (kind in CODE_TYPES and name not in codes):
            return None
        return Entity(kind, name)

    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    for item in data["entities"]:
        entity = checked(item["type"], item["name"])
        if entity:
            result.entities.append(entity)
        else:
            result.dropped += 1
    for item in data["relations"]:
        source = checked(item["subject_type"], item["subject"])
        target = checked(item["object_type"], item["object"])
        if source and target and source != target:
            relation = Relation(source, item["type"], target)
            if relation.matches_schema():
                result.relations.append(relation)
                continue
        result.dropped += 1

    result.relations.extend(_expand_list(chunk.text, codes, result.relations))
    result.relations.extend(_bulletin_links(chunk.text, data, result))
    result.relations = list(dict.fromkeys(result.relations))
    for relation in result.relations:
        result.entities.extend((relation.subject, relation.object))
    result.entities = list(dict.fromkeys(result.entities))
    return result


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    codes = find_codes(chunk.text)
    sample = _sample(chunk.text)
    request = f"{sample}\n\n{_hint(sample)}"
    if sample.startswith("# Отчёт"):
        request += f" Коды: {', '.join(codes)}."
    elif codes:
        typed = [f"{code_type(code)}={code}" for code in find_codes(sample)]
        request += f" Коды: {', '.join(typed)}."
    for attempt in range(2):
        # Изменённый запрос при повторе обходит кеш предыдущего неполного JSON.
        prompt = request if not attempt else request + " Ответ строго по схеме, без пояснений и повторов."
        messages = [{"role": "system", "content": _PROMPT}, {"role": "user", "content": prompt}]
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=512)
        try:
            data = _parse(response.content)
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
        return _ground(chunk, codes, data)
    return ExtractionResult(chunk.chunk_id, chunk.doc_id)
