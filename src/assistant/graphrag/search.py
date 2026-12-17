"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import re
from itertools import combinations, pairwise

import networkx as nx
from pydantic import BaseModel, Field, ValidationError

from assistant.graphrag.communities import community_context
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

NO_DATA = "в базе знаний не найдено"
FACT_LIMIT = 8000


class PartialAnswer(BaseModel):
    answer: str
    score: int = Field(strict=True, ge=0, le=10)


def _anchors(question: str, kb: KnowledgeBase) -> list[str]:
    anchors = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    if any(node not in kb.graph for node in anchors):
        return []
    for kind, name in find_names(question, kb.vocabulary):
        node = f"{kind}:{name}"
        # Например, название поставщика «КомпрессорМаш» содержит слово «компрессор».
        if node in kb.graph and re.search(rf"\b{re.escape(name)}\b", question, re.IGNORECASE):
            anchors.append(node)
    return anchors


def _edges(graph: nx.DiGraph, anchors: list[str], suppliers: bool) -> list[tuple[str, str]]:
    undirected = graph.to_undirected(as_view=True)
    if len(anchors) == 1:
        distances = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        return sorted(graph.subgraph(distances).edges, key=lambda e: (min(distances[n] for n in e), e))

    edges = set()
    for start, end in combinations(anchors, 2):
        for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
            for u, v in pairwise(path):
                edges.add((u, v) if graph.has_edge(u, v) else (v, u))

    # Продлеваем пути только в направлении от снятой детали к новой.
    # Для вопроса о поставщике нужна также связь от актуальной детали.
    pending = {n for edge in edges for n in edge if graph.nodes[n]["type"] == "Part"}
    visited = set()
    while pending:
        part = pending.pop()
        visited.add(part)
        for target, attrs in graph[part].items():
            if attrs["type"] == "REPLACED_BY":
                edges.add((part, target))
                if target not in visited:
                    pending.add(target)
            elif suppliers and attrs["type"] == "SUPPLIED_BY":
                edges.add((part, target))
    return sorted(edges)


def _answer(text: str, facts: list[str], sources: set[str]) -> Answer:
    text = text.strip()
    unknown = set(find_codes(text)) - set(find_codes("\n".join(facts)))
    refused = not text or text.lower().startswith(NO_DATA) or bool(unknown)
    return Answer(NO_DATA if refused else text, sources=sorted(sources), facts=facts, refused=refused)


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    graph = kb.graph
    anchors = _anchors(question, kb)
    facts, lines, sources = [], [], set()
    length = 0
    for u, v in _edges(graph, anchors, suppliers="постав" in question.lower()):
        edge = graph[u][v]
        fact = f"{graph.nodes[u]['name']} -{edge['type']}-> {graph.nodes[v]['name']}"
        if edge["type"] == "FAILED":
            fact += f" (отказов: {edge['weight']})"
        line = f"{len(lines) + 1}. {fact}"
        length += len(line) + bool(lines)
        if length > FACT_LIMIT:
            break
        lines.append(line)
        facts.append(fact)
        sources.update(chunk.split("#")[0] for chunk in edge["sources"])

    if not facts:
        return Answer(NO_DATA, refused=True)

    prompt = (
        "Ответь кратко только по фактам. Коды копируй точно. REPLACED_BY ведёт от снятой детали к новой. "
        "Для заказа и поставщика используй последнюю деталь цепочки и укажи её код. "
        "Цены и остатки проверяются отдельно в ERP. "
        f"Если сведений нет, напиши «{NO_DATA}»."
    )
    context = "\n".join(lines)
    reply = llm.chat(
        [{"role": "system", "content": prompt}, {"role": "user", "content": f"{context}\n\n{question}"}],
        max_tokens=128,
    )
    return _answer(reply.content, facts, sources)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    prompt = (
        "По сводке дай ответ в несколько слов с точными кодами и числами. "
        'JSON: answer и полезность score от 0 до 10. Нет прямых данных: {"answer":"","score":0}.'
    )
    partials, sources = [], set()
    for community in kb.communities:
        reply = llm.chat(
            [{"role": "system", "content": prompt}, {"role": "user", "content": f"{community.summary}\n\n{question}"}],
            json_schema=MAP_SCHEMA,
            max_tokens=64,
        )
        try:
            partial = PartialAnswer.model_validate_json(reply.content)
        except ValidationError:
            continue
        if partial.score > 0 and partial.answer.strip():
            partials.append(partial.answer.strip())
            _, documents = community_context(community, kb.graph)
            sources.update(documents)

    if not partials:
        return Answer(NO_DATA, refused=True)

    context = "\n".join(partials)
    prompt = f"Объедини частичные ответы кратко, сохрани коды и числа. Если ответа нет, напиши «{NO_DATA}»."
    reply = llm.chat(
        [{"role": "system", "content": prompt}, {"role": "user", "content": f"{context}\n\n{question}"}],
        max_tokens=128,
    )
    return _answer(reply.content, partials, sources)
