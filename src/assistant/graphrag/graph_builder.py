"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

from collections import defaultdict

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult, Relation


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    nodes: dict[Entity, set[str]] = defaultdict(set)
    edges: dict[Relation, set[str]] = defaultdict(set)
    for result in results:
        for entity in result.entities:
            nodes[entity].add(result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema() or relation.subject == relation.object:
                continue
            nodes[relation.subject].add(result.chunk_id)
            nodes[relation.object].add(result.chunk_id)
            edges[relation].add(result.chunk_id)

    graph = nx.DiGraph(conflicts=0)
    for entity, sources in nodes.items():
        graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=sorted(sources))
    for relation, sources in edges.items():
        start, end = relation.subject.node_id, relation.object.node_id
        if relation.type == "REPLACED_BY":
            reverse = Relation(relation.object, relation.type, relation.subject)
            if reverse in edges:
                # Оба направления проверяем по полному набору источников, пару считаем один раз.
                if start < end:
                    graph.graph["conflicts"] += 1
                if len(sources) <= len(edges[reverse]):
                    continue
        graph.add_edge(start, end, type=relation.type, weight=len(sources), sources=sorted(sources))
    return graph
