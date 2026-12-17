"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    if not graph.number_of_edges():
        return [Community(i, [node]) for i, node in enumerate(sorted(graph))]

    # Лувен перемешивает вершины, поэтому при фиксированном seed важен и начальный порядок.
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph))
    undirected.add_weighted_edges_from(sorted(graph.edges(data="weight", default=1)))
    # Невысокое разрешение сохраняет крупные группы моделей с общими деталями.
    groups = nx.community.louvain_communities(undirected, weight="weight", resolution=0.6, seed=7)
    return [Community(i, sorted(nodes)) for i, nodes in enumerate(sorted(groups, key=min))]


def _ranking(counts: Counter) -> str:
    names = sorted(counts, key=lambda name: (-counts[name], name))
    return ", ".join(f"{name}={counts[name]}" for name in names) or "нет сведений"


def community_context(community: Community, graph: nx.DiGraph) -> tuple[str, list[str]]:
    """Факты для сводки и их документы. Итоги по линейке считаем в группе самой линейки."""
    facts = []
    sources = set()

    def collect(attrs):
        sources.update(chunk.split("#")[0] for chunk in attrs.get("sources", []))

    for node in community.nodes:
        if graph.nodes[node]["type"] != "ProductLine":
            continue
        # Лувен может отделить одну из моделей от линейки. Обходим все её модели,
        # а не только те, которые остались вместе с ней после разбиения.
        models, components = Counter(), Counter()
        discontinued = set()
        for model, _, link in sorted(graph.in_edges(node, data=True)):
            if link["type"] != "BELONGS_TO":
                continue
            collect(link)
            models[graph.nodes[model]["name"]] = 0
            for _, target, edge in graph.out_edges(model, data=True):
                name = graph.nodes[target]["name"]
                if edge["type"] == "FAILED":
                    models[graph.nodes[model]["name"]] += edge["weight"]
                    components[name] += edge["weight"]
                    collect(edge)
                elif edge["type"] == "HAS_PART":
                    for _, _, change in graph.out_edges(target, data=True):
                        if change["type"] == "REPLACED_BY":
                            discontinued.add(name)
                            collect(edge)
                            collect(change)
        facts.extend(
            [
                f"Линейка {graph.nodes[node]['name']}. Отказы по моделям: {_ranking(models)}.",
                f"Отказы по узлам: {_ranking(components)}.",
                f"Снятые детали из руководств: {', '.join(sorted(discontinued)) or 'нет сведений'}.",
            ]
        )

    for u, v, edge in sorted(graph.subgraph(community.nodes).edges(data=True)):
        collect(edge)
        weight = f" ({edge['weight']})" if edge["type"] == "FAILED" else ""
        facts.append(f"{graph.nodes[u]['name']} {edge['type']} {graph.nodes[v]['name']}{weight}")
    if not facts:
        for node in community.nodes:
            facts.append(node)
            collect(graph.nodes[node])
    return "\n".join(facts), sorted(sources)


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    context, _ = community_context(community, graph)
    prompt = (
        "Напиши краткую сводку для диспетчера до 100 слов только по этим данным. "
        "Сначала передай готовые итоги каждой линейки: лидеры по отказам среди моделей и узлов "
        "с их числами, все снятые детали из руководств. Затем основные связи. "
        "Коды копируй точно. Ничего не пересчитывай."
    )
    reply = llm.chat(
        [{"role": "system", "content": prompt}, {"role": "user", "content": context}],
        max_tokens=300,
    )
    return " ".join(reply.content.split()[:150])
