"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Question(_Arguments):
    question: str = Field(pattern=r"\S")


class _Part(_Arguments):
    part_id: str = Field(pattern=r"^P-[0-9]{4}[A-Z]?$")


class _Stock(_Part):
    warehouse: Literal["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]


class _Order(_Stock):
    qty: int = Field(gt=0)
    model: str = Field(pattern=r"^(AR|BZ|GS)-[0-9]{3}$")


# У модели и у проверок перед вызовом один источник правил.
_TOOLS = {
    "search_knowledge": (_Question, "Поиск по документам. Передай вопрос пользователя целиком."),
    "summarize_topic": (_Question, "Обзор линейки, частота отказов и статистика по документам."),
    "check_stock": (_Stock, "Остаток детали на складе в штуках."),
    "get_price": (_Part, "Цена детали в рублях."),
    "create_service_order": (_Order, "Запрос подтверждения заказа. Только по прямой просьбе оформить заказ."),
}
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": arguments.model_json_schema()},
    }
    for name, (arguments, description) in _TOOLS.items()
]


def argument_error(name: str, args: dict) -> str | None:
    if name not in _TOOLS:
        return "Неизвестный инструмент."
    try:
        _TOOLS[name][0].model_validate(args)
    except ValidationError as exc:
        fields = ", ".join(str(err["loc"][0]) for err in exc.errors() if err["loc"])
        return f"Проверь аргументы по схеме инструмента ({fields})."
    return None


def _checked(name: str, function: Callable[..., dict]) -> Callable[..., dict]:
    def invoke(**args) -> dict:
        error = argument_error(name, args)
        if error:
            return {"error": error}
        try:
            return function(**args)
        except ErpNotFound as exc:
            return {"error": f"В ERP нет данных. {exc}", "refused": True}
        except ErpRejected as exc:
            return {"error": f"ERP отклонила запрос. {exc}"}

    return invoke


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    def search_knowledge(question: str) -> dict:
        result = local_search(question, kb, llm)
        return {"answer": result.text, "facts": result.facts, "sources": result.sources, "refused": result.refused}

    def summarize_topic(question: str) -> dict:
        result = global_search(question, kb, llm)
        return {"answer": result.text, "sources": result.sources, "refused": result.refused}

    handlers = {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": erp.get_stock,
        "get_price": erp.get_price,
        "create_service_order": erp.create_order,
    }
    return {name: _checked(name, handler) for name, handler in handlers.items()}
