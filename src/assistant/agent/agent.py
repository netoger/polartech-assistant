"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS, argument_error
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

_SYSTEM = (
    "Ты диспетчер ПолярТех. Отвечай кратко по результатам инструментов. "
    "Для обзора линейки и частоты отказов вызови summarize_topic. "
    "Для точного вопроса или если нет номера детали вызови search_knowledge с исходным вопросом целиком. "
    "Бери последнюю замену детали. Остаток узнай через check_stock, цену через get_price. "
    "Укажи артикул и запрошенные числа с единицами. Ноль на складе отличается от отсутствия данных. "
    "Только если просят оформить заказ и назвали количество, вызови create_service_order. "
    "При нехватке данных ответь «В базе знаний не найдено»."
)
_REFUSAL = "В базе знаний не найдено."
_ORDER = "create_service_order"
_UNAVAILABLE = "Данные ERP получить не удалось."
_NUMBER = re.compile(r"(?<![\w-])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?=$|[^\w-]|руб|шт|ед\.)", re.I)
_CODE = re.compile(r"\b[^\W\d_]{1,2}[- ]?\d{2,4}[^\W\d_]?\b")


def _without_codes(text: str) -> str:
    # Цифры в записи «AR 210» не должны подтверждать заказ 210 штук.
    return _CODE.sub(lambda m: " " if normalize_code(m[0]) else m[0], text)


def _numbers(text: str) -> set[str]:
    return {"".join(n.split()) for n in _NUMBER.findall(_without_codes(text))}


def _grounded(text: str, question: str, evidence: str, results: list[dict]) -> bool:
    """Проверяем факты по наблюдениям. Аргументы модели и сообщения об ошибках не служат доказательством."""
    if not set(find_codes(text)) <= set(find_codes(evidence)):
        return False
    if not _numbers(text) <= _numbers(evidence):
        return False
    # Одинаковое число в цене и в остатке имеет разный смысл.
    asked = _numbers(question)
    prices = asked | {str(r["price_rub"]) for r in results if "price_rub" in r}
    quantities = asked | {str(r["qty"]) for r in results if "qty" in r}
    clean = _without_codes(text.lower())
    for match in _NUMBER.finditer(clean):
        value = "".join(match[0].split())
        before, after = clean[: match.start()], clean[match.end() :].lstrip()
        if after.startswith(("руб", "₽")) or re.search(r"(?:цена|стоит)\s*[:–—-]?\s*$", before):
            if value not in prices:
                return False
        elif after.startswith(("шт", "ед.")) or re.search(r"(?:остаток|наличии|складе)\s*[:–—-]?\s*$", before):
            if value not in quantities:
                return False
    # Успешный заказ возвращается прямо из ERP, без генерации номера моделью.
    return not re.search(r"\bSO-\d+|заказ\s+(?:создан|оформлен)", text, re.I)


def _clarify_order(question: str, args: dict) -> str | None:
    text = _without_codes(question.lower())
    # Не принимаем за количество сумму в рублях, дробь или часть другого числа.
    text = re.sub(r"\d+[.,]\d+|\d[\d ]*\s*(?:руб\w*|₽)", "", text)
    if str(args["qty"]) not in _numbers(text):
        return "Сколько штук заказать?"
    if args["model"] not in find_codes(question):
        return "Для какой модели оформить заказ?"
    if args["warehouse"].lower().rstrip("аь") not in text:
        return "На какой склад оформить заказ?"
    action = r"(?:закаж|заказ|оформ|подготов|созда)"
    if not re.search(rf"\b{action}", text) or re.search(rf"\bне\s+(?:нужно\s+)?{action}", text):
        return "Оформить заказ?"
    return None


def _invoke(tool: Callable[..., dict], args: dict) -> dict:
    for _ in range(3):
        try:
            return tool(**args)
        except ErpUnavailable:
            continue
    return {"error": _UNAVAILABLE}


def _partial(results: list[dict], reason: str) -> str:
    facts = []
    for result in results:
        if result.get("answer"):
            facts.append(result["answer"])
        if "price_rub" in result:
            facts.append(f"{result.get('part_id', '')} стоит {result['price_rub']} руб.")
        if "qty" in result:
            facts.append(f"{result.get('part_id', '')}, склад {result.get('warehouse', '')} — {result['qty']} шт.")
    return " ".join([*dict.fromkeys(facts), reason])


def _next_request(question: str, steps: list[ToolStep]) -> str:
    """Напоминаем модели, какие данные ещё нужно получить за пределами документов."""
    completed = {step.tool for step in steps if not step.error}
    text = question.lower()
    needed = []
    order = re.search(r"\b(?:оформ|закажи|закажите|создай заказ)", text) and _numbers(question)
    if "check_stock" not in completed and re.search(
        r"остат|наличи|есть ли|сколько штук" if order else r"склад|остат|наличи", text
    ):
        needed.append("check_stock")
    if "get_price" not in completed and re.search(r"стоит|стоимост|цен[ауые]|ценой", text):
        needed.append("get_price")
    if order:
        needed.append("create_service_order")
    if not needed:
        return ""
    answer = (steps[-1].result or {}).get("answer", "")
    parts = [code for code in find_codes(answer) if code.startswith("P-")]
    target = parts[0] if len(parts) == 1 else "последней актуальной детали"
    return f"Для {target} вызови " + ", ".join(needed) + ". Возьми остальные параметры из исходного запроса."


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    system = _SYSTEM
    codes = find_codes(question)
    if codes and not any(code.startswith("P-") for code in codes):
        system += (
            " Сначала обязательно вызови search_knowledge с полным вопросом пользователя. "
            "Код ошибки и код модели нельзя использовать вместо part_id."
        )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    steps: list[ToolStep] = []
    sources: list[str] = []
    results: list[dict] = []
    cache: dict[tuple, dict] = {}
    evidence = question
    corrected = False
    reminded = False

    while len(steps) < max_steps:
        response = llm.chat(messages, tools=TOOL_SCHEMAS, max_tokens=192)
        messages.append(response.as_message())
        if not response.tool_calls:
            text = response.content.strip()
            if not steps and not reminded and not text.endswith("?"):
                reminded = True
                messages.append({"role": "user", "content": "Сначала проверь исходный вопрос через инструмент."})
                continue
            if not _grounded(text, question, evidence, results):
                if corrected:
                    return AgentResult(_REFUSAL, steps, sources, refused=True)
                corrected = True
                messages.append({"role": "user", "content": "Исправь ответ. Бери коды и числа только из инструментов."})
                continue
            if not text or "в базе знаний не найдено" in text.lower() or (not steps and not text.endswith("?")):
                return AgentResult(_REFUSAL, steps, sources, refused=True)
            return AgentResult(text, steps, sources)

        for call in response.tool_calls:
            if len(steps) >= max_steps:
                break
            name, args = call.name, call.arguments
            step = ToolStep(name, args)
            steps.append(step)
            error = argument_error(name, args) if name in tools else "Неизвестный инструмент."
            if not error and "part_id" in args and args["part_id"] not in find_codes(evidence):
                error = "Номер детали неизвестен. Сначала вызови search_knowledge."
            if name == _ORDER and "qty" not in args and "_raw" not in args and not _numbers(question):
                step.error = "Количество не указано."
                return AgentResult("Сколько штук заказать?", steps, sources)
            if not error and name == _ORDER:
                clarification = _clarify_order(question, args)
                if clarification:
                    step.error = clarification
                    return AgentResult(clarification, steps, sources)
                if confirm is not True:
                    step.error = "Требуется подтверждение."
                    prompt = (
                        f"Подтвердите заказ {args['part_id']} для {args['model']}. "
                        f"Склад {args['warehouse']}, количество {args['qty']}."
                    )
                    return AgentResult(
                        prompt, steps, sources, needs_confirmation=True, pending_action={"tool": name, "args": args}
                    )

            if error:
                result = {"error": error}
            else:
                key = (name, tuple(sorted(args.items())))
                if key not in cache:
                    cache[key] = _invoke(tools[name], args)
                result = cache[key]
            step.result = result
            step.error = result.get("error")
            sources = list(dict.fromkeys([*sources, *result.get("sources", [])]))
            if step.error == _UNAVAILABLE:
                return AgentResult(_partial(results, _UNAVAILABLE), steps, sources)
            retry_local = result.get("refused") and name == "summarize_topic" and codes and not reminded
            if result.get("refused") and not results and not retry_local:
                reason = f"{_REFUSAL} {step.error}" if step.error else _REFUSAL
                return AgentResult(reason, steps, sources, refused=True)
            # Имена документов показываем пользователю отдельно от контекста модели.
            observed = {k: v for k, v in result.items() if k != "sources"}
            if not step.error and not result.get("refused"):
                if name == _ORDER:
                    return AgentResult(f"Заказ {result['order_id']} создан.", steps, sources)
                if result not in results:
                    results.append(result)
                    evidence += "\n" + str(observed)
            messages.append(tool_message(call, observed))
        # Уточнение добавляем после всех результатов из одного сообщения с вызовами.
        if not reminded and steps and steps[-1].result:
            last = steps[-1]
            cue = ""
            if last.tool == "summarize_topic" and last.result.get("refused") and codes:
                cue = "Проверь конкретный код через search_knowledge с исходным вопросом."
            elif last.error and "part_id" in last.args and not results:
                cue = "Уточни номер детали через search_knowledge по полному исходному вопросу."
            elif last.tool == "search_knowledge" and not last.error and not last.result.get("refused"):
                cue = _next_request(question, steps)
            if cue:
                reminded = True
                messages.append({"role": "user", "content": cue})

    return AgentResult(_partial(results, "Работа прервана. Достигнут лимит шагов."), steps, sources)
