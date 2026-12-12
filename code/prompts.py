"""Prompting strategies. Each builds a chat (list of messages) for one problem.

Worked solutions used in few-shot prompts come only from the open teacher model (Qwen3-4B),
checked against the train answers (see teacher.py); never from a proprietary model.
"""

FORMAT_RULES = (
    "Формат відповіді: ціле число без пробілів (1220); десятковий дріб з крапкою без зайвих нулів (17.7); "
    "звичайний дріб a/b у нескоротному вигляді (9/10). Якщо всі числа в умові цілі, а результат не цілий, "
    "запиши його звичайним дробом. Одиниці виміру не пиши."
)

SYS_DIRECT = (
    "Ти розв'язуєш задачі з математики для 5 класу. Не пиши розв'язання, "
    "дай лише відповідь у форматі «Відповідь: <число>». " + FORMAT_RULES
)

SYS_COT = (
    "Ти уважний учитель математики 5 класу. Розв'яжи задачу крок за кроком: коротко запиши дії, "
    "кожне обчислення виконуй окремо й перевіряй (для багатоцифрових чисел — стовпчиком, по розрядах). "
    "В останньому рядку напиши «Відповідь: <число>». " + FORMAT_RULES
)

SYS_PLAN = (
    "Ти уважний учитель математики 5 класу. Спочатку склади короткий план: що дано, що треба знайти, "
    "які дії потрібні. Потім виконай план по кроках, перевіряючи кожне обчислення. "
    "В останньому рядку напиши «Відповідь: <число>». " + FORMAT_RULES
)

SYS_TOOL = (
    "Ти розв'язуєш задачі з математики для 5 класу за допомогою Python. Спочатку коротко (1–3 речення) поясни, "
    "які дії потрібні і що саме питають. Потім напиши один блок ```python```, у якому всі обчислення виконує "
    "Python, а результат записано у змінну answer. Числа вручну не обчислюй.\n"
    "Правила для коду:\n"
    "- цілі числа: звичайні операції +, -, *, //, %, **; остача від ділення a на b — a % b; НСД і НСК — gcd(a, b), lcm(a, b);\n"
    "- ділення цілих чисел, яке може дати не ціле число: Fraction(a, b) (звичайний дріб у нескоротному вигляді);\n"
    "- десяткові дроби з умови пиши рядком: Decimal('26.38'); не змішуй Decimal з Fraction чи float і не використовуй float;\n"
    "- answer — саме те число, про яке питає задача (наприклад, лише чисельник, лише остача, кількість чисел), "
    "без одиниць виміру; результат у тих самих одиницях, які вимагає питання."
)

SYSTEMS = {"direct": SYS_DIRECT, "cot": SYS_COT, "plan": SYS_PLAN, "tool": SYS_TOOL}


def user_msg(row):
    return f"Тема: {row['skill_title']}\nЗадача: {row['statement']}"


def build_chat(row, strategy, shots=()):
    """strategy: direct | cot | plan | tool, optionally prefixed 'fs_' with shots=[(row, solution_text), ...]."""
    base = strategy.removeprefix("fs_")
    sys_prompt = SYSTEMS[base]
    msgs = []
    first = True
    for srow, sol in shots:
        content = user_msg(srow)
        if first:
            content = sys_prompt + "\n\n" + content
            first = False
        msgs += [{"role": "user", "content": content}, {"role": "assistant", "content": sol}]
    content = user_msg(row)
    if first:
        content = sys_prompt + "\n\n" + content
    msgs.append({"role": "user", "content": content})
    return msgs


def is_tool(strategy):
    return strategy.removeprefix("fs_") == "tool"
