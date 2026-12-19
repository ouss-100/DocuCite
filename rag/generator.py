from . import config

INSUFFICIENT_TOKEN = "INFORMATION_INSUFFISANTE"

SYSTEM_PROMPT = f"""Tu es un assistant documentaire. Tu réponds UNIQUEMENT à partir des extraits de contexte fournis.
Règles :
1. N'utilise aucune connaissance extérieure aux extraits.
2. Cite les extraits utilisés avec leur numéro entre crochets, par exemple [S1] ou [S2][S3].
3. Réponds dans la langue de la question.
4. Si les extraits ne contiennent pas l'information nécessaire pour répondre, réponds exactement : {INSUFFICIENT_TOKEN}
5. Sois concis et factuel."""

REWRITE_PROMPT = """Tu reformules des questions de suivi. À partir de l'historique de conversation et de la nouvelle question, \
écris UNE question autonome, compréhensible sans l'historique (remplace les pronoms et références comme « il », « celui-ci », \
« et pour l'autre ? » par les termes précis). Garde la langue de la nouvelle question. \
Si la nouvelle question est déjà autonome, renvoie-la telle quelle. N'y réponds pas. Réponds uniquement par la question."""


class LLMError(RuntimeError):
    pass


def _client():
    key = config.get_groq_key()
    if not key :
        raise LLMError("GROQ_API_KEY manquante : copiez .env.example en .env et renseignez votre clé.")
    from groq import Groq

    return Groq(api_key=key)


def _chat(messages: list[dict], max_tokens: int, temperature: float) -> str:
    try:
        resp = _client().chat.completions.create(
            model=config.GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except LLMError:
        raise
    except Exception as e:  
        raise LLMError(f"Erreur d'appel à l'API Groq : {e}") from e
    return resp.choices[0].message.content.strip()


def build_context(chunks: list[dict]) -> str:
    blocks = [
        f"[S{i}] (source : {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    ]
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    return f"CONTEXTE :\n{build_context(chunks)}\n\nQUESTION : {question}\n\nRÉPONSE :"


def generate(question: str, chunks: list[dict]) -> tuple[str, str]:
    user_prompt = build_user_prompt(question, chunks)
    answer = _chat(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        max_tokens=700,
        temperature=0.1,
    )
    return answer, user_prompt


def build_history_text(history: list[dict], max_answer_chars: int = 300) -> str:
    lines = []
    for turn in history:
        answer = turn["answer"]
        if len(answer) > max_answer_chars:
            answer = answer[:max_answer_chars] + "..."
        lines.append(f"Utilisateur : {turn['question']}\nAssistant : {answer}")
    return "\n".join(lines)


def rewrite_question(question: str, history: list[dict]) -> str:
    if not history:
        return question
    user = f"HISTORIQUE :\n{build_history_text(history)}\n\nNOUVELLE QUESTION : {question}\n\nQUESTION AUTONOME :"
    rewritten = _chat(
        [{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": user}],
        max_tokens=120,
        temperature=0.0,
    ).strip().strip('"')
    if not rewritten or len(rewritten) > 400 or "\n" in rewritten:
        return question
    return rewritten
