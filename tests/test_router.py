from logiops.agent.router import decide_tools


class FakeLLM:
    def __init__(self, content: str):
        self._content = content

    def invoke(self, prompt: str):
        class Response:
            content = self._content

        return Response()


def test_decide_tools_parses_multiple_tools():
    llm = FakeLLM("rag, sql")
    assert decide_tools(llm, "¿Por qué se retrasó mi pedido y qué dice el SLA?") == ["rag", "sql"]


def test_decide_tools_defaults_to_escalate_on_empty_response():
    llm = FakeLLM("ninguna")
    assert decide_tools(llm, "algo raro") == ["escalate"]


def test_decide_tools_ignores_invalid_values():
    llm = FakeLLM("rag, volando")
    assert decide_tools(llm, "pregunta") == ["rag"]


def test_decide_tools_parses_bulleted_list_format():
    llm = FakeLLM("- rag\n- sql")
    assert decide_tools(llm, "pregunta") == ["rag", "sql"]


def test_decide_tools_parses_backtick_wrapped_values():
    llm = FakeLLM("`rag`, `sql`")
    assert decide_tools(llm, "pregunta") == ["rag", "sql"]
