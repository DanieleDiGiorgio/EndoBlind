from core.schema import PreparedInput
from core.structured import build as build_structured


class StructuredPrompt:
    def apply(self, inp: PreparedInput, sample) -> PreparedInput:
        system, question = build_structured(sample.dataset, inp.question)
        return inp.replace(question=question, system=system)


PROMPTS = {"structured": StructuredPrompt()}
