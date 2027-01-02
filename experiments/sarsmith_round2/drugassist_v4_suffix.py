"""Soft repeated peptide penalty, generated suffix only. No stopping overrides."""
from transformers import LogitsProcessorList


class SuffixPenalty:
    def __init__(self, prompt_length):
        self.start = prompt_length
        self.counts = {}

    def __call__(self, input_ids, scores):
        assert input_ids.size(0) == 1
        tokens = input_ids[0, self.start:]
        if len(tokens) < 17:
            return scores
        tail = tokens[-17:].tolist()
        row = self.counts.setdefault(tuple(tail[:-1]), {})
        row[tail[-1]] = row.get(tail[-1], 0) + 1
        for token, count in self.counts.get(tuple(tail[1:]), {}).items():
            if count >= 2:
                scores[0, token] -= min(10., 3. * (count - 1))
        return scores


def wrap(model):
    original = model.generate

    def generate(**kwargs):
        assert 'logits_processor' not in kwargs
        proc = SuffixPenalty(kwargs['input_ids'].size(1))
        return original(logits_processor=LogitsProcessorList([proc]), **kwargs)
    model.generate = generate
    return original
