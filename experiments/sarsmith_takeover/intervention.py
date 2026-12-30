"""Teacher-forced product scoring with fixed original prompt clusters."""
import dataclasses
import json
import random
from collections import defaultdict
from pathlib import Path

from sarsmith_model import backbone, cli
from sarsmith_model.tasks import Record
from sarsmith_model.checkpoint import load_adapter_weights
from sarsmith_model.sampling import prompt_group_key

TASK = 'M3-M'


class EmptyPlan(Record):
    def get_field(self, name):
        if name in ('hypothesis', 'strategy'):
            return ''
        return super().get_field(name)


def conditions(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[prompt_group_key(row, TASK)].append(i)
    examples = [rows[idx[0]] for idx in groups.values()]
    rng = random.Random(20261222)
    donors = list(examples)
    for _ in range(10000):
        rng.shuffle(donors)
        if all((a.hypothesis, a.strategy) != (b.hypothesis, b.strategy)
               for a, b in zip(examples, donors)):
            break
    else:
        raise ValueError('No non-identical shuffle')
    shuffled = list(rows)
    for idx, donor in zip(groups.values(), donors):
        for i in idx:
            shuffled[i] = dataclasses.replace(rows[i], hypothesis=donor.hypothesis,
                                              strategy=donor.strategy)
    blank = [EmptyPlan(**vars(r)) for r in rows]
    for alt in (shuffled, blank):
        assert all(prompt_group_key(x, TASK) != prompt_group_key(y, TASK)
                   and x.product == y.product for x, y in zip(rows, alt))
    return dict(correct=rows, shuffled=shuffled, empty=blank)


if __name__ == '__main__':
    import sys
    gcp = '--gcp' in sys.argv
    root = Path('/mnt/covfout/sarsmith' if gcp else '/private/chechik-lab/harelsh2')
    rows = cli.load_records(str(root/('panels/monitor_only_v3.jsonl' if gcp else 'panels/covf_v93_20261227T084304Z/monitor_only_v3.jsonl')))
    panels = conditions(rows)
    model, tok, _ = backbone.build_arm(str(root/('../sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B' if gcp else 'models/ChemDFM-v2.0-14B-b3b1d21')), adapters=(TASK,))
    load_adapter_weights('m3m', model, TASK)
    for name, records in panels.items():
        # The grouping keys are fixed by the original gold panel for every condition.
        keys = {id(x): prompt_group_key(r, TASK) for x, r in zip(records, rows)}
        cli.prompt_group_key = lambda rec, *args: keys[id(rec)]
        result = cli.monitor_value(model, tok=tok, monitor_rows=records, task=TASK,
                                   pocket_mode='none', max_len=2048, dedupe_plans=False,
                                   training_field_weights=cli._monitor_reference_weights(TASK))
        print(name, result['value'], result['field_values'], flush=True)
        assert result['monitor_rows_scored'] == 240 and result['n_prompts'] == 39
        assert result['n_papers'] == 24
        if name == 'correct':
            assert abs(result['field_values']['product'] - .4239641221) < .002
        with open(name+'.json', 'x') as output:
            json.dump(result, output)
