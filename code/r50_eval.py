"""Record the validation curve and retain both R50 model selections."""
import json
import math
from pathlib import Path

from mmdet.core import DistEvalHook, EvalHook


class _RecordScores:
    def evaluate(self, runner, results):
        score = super().evaluate(runner, results)
        work = Path(runner.work_dir)
        epoch = runner.epoch + 1
        row = {'epoch': epoch}
        row.update({k.split('/')[-1]: float(v) for k, v in runner.log_buffer.output.items()
                    if k.startswith('pts_bbox_NuScenes/')})
        if not all(math.isfinite(row[k]) for k in ('mAP', 'NDS')):
            raise ValueError('Invalid validation score')
        with (work / 'validation.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')

        path = work / 'best.json'
        best = json.loads(path.read_text()) if path.exists() else {}
        for metric in ('mAP', 'NDS'):
            if metric in best and row[metric] <= best[metric][metric]:
                continue
            filename = f'best_{metric}.pth'
            runner.save_checkpoint(str(work), filename_tmpl=filename, create_symlink=False)
            best[metric] = row.copy()
        path.write_text(json.dumps(best, indent=2) + '\n')
        return score


class R50Eval(_RecordScores, DistEvalHook):
    """Distributed evaluation, including one-rank torchrun."""


class R50SingleEval(_RecordScores, EvalHook):
    """Evaluation for a standalone Python process."""
