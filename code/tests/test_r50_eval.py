import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from mmdet.core import DistEvalHook
from r50_eval import R50Eval


class TestR50Eval(unittest.TestCase):
    @patch.object(DistEvalHook, 'evaluate', return_value=None)
    def test_best_metrics_across_resume(self, evaluate):
        with TemporaryDirectory() as tmp:
            runner = SimpleNamespace(work_dir=tmp, log_buffer=SimpleNamespace(), save_checkpoint=Mock())
            for epoch, ap, nds in [(2, .91, .65), (4, .92, .64), (6, .90, .68)]:
                runner.epoch = epoch - 1
                runner.log_buffer.output = {'pts_bbox_NuScenes/mAP': ap, 'pts_bbox_NuScenes/NDS': nds}
                hook = object.__new__(R50Eval)
                hook.evaluate(runner, [])
            best = json.loads((Path(tmp) / 'best.json').read_text())
            self.assertEqual((best['mAP']['epoch'], best['NDS']['epoch']), (4, 6))
            self.assertEqual(runner.save_checkpoint.call_count, 4)
            self.assertEqual(len((Path(tmp) / 'validation.jsonl').read_text().splitlines()), 3)
