"""Check the released batch-32 schedule and project-relative entry points."""
import copy
import json
from pathlib import Path
import unittest

from train_large import DEFAULT_CONFIG, load_large_config


ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def test_both_stages_retain_original_batch32_schedule(self):
        self.assertEqual(DEFAULT_CONFIG, 'configs/train_magpie_large_pcflow_b32.json')
        for stage, steps, lr, forward, objective in [
                ('short', 1500, 2e-5, 4, 'latent_bridge'),
                ('full', 1200, 1e-5, 2, 'pcflow_internal')]:
            cfg = load_large_config(str(ROOT / DEFAULT_CONFIG), stage)
            self.assertEqual((cfg['micro_batch_size'], cfg['global_batch_size'],
                              cfg['gradient_accumulation_steps']), (4, 32, 1))
            self.assertEqual((cfg['max_steps'], cfg['learning_rate'],
                              cfg['loss_micro_batch_size'], cfg['objective']),
                             (steps, lr, forward, objective))
            self.assertEqual(cfg['save_every'], 100)
            self.assertEqual(cfg['pcflow_loss']['segments'], 1)
            self.assertFalse(cfg['pcflow_loss']['gradient_alignment'])

    def test_config_default_paths_are_relative(self):
        cfg = json.loads((ROOT / DEFAULT_CONFIG).read_text())

        def walk(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key in ('model_dir', 'dataset_dir', 'selected_shards',
                               'prompt_index', 'output_dir', 'data_dir'):
                        self.assertFalse(Path(item).is_absolute(), (key, item))
                        self.assertNotIn(':', item)
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)
        walk(cfg)

    def test_full_initializes_from_its_own_short_checkpoint(self):
        cfg = load_large_config(str(ROOT / DEFAULT_CONFIG), 'full')
        self.assertEqual(cfg['init_dit'], 'output/fastrender-large-pcflow/short/last')
        self.assertNotIn('init_lora', cfg)


if __name__ == '__main__':
    unittest.main()
