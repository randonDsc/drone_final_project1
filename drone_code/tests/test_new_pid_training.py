"""Guard the new PID training run against accidental algorithm/config changes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import path_sac_config as cfg


class NewPidRunTests(unittest.TestCase):
    def test_fresh_standard_sac_preset(self):
        with patch.object(cfg, 'TRAIN_RUN', 'colin_sac_new_pid_v1'), patch.object(cfg, 'RESUME', None):
            run = cfg.train_settings()
            self.assertEqual(run['mode'], 'fresh')
            self.assertIsNone(run['resume_model'])
            self.assertEqual(run['total_timesteps'], 1500000)
            self.assertEqual(cfg.sac_settings()['policy_kwargs']['net_arch'], {'pi':[256,256], 'qf':[256,256]})
            self.assertIsNone(cfg.continual_backprop_settings())
            self.assertEqual(cfg.curriculum()[0]['wind']['mean_speed_range'], (10.,14.))
            self.assertEqual(cfg.curriculum()[-1]['wind']['mean_speed_range'], (16.,22.))

    def test_changed_thrust_budget_invalidates_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            cfg.write_contract(folder)
            self.assertIsNone(cfg.incompatibility(folder/'final_model.zip'))
            contract = json.loads((folder/cfg.CONTRACT_FILE).read_text())
            contract['policy']['thrust_envelope']['usable_fraction'] = .5
            (folder/cfg.CONTRACT_FILE).write_text(json.dumps(contract))
            self.assertIn('thrust_envelope', cfg.incompatibility(folder/'final_model.zip'))

    def test_optional_event_mixture_is_recorded(self):
        with patch.object(cfg, 'WIND_TRAINING', {'test':True}):
            self.assertEqual(cfg.training_contract()['wind_training'], {'test':True})

if __name__ == '__main__':
    unittest.main()
