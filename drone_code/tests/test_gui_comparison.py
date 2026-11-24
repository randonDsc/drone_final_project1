import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gui_comparison import camera_pose, ComparisonView

class ViewTests(unittest.TestCase):
    def test_follow_keeps_distance_and_elevation(self):
        eye,target=camera_pose([[0,0,1],[10,0,1]], [3,2,1], 'follow', 5)
        np.testing.assert_allclose(target,[3,2,1])
        self.assertAlmostEqual(np.linalg.norm(eye-target),5)
        self.assertGreater(eye[2],target[2])

    def test_overview_does_not_move_with_drone(self):
        path=[[0,0,1],[10,0,1]]
        first=camera_pose(path,[0,0,1],'route',5)
        second=camera_pose(path,[10,0,1],'route',5)
        np.testing.assert_allclose(first,second)
        self.assertGreaterEqual(np.linalg.norm(first[0]-first[1]),15)

    def test_overlay_omits_nonfinite_segments(self):
        draw=Mock()
        ComparisonView.baseline_trace([[0,0,1],[1,0,1],[np.nan,0,1]],draw)
        starts,ends,colors,widths=draw.draw_lines.call_args.args
        self.assertEqual(len(starts),1)
        self.assertEqual(colors[0],(1.,.55,.05,1.))

    def test_pacing_only_sleeps_when_ahead(self):
        with patch('gui_comparison.time.perf_counter', return_value=100):
            view=ComparisonView([], 'manual',5,.5)
        with patch('gui_comparison.time.perf_counter',return_value=101), patch('gui_comparison.time.sleep') as sleep:
            view.pace(1)
            sleep.assert_called_once_with(1)
        with patch('gui_comparison.time.perf_counter',return_value=104), patch('gui_comparison.time.sleep') as sleep:
            view.pace(1)
            sleep.assert_not_called()

if __name__=='__main__':
    unittest.main()
