import copy
import unittest

import cv2
import numpy as np

from scripts.demo_interactive import InteractiveDemo
from scripts.precision_striker_env import PrecisionStrikerEnv


class CustomPaddleTests(unittest.TestCase):
    def test_reset_accepts_exact_position_and_rejects_overlap(self):
        env = PrecisionStrikerEnv(obstacles=0, randomize=False)
        try:
            obs, _ = env.reset(seed=1, options={"blocks": [], "puck_position": [.2, 0],
                                               "paddle_position": [.7, .2]})
            np.testing.assert_allclose(obs[:2], [.7, .2], atol=1e-6)
            with self.assertRaises(ValueError):
                env.reset(seed=1, options={"puck_position": [.2, 0], "paddle_position": [.2, 0]})
        finally:
            env.close()


class InteractiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = InteractiveDemo()

    @classmethod
    def tearDownClass(cls):
        cls.demo.env.close()

    def test_setup_play_edit_and_exact_replay(self):
        d = self.demo
        layout = dict(puck_position=[.1, .1], paddle_position=[.73, -.2],
                      puck_velocity=[.7, -.1], blocks=[[-.5, .2]])
        self.assertTrue(d.apply_layout(layout))
        initial = d.obs.copy()
        d.step()
        np.testing.assert_array_equal(d.obs, initial)
        d.action("Play / Pause")
        d.step()
        first_step = d.obs.copy()
        self.assertEqual(d.t, 1)
        d.action("Replay")
        np.testing.assert_array_equal(d.obs, initial)
        d.step()
        np.testing.assert_array_equal(d.obs, first_step)
        d.action("Edit setup")
        self.assertTrue(d.editing and d.paused)
        np.testing.assert_array_equal(d.obs, initial)

    def test_invalid_edit_keeps_layout_and_empty_blocks_stay_empty(self):
        d = self.demo
        before = copy.deepcopy(d.layout)
        bad = copy.deepcopy(before)
        bad["paddle_position"] = bad["puck_position"]
        self.assertFalse(d.apply_layout(bad))
        self.assertEqual(d.layout, before)
        d.action("Clear blocks")
        self.assertEqual(len(d.env.user_block_positions), 0)
        d.action("Replay")
        self.assertEqual(len(d.env.user_block_positions), 0)
        d.action("Edit setup")
        frame = d.frame()
        self.assertEqual(frame.shape, (790, 1330, 3))



if __name__ == "__main__":
    unittest.main()

