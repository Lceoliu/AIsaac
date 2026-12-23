import unittest


class LearningRateScheduleTest(unittest.TestCase):
    """SB3 progress_remaining runs 1 -> 0 over the learn() budget."""

    def test_shapes(self):
        try:
            from abplus_gym.gpu_ppo import LearningRateSchedule
        except ImportError:
            self.skipTest('torch / stable-baselines3 / sb3-contrib not installed')
        cos = LearningRateSchedule('cosine', 3e-4, 3e-5)
        self.assertAlmostEqual(cos(1.0), 3e-4)
        self.assertAlmostEqual(cos(0.5), 1.65e-4)
        self.assertAlmostEqual(cos(0.0), 3e-5)
        self.assertAlmostEqual(cos(-0.01), 3e-5)   # the budget's last partial rollout overshoots slightly
        lin = LearningRateSchedule('linear', 3e-4, 3e-5)
        self.assertAlmostEqual(lin(0.5), 1.65e-4)
        self.assertAlmostEqual(lin(0.1), 5.7e-5)
        self.assertEqual(LearningRateSchedule('constant', 3e-4, 3e-5)(0.3), 3e-4)
        with self.assertRaises(ValueError):
            LearningRateSchedule('step', 3e-4, 3e-5)


if __name__ == '__main__':
    unittest.main()
