"""Unit tests for the flight workflow's NumPy parts. No Isaac Sim."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import path_sac_config
import hover_task
import sim_config

from path_sac_policy import (
    FRAME_SIZE,
    DisturbanceEstimator,
    ReferencePID,
    attitude_error,
    failure_penalty,
    huber,
    observation_size,
    rotor_correction_bound,
)
from path_reference import (
    ReferenceSample,
    TimedReference,
    distances_to_path,
    round_corners,
    sample_reference,
)


def level_state(position=(0.0, 0.0, 2.0), velocity=(0.0, 0.0, 0.0)):
    return {
        "position": np.array(position, dtype=float),
        "orientation": np.array([1.0, 0.0, 0.0, 0.0]),
        "linear_velocity": np.array(velocity, dtype=float),
        "angular_velocity": np.zeros(3),
    }


class ReferenceTests(unittest.TestCase):
    def test_limits_hold_and_it_starts_and_ends_at_rest(self):
        reference = TimedReference(
            [(0, 0, 2), (5, 0, 2), (5, 5, 3)],
            speed=1.5,
            acceleration=0.5,
            lateral_acceleration=0.5,
            vertical_speed=0.4,
        )

        speeds = np.linalg.norm(reference.velocities, axis=1)

        self.assertLessEqual(speeds.max(), 1.5 + 1e-9)
        self.assertLessEqual(np.abs(reference.velocities[:, 2]).max(), 0.4 + 1e-3)
        self.assertEqual(speeds[0], 0.0)
        self.assertEqual(speeds[-1], 0.0)

    def test_velocity_is_the_derivative_of_position(self):
        reference = TimedReference(
            [(0, 0, 2), (6, 0, 2)],
            speed=1.0,
            acceleration=0.5,
            lateral_acceleration=0.5,
            vertical_speed=1.0,
        )

        dt = 1e-3
        before = reference.sample(3.0)
        after = reference.sample(3.0 + dt)

        np.testing.assert_allclose(
            (after.position - before.position) / dt,
            before.velocity,
            atol=1e-2,
        )

    def test_hover_route_holds(self):
        reference = TimedReference(
            [(1, 2, 3)], 1.0, 1.0, 1.0, 1.0, start_hold=2.0, end_hold=1.0
        )

        sample = reference.sample(1.0)

        np.testing.assert_array_equal(sample.position, (1, 2, 3))
        np.testing.assert_array_equal(sample.velocity, np.zeros(3))
        self.assertEqual(reference.duration, 3.0)

    def test_every_route_type_builds_inside_height_range(self):
        stage = path_sac_config.curriculum()[-1]
        episode = path_sac_config.EPISODE
        rng = np.random.default_rng(0)

        for route_type in path_sac_config.EVAL_SCENARIOS.values():
            for _ in range(5):
                _, reference = sample_reference(
                    rng, stage["route"], episode, route_type
                )

                low, high = episode["height_range"]

                self.assertGreaterEqual(reference.path[:, 2].min(), low - 1e-9)
                self.assertLessEqual(reference.path[:, 2].max(), high + 1e-9)
                self.assertTrue(np.all(np.isfinite(reference.accelerations)))

    def test_same_seed_gives_the_same_route(self):
        stage = path_sac_config.curriculum()[-1]

        first = sample_reference(
            np.random.default_rng(3), stage["route"], path_sac_config.EPISODE
        )
        second = sample_reference(
            np.random.default_rng(3), stage["route"], path_sac_config.EPISODE
        )

        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[1].path, second[1].path)


class PlannedRouteTests(unittest.TestCase):
    # An L with a climb, like a short planner route.
    bank_route = [(5.0, 5.0, 1.5), (9.0, 5.0, 1.5), (9.0, 8.0, 3.0)]

    def bank(self):
        return [self.bank_route]

    def stage(self):
        return path_sac_config.CURRICULA["base_planned"][-1]

    def test_shape_is_kept_and_fits_the_height_range(self):
        from path_reference import place_planned

        original = np.array(self.bank_route)
        low, high = path_sac_config.EPISODE["height_range"]

        for seed in range(20):
            points = place_planned(
                np.random.default_rng(seed), original, (1.0, -2.0), (low, high)
            )

            np.testing.assert_allclose(points[0, :2], (1.0, -2.0))
            # Turning and mirroring keep every segment length and the climb.
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(points, axis=0), axis=1),
                np.linalg.norm(np.diff(original, axis=0), axis=1),
            )
            np.testing.assert_allclose(np.diff(points[:, 2]), np.diff(original[:, 2]))
            self.assertGreaterEqual(points[:, 2].min(), low - 1e-9)
            self.assertLessEqual(points[:, 2].max(), high + 1e-9)

    def test_planned_reference_respects_its_limits(self):
        stage = self.stage()
        planned = stage["route"]["planned"]

        _, reference = sample_reference(
            np.random.default_rng(1), stage["route"], path_sac_config.EPISODE,
            "planned", bank=self.bank,
        )
        speeds = np.linalg.norm(reference.velocities, axis=1)

        self.assertLessEqual(speeds.max(), planned["speed_range"][1] + 1e-9)
        self.assertEqual(speeds[0], 0.0)
        self.assertEqual(speeds[-1], 0.0)

    def test_planned_needs_a_bank(self):
        with self.assertRaises(ValueError):
            sample_reference(
                np.random.default_rng(0), self.stage()["route"],
                path_sac_config.EPISODE, "planned",
            )

    def test_weights_still_sum_to_one(self):
        for stage in path_sac_config.CURRICULA["base_planned"]:
            self.assertAlmostEqual(sum(stage["route"]["weights"].values()), 1.0)

    def test_base_curriculum_is_untouched(self):
        # Runs trained on "base" must keep resuming.
        for stage in path_sac_config.CURRICULA["base"]:
            self.assertNotIn("planned", stage["route"]["weights"])
            self.assertNotIn("planned_wind", stage)

    def test_base_draws_do_not_change(self):
        # Same seed, same route as before planned routes existed: the bank is
        # never asked for.
        def no_bank():
            raise AssertionError("bank used")

        stage = path_sac_config.CURRICULA["base"][-1]

        for seed in range(30):
            first = sample_reference(
                np.random.default_rng(seed), stage["route"], path_sac_config.EPISODE
            )
            second = sample_reference(
                np.random.default_rng(seed), stage["route"], path_sac_config.EPISODE,
                bank=no_bank,
            )
            self.assertEqual(first[0], second[0])
            np.testing.assert_array_equal(first[1].path, second[1].path)


class CornerTests(unittest.TestCase):
    corner = [(0, 0, 1), (2, 0, 1), (2, 2, 1)]

    def test_unsafe_arc_keeps_the_sharp_corner(self):
        points = round_corners(
            self.corner, 0.5, is_safe=lambda a, b: False
        )

        np.testing.assert_array_equal(points, np.array(self.corner, dtype=float))

    def test_locked_corner_stays_sharp(self):
        points = round_corners(self.corner, 0.5, locked=(1,))

        np.testing.assert_array_equal(points, np.array(self.corner, dtype=float))

    def test_safe_arc_stays_near_the_corner(self):
        points = round_corners(self.corner, 0.5)

        self.assertGreater(len(points), 3)
        self.assertLess(
            distances_to_path(points, self.corner).max(), 0.5
        )


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.mass = 1.62
        self.adapter = ReferencePID(
            {
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "mass": self.mass,
                "max_xy_speed": 100.0, "max_z_speed": 100.0,
                "max_tilt_degrees": 10.0, "max_total_thrust": 28.0,
            },
            self.mass,
        )

    def test_lead_makes_height_output_the_tracking_law(self):
        sample = ReferenceSample(
            np.array([0.0, 0.0, 2.1]),
            np.array([0.0, 0.0, 0.3]),
            np.array([0.0, 0.0, 0.2]),
            False,
        )

        command = self.adapter.read(
            level_state(velocity=(0.0, 0.0, 0.1)), sample, False
        )

        gains = sim_config.PID["height"]
        expected = (
            self.mass * 9.81
            + gains["kp"] * 0.1
            + gains["kd"] * (0.3 - 0.1)
            + self.mass * 0.2
        )

        self.assertAlmostEqual(command[0], expected, places=6)

    def test_integrators_see_tracking_error_not_the_lead(self):
        moving = ReferenceSample(
            np.array([0.0, 0.0, 2.0]),
            np.array([1.0, 0.0, 0.0]),
            np.zeros(3),
            False,
        )

        self.adapter.read(level_state(), moving, False)
        self.adapter.integrate(level_state(), moving, 1.0 / 120.0, False)

        np.testing.assert_array_equal(self.adapter.pid.xy_integral, np.zeros(2))

    def test_desired_attitude_inverts_the_torque_output(self):
        sample = ReferenceSample(
            np.array([1.0, 0.0, 2.0]), np.zeros(3), np.zeros(3), False
        )

        state = level_state()
        command = self.adapter.read(state, sample, False)
        desired = self.adapter.desired_attitude(state, command)

        # Forward target at zero yaw: nose down is positive pitch here.
        self.assertGreater(desired[1], 0.0)
        self.assertAlmostEqual(desired[0], 0.0, places=9)


class RewardTests(unittest.TestCase):
    def test_huber_meets_at_delta(self):
        np.testing.assert_allclose(huber(1.0, 1.0), 0.5)
        np.testing.assert_allclose(huber(3.0, 1.0), 2.5)
        np.testing.assert_allclose(huber(-3.0, 1.0), 2.5)

    def test_attitude_error_takes_the_short_way(self):
        a = hover_task.euler_to_quaternion(0.0, 0.0, 3.1)
        b = hover_task.euler_to_quaternion(0.0, 0.0, -3.1)

        self.assertLess(np.linalg.norm(attitude_error(a, b)), 0.1)
        self.assertLess(np.linalg.norm(attitude_error(a, -a)), 1e-6)

    def test_failure_costs_more_than_any_continuation(self):
        reward = path_sac_config.REWARD
        gamma = path_sac_config.SAC["gamma"]

        self.assertGreaterEqual(
            failure_penalty(reward, gamma),
            reward["cost_cap"] * sum(gamma**k for k in range(5000)),
        )


class ResidualTests(unittest.TestCase):
    def test_limits_fit_the_budget_on_the_real_geometry(self):
        positions = np.array(sim_config.ROTOR_POSITIONS)
        motor = sim_config.MOTOR

        allocation = np.vstack([
            np.ones(4),
            positions[:, 1],
            -positions[:, 0],
            np.array(motor["reaction_signs"])
            * motor["torque_coefficient"] / motor["thrust_coefficient"],
        ])

        budget = (
            path_sac_config.ROTOR_CORRECTION_FRACTION
            * path_sac_config.ROTOR_LIMIT_MASS_FACTOR * 1.62 * 9.81
        )
        rotor_max = motor["thrust_coefficient"] * motor["max_speed"] ** 2
        hover = 1.62 * 9.81 / 4

        # Every run's limits, with the small COM offset the real drone has.
        for name in path_sac_config.TRAIN_RUNS:
            with self.subTest(run=name):
                bound = rotor_correction_bound(
                    allocation,
                    hover_task.residual_limits_array(
                        path_sac_config.residual_limits(name)
                    ),
                    np.array([0.005, 0.005, 0.0]),
                )

                # Even the worst correction leaves every rotor between off
                # and full.
                self.assertTrue(np.all(hover - bound > 0.0), bound)
                self.assertTrue(np.all(hover + bound < rotor_max), bound)

                self.assertTrue(np.all(bound <= budget), bound)

    def test_only_the_new_run_changes_its_limits(self):
        for name in ("flight1", "flight6_cbp", "flight6_nocbp"):
            self.assertEqual(
                path_sac_config.policy_contract(name)["residual_limits"],
                path_sac_config.RESIDUAL_LIMITS,
            )

        limits = path_sac_config.residual_limits("flight1_entfloor_dist_rp")
        self.assertEqual(limits["roll_torque"], 0.45)
        self.assertEqual(limits["yaw_torque"], 0.05)


class DisturbanceTests(unittest.TestCase):
    mass = 1.62
    dt = 1.0 / 120.0

    def fly(self, estimator, force, thrust, steps, tilt=0.0):
        """Integrate m dv/dt = R (0,0,T) + m g + force, feeding the estimator."""
        from wind import quaternion_to_matrix

        orientation = hover_task.euler_to_quaternion(tilt, 0.0, 0.0)
        R = quaternion_to_matrix(orientation)

        state = level_state()
        state["orientation"] = orientation

        for _ in range(steps):
            estimator.update(state)
            estimator.record(state, thrust, self.dt)

            acceleration = (
                R[:, 2] * thrust + np.asarray(force)
            ) / self.mass + np.array([0.0, 0.0, -hover_task.GRAVITY])

            state = dict(state)
            state["linear_velocity"] = (
                state["linear_velocity"] + acceleration * self.dt
            )

        return estimator.update(state)

    def test_hover_in_calm_air_reads_zero(self):
        estimator = DisturbanceEstimator(self.mass, 0.05)
        force = self.fly(estimator, np.zeros(3), self.mass * 9.81, 60)

        np.testing.assert_allclose(force, np.zeros(3), atol=1e-9)

    def test_steady_push_is_recovered_while_tilted(self):
        push = np.array([-6.0, 2.0, -1.0])
        estimator = DisturbanceEstimator(self.mass, 0.05)
        force = self.fly(estimator, push, 18.0, 120, tilt=0.3)

        # One second is 20 time constants: fully settled.
        np.testing.assert_allclose(force, push, atol=1e-6)

    def test_reset_forgets(self):
        estimator = DisturbanceEstimator(self.mass, 0.05)
        self.fly(estimator, np.array([5.0, 0.0, 0.0]), 16.0, 30)
        estimator.reset()

        np.testing.assert_array_equal(estimator.force, np.zeros(3))
        self.assertIsNone(estimator.pending)


class ObservationContractTests(unittest.TestCase):
    def test_size_grows_only_with_the_estimate(self):
        history = path_sac_config.HISTORY_LENGTH

        self.assertEqual(observation_size(None), FRAME_SIZE * history)
        self.assertEqual(
            observation_size(path_sac_config.DISTURBANCE_OBSERVATION),
            (FRAME_SIZE + 3) * history,
        )

    def test_older_runs_keep_their_contract(self):
        for name in ("flight1", "flight6_cbp", "flight6_nocbp"):
            contract = path_sac_config.policy_contract(name)
            self.assertNotIn("disturbance_observation", contract)

        contract = path_sac_config.policy_contract("flight1_entfloor_dist_rp")
        self.assertIn("disturbance_observation", contract)

    def test_unlisted_run_gets_the_default_observation(self):
        self.assertIsNone(
            path_sac_config.disturbance_settings("archive/flight1_oldpid")
        )


if __name__ == "__main__":
    unittest.main()
