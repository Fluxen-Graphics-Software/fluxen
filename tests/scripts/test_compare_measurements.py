import unittest

from scripts.compare_measurements import summarize


class PairedMeasurementsTests(unittest.TestCase):
    def measurement(self):
        return {
            "version": 1,
            "candidate": "w01-C01",
            "metric": "latency",
            "unit": "ms",
            "better": "lower",
            "workload": "fixture A",
            "environment": "local release run",
            "command": "run a balanced comparison",
            "before": {"build": "baseline", "samples": [10, 20, 10]},
            "after": {"build": "candidate", "samples": [8, 18, 11]},
        }

    def test_three_pair_summary_is_a_rejection_only_pilot(self):
        summary = summarize(self.measurement())
        self.assertEqual(summary["evidence_scope"], "rejection-pilot")
        self.assertEqual(summary["before_median"], 10)
        self.assertEqual(summary["after_median"], 11)
        self.assertAlmostEqual(summary["median_paired_improvement_pct"], 10)
        self.assertAlmostEqual(summary["paired_mad_pct_points"], 10)
        self.assertEqual(summary["improved_pairs"], 2)

    def test_higher_direction_remains_descriptive(self):
        record = self.measurement()
        record["before"]["samples"] = [10] * 5
        record["after"]["samples"] = [12] * 5
        record["better"] = "higher"
        summary = summarize(record)
        self.assertEqual(summary["evidence_scope"], "descriptive")
        self.assertEqual(summary["median_paired_improvement_pct"], 20)
        self.assertEqual(summary["improved_pairs"], 5)

    def test_median_stays_finite_for_large_finite_samples(self):
        record = self.measurement()
        record["before"]["samples"] = [1e308] * 4
        record["after"]["samples"] = [1e308] * 4
        summary = summarize(record)
        self.assertEqual(summary["before_median"], 1e308)
        self.assertEqual(summary["after_median"], 1e308)
        self.assertEqual(summary["median_paired_improvement_pct"], 0)

    def test_rejects_wrong_pair_counts_bad_values_or_same_build(self):
        for samples in ([10, 20], [10, 20, 30, 40], [10, 0, 5],
                        [10, True, 5], [10, float("inf"), 5], [10, float("nan"), 5]):
            with self.subTest(samples=samples):
                record = self.measurement()
                record["after"]["samples"] = samples
                with self.assertRaises(ValueError):
                    summarize(record)
        record = self.measurement()
        record["after"]["build"] = record["before"]["build"]
        with self.assertRaises(ValueError):
            summarize(record)


if __name__ == "__main__":
    unittest.main()
