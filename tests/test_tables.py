"""Consistency checks for the reported aggregates in Tables 1–8."""
from itertools import product
from statistics import mean, stdev
import unittest

from experiments.sea_trials.paired import wilson
from verify import config, rows


class ReportedTables(unittest.TestCase):
    def assert_quartiles(self, row, name, middle=None):
        median = float(row[middle or "median_" + name])
        self.assertLessEqual(float(row["q1_" + name]), median)
        self.assertLessEqual(median, float(row["q3_" + name]))

    def test_benchmark_counts_and_exposure(self):
        for row in rows("benchmark"):
            view = row["view"]
            subsets = [s for s in rows("splits") if s["view"] == view]
            for key in ("sorties", "clips", "frames", "person_frames", "trajectories"):
                self.assertEqual(int(row[key]), sum(int(s[key]) for s in subsets))
            self.assertEqual(int(row["total_boxes"]), sum(int(row[k + "_boxes"])
                             for k in ("person", "craft", "vessel")))
            self.assertEqual(int(row["primary_far_min"]) + int(row["supplementary_far_min"]), 300)
            test = next(s for s in subsets if s["subset"] == "test")
            for name, field in (("sorties", "sorties"), ("person_trajectories", "trajectories"),
                                ("person_frames", "person_frames")):
                if row["supplementary_" + name]:
                    self.assertEqual(int(test[field]) + int(row["supplementary_" + name]),
                                     int(row["pooled_" + name]))

    def test_per_class_ap_and_seed_variation(self):
        for row in rows("class_metrics"):
            view = row["view"]
            model = next(r for r in rows("detection")
                         if r["method"] == "SAR-DVNet" and r["view"] == view)
            self.assertEqual(row["person_ap50_pct"], model["person_ap50_pct"])
            ap = [float(row[k + "_ap50_pct"]) for k in ("person", "craft", "vessel")]
            self.assertAlmostEqual(mean(ap), float(model["map50_pct"]), delta=.05)
            rates = [int(r["events"]) / float(r["hours"])
                     for r in rows("false_alarms") if r["view"] == view]
            self.assertAlmostEqual(stdev(rates), float(row["far_sd_per_h"]))
            self.assertLess(float(row["median_count_poisson95_low_per_h"]), mean(rates))
            self.assertGreater(float(row["median_count_poisson95_high_per_h"]), mean(rates))

    def test_component_ablation(self):
        ablations = {(r["egsa"], r["lprm"], r["lqe"]): r for r in rows("components")}
        self.assertEqual(set(ablations), set(product("01", repeat=3)))
        full = ablations["1", "1", "1"]
        base = ablations["0", "0", "0"]
        for row in rows("detection"):
            if row["method"] == "SAR-DVNet":
                prefix = row["view"] + "_"
                for metric in ("map50_pct", "far_per_h", "size_mb"):
                    self.assertEqual(full[prefix + metric], row[metric])
                self.assertEqual(float(base[prefix + "added_latency_ms"]), 0)
        self.assertEqual({r["matched_aerial_frames"] for r in ablations.values()}, {"1412"})
        self.assertAlmostEqual(float(full["rmse_sd_m"]), .04)

    def test_challenge_strata_and_external_support(self):
        reference, = rows("condition_reference")
        external = [r for r in rows("conditions") if r["cohort"] == "external"]
        for view, total in (("aerial", 23), ("surface", 15)):
            self.assertEqual(sum(int(r[view + "_person_trajectories"]) for r in external), total)
            for row in rows("conditions"):
                if row["cohort"] == "benchmark":
                    for metric in ("recall_pct", "p95_gap_s"):
                        name = view + "_" + metric
                        delta = view + "_delta_" + metric.replace("pct", "pp")
                        self.assertAlmostEqual(float(row[name]) - float(reference[name]),
                                               float(row[delta]))
                    self.assertEqual(row[view + "_far_per_h"], "")
                    self.assertEqual(row[view + "_delta_far_per_h"], "")
                    self.assertGreater(float(row["exposure_h_per_view"]), 0)
                else:
                    self.assertGreater(float(row[view + "_far_per_h"]), 0)
                    self.assertGreater(int(row[view + "_untrimmed_min"]), 0)
                    self.assertFalse(row[view + "_p95_gap_s"])
        calibrated = [r for r in external if r["aerial_sea_surface_n"]]
        self.assertEqual({int(r["aerial_sea_surface_n"]) for r in calibrated}, {1048, 672})

    def test_calibration_denominators(self):
        for row in rows("calibration"):
            self.assert_quartiles(row, "area95")
            expected = ("px2", 1880, 1436) if row["space"] == "image" else ("m2", 1824, 1412)
            self.assertEqual((row["area_unit"], int(row["eligible"]), int(row["common_matches"])),
                             expected)
        for row in rows("filter"):
            self.assertEqual((row["observations"], row["held_out_trajectories"]), ("36240", "10"))

    def test_success_intervals_and_failure_partition(self):
        for table in ("rescue", "ablation", "replays"):
            for row in rows(table):
                n, k = int(row["n"]), int(row["successes"])
                low, high = wilson(k, n)
                self.assertEqual(float(row["success_pct"]), round(100 * k / n, 1))
                self.assertEqual(float(row["wilson95_low_pct"]), round(100 * low, 1))
                self.assertEqual(float(row["wilson95_high_pct"]), round(100 * high, 1))
                self.assert_quartiles(row, "recovery_s")
                if table != "rescue":
                    late = int(row["approach_timeouts"])
                    self.assertEqual(k + int(row["missed_locks"]) + late, n)
                    self.assertLessEqual(int(row["unrecovered_misguidance"]), late)

    def test_endpoint_subgroups_and_acquisition(self):
        for row in rows("rescue") + rows("ablation"):
            self.assert_quartiles(row, "vector_error_m")
            n = int(row["not_entered_15m"])
            self.assertEqual(n + int(row["entered_15m"]), int(row["n"]))
            if n == 1:
                self.assertEqual(row["radial_error_m"], "46.8")
                self.assertFalse(row["q1_radial_error_m"] or row["q3_radial_error_m"])
            else:
                self.assert_quartiles(row, "radial_error_m", "radial_error_m")
        for row in rows("rescue"):
            usv = row["method"] == "USV only"
            self.assertEqual(bool(row["mean_usv_only_acquisition_s"]), usv)
            self.assertEqual(bool(row["mean_ttff_s"]), not usv)

    def test_table_seven_lock_subsets(self):
        arm = {(r["detector"], r["covariance"]): r for r in rows("ablation")}
        for table, reference in (("ablation", arm["Baseline", "fixed"]),
                                 ("replays", arm["SAR-DVNet", "calibrated"])):
            for row in rows(table):
                if row.get("detector") == "RTMDet-Tiny":
                    self.assertFalse(row["ablation_common_n"] or row["mean_ttff_ablation_common_s"])
                    continue
                self.assertEqual(int(row["ablation_common_n"]), 1118)
                self.assertAlmostEqual(float(row["delta_ttff_s"]),
                                       float(row["mean_ttff_s"]) - float(reference["mean_ttff_s"]))
                if table == "replays":
                    self.assert_quartiles(row, "error_m")

    def test_natural_link_and_hil_denominators(self):
        natural, = rows("natural_link")
        observed = config("simulation/communication")["observed_link"]
        for key in ("sorties", "one_way_mean_ms", "one_way_p50_ms", "one_way_p95_ms"):
            self.assertEqual(float(natural[key]), observed[key])
        self.assertEqual(float(natural["loss_pct"]), observed["packet_loss_percent"])
        for row in rows("hil"):
            self.assertEqual(int(row["n"]), 40)
            self.assertLessEqual(int(row["common_locks"]), int(row["n"]))
