"""Session 17: N4+ setup rule. Synthetic inputs only; no record or model is read."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_n4_plus_decision as d  # noqa: E402


def test_delta_of_exactly_0_020_is_accepted_and_just_below_is_not():
    assert d.setup_rule(0.020, 0.001)["delta"]
    assert not d.setup_rule(0.0199999999, 0.001)["delta"]
    assert not d.setup_rule(0.01995, 0.001)["delta"]  # would round to 0.020; values are never rounded


def test_lower_end_of_zero_does_not_pass():
    assert not d.setup_rule(0.05, 0.0)["ci_low"]
    assert d.setup_rule(0.05, 1e-12)["ci_low"]


def test_both_conditions_are_required_on_the_same_model():
    per_model = {"h7": d.setup_rule(0.03, -0.001),  # delta passes, interval does not
                 "h8": d.setup_rule(0.01, 0.002)}   # interval passes, delta does not
    assert not any(r["passes"] for r in per_model.values())
    assert d.decide(per_model) == "KOŞUL SAĞLANMADI"
    assert d.decide(per_model | {"h7": d.setup_rule(0.021, 0.0001)}) == "KOŞUL SAĞLANDI"


def test_layers_weigh_equally():
    assert d.combined_delta(0.80, 0.70, 0.60, 0.60) == pytest.approx(0.05)
    assert d.combined_delta(0.60, 0.60, 0.80, 0.70) == pytest.approx(0.05)
    # no weighting by layer size: the same differences give the same delta whatever the state counts are
    assert d.combined_delta(0.75, 0.71, 0.73, 0.76) == pytest.approx(0.5 * (0.04 - 0.03))


def test_hit_at_10_uses_stable_ties_and_counts_states_without_correct_as_zero():
    scores = np.r_[np.zeros(12), np.ones(3)]
    correct = np.zeros(15, bool)
    correct[10] = True  # tied with 9 earlier candidates: link order puts it 11th
    offsets = np.array([0, 12, 15])
    got = d.hit_at_k(scores, correct, offsets)
    assert got.tolist() == [0.0, 0.0]
    correct[9] = True
    assert d.hit_at_k(scores, correct, offsets).tolist() == [1.0, 0.0]


def test_model_file_info_reads_names_and_categorical_columns():
    text = "tree\nfeature_names=a b c d\n...\nparameters:\n[categorical_feature: 1,3]\n"
    assert d.model_file_info(text) == {"feature_names": ["a", "b", "c", "d"], "categorical": ["b", "d"]}
    assert d.model_file_info("feature_names=a b\n[categorical_feature: ]\n")["categorical"] == []


# ---------------------------------------------------------------- session 18A: stopping checks (synthetic records)

INNER = list(range(1000, 1160))


def _v14(r2=(0.75, 0.71), r3=(0.73, 0.76), r2b=(0.751, 0.71), r3b=(0.72, 0.76)):
    def layer(h7, h8):
        return {"task_weighted": {"h7": {"recall_at_10": h7[0]}, "h8": {"recall_at_10": h8[0]},
                                  "n4": {"recall_at_10": h7[1]}},
                "state_mean": {"h7": {"recall_at_10": h7[0] - 0.2}, "h8": {"recall_at_10": h8[0] - 0.2},
                               "n4": {"recall_at_10": h7[1] - 0.2}},
                "tasks": 10, "states": 100, "states_without_optimal": 0}
    d7 = d.combined_delta(r2[0], r2[1], r3[0], r3[1])
    d8 = d.combined_delta(r2b[0], r2b[1], r3b[0], r3b[1])
    return {"layers": {"2": layer(r2, r2b), "3": layer(r3, r3b)},
            "d2_d3_equal": {"paired": {"h7-n4": {"recall_at_10": {"diff": d7, "ci95": [d7 - 0.02, d7 + 0.02]}},
                                       "h8-n4": {"recall_at_10": {"diff": d8, "ci95": [d8 - 0.02, d8 + 0.02]}}}}}


def _indep(v14):
    p = v14["d2_d3_equal"]["paired"]
    return {m: {"delta": p[f"{m}-n4"]["recall_at_10"]["diff"], "ci95": list(p[f"{m}-n4"]["recall_at_10"]["ci95"])}
            for m in ("h7", "h8")}


def _layers(ids=INNER):
    return {"2": np.array(ids), "3": np.array(ids)}


def test_valid_records_below_threshold_give_a_valid_negative_decision():
    v14 = _v14()
    per_model, errors = d.check_decision(v14, _indep(v14), _layers(), INNER)
    assert errors == []
    assert d.decide(per_model) == "KOŞUL SAĞLANMADI"


def test_valid_records_above_threshold_pass():
    v14 = _v14(r2=(0.80, 0.70), r3=(0.70, 0.68), r2b=(0.75, 0.70), r3b=(0.66, 0.68))  # one N4 per layer
    v14["d2_d3_equal"]["paired"]["h7-n4"]["recall_at_10"]["ci95"] = [0.01, 0.10]
    per_model, errors = d.check_decision(v14, _indep(v14), _layers(), INNER)
    assert errors == [] and per_model["h7"]["passes"] and d.decide(per_model) == "KOŞUL SAĞLANDI"


@pytest.mark.parametrize("field,index", [("delta", None), ("ci95", 0), ("ci95", 1)])
def test_independent_mismatch_stops(field, index):
    v14 = _v14()
    ind = _indep(v14)
    if index is None:
        ind["h7"]["delta"] += 2e-12
    else:
        ind["h7"]["ci95"][index] += 2e-12
    _, errors = d.check_decision(v14, ind, _layers(), INNER)
    assert errors and "independent" in errors[0]


def test_layer_value_inconsistent_with_recorded_difference_stops():
    v14 = _v14()
    v14["layers"]["2"]["task_weighted"]["h8"]["recall_at_10"] += 1e-9
    _, errors = d.check_decision(v14, _indep(v14), _layers(), INNER)
    assert any("delta from the layers" in e for e in errors)


def test_nan_stops():
    v14 = _v14()
    v14["layers"]["3"]["task_weighted"]["n4"]["recall_at_10"] = float("nan")
    _, errors = d.check_decision(v14, _indep(v14), _layers(), INNER)
    assert any("non-finite" in e for e in errors)


def test_same_count_but_different_targets_stops():
    other = INNER[:-1] + [5000]
    _, errors = d.check_decision(_v14(), _indep(_v14()), {"2": np.array(INNER), "3": np.array(other)}, INNER)
    assert errors == ["layer 3: sorted target ids differ from the 13 inner targets"]


def test_159_targets_and_missing_layer_stop():
    _, errors = d.check_decision(_v14(), _indep(_v14()), _layers(INNER[:-1]), INNER)
    assert len(errors) == 2
    _, errors = d.check_decision(_v14(), _indep(_v14()), {"2": np.array(INNER)}, INNER)
    assert errors == ["layer 3: target ids missing"]
    v14 = _v14()
    del v14["layers"]["3"]
    _, errors = d.check_decision(v14, _indep(v14), _layers(), INNER)
    assert any("missing field layers.3" in e for e in errors)


SHA_A, SHA_B = "a" * 64, "b" * 64


def _pilot(arms=None, targets=None):
    arms = arms if arms is not None else {a: {"labels_sha": SHA_A, "weights_sha": SHA_B} for a in d.PILOT_ARMS}
    targets = targets or {k: 160 for k in d.PILOT_LAYERS}
    paired = {f"{a}-h8_112": {"mrr": {"diff": -0.001, "ci95": [-0.03, 0.02]},
                              "recall_at_10": {"diff": -0.01, "ci95": [-0.03, 0.01]}}
              for a in ("h8_112_minilm", "h8_112_bilge")}
    v15 = {"layers": {k: {"targets": t} | ({"paired": paired} if k == "2" else {}) for k, t in targets.items()},
           "decision": {"per_model": {"minilm": {"passes": False}, "bilge": {"passes": False}},
                        "recommendation": "none"}}
    st15 = {"threshold": {"delta_mrr_min": 0.02, "mrr_ci_low_gt": 0.0, "recall10_ci_low_min": -0.01}}
    return v15, {"arms": arms}, {"ok": True}, st15


def test_pilot_valid_records_pass():
    summary, errors = d.check_pilot(*_pilot())
    assert errors == [] and summary["same_labels_and_weights"]


def test_pilot_missing_arm_stops():
    arms = {a: {"labels_sha": SHA_A, "weights_sha": SHA_B} for a in d.PILOT_ARMS[:2]}
    _, errors = d.check_pilot(*_pilot(arms=arms))
    assert errors == ["15 training.json: arm h8_112_bilge missing"]
    _, errors = d.check_pilot(*_pilot(arms={}))
    assert len(errors) == 3  # an empty loop never passes


def test_pilot_label_and_weight_mismatch_stop_separately():
    arms = {a: {"labels_sha": SHA_A, "weights_sha": SHA_B} for a in d.PILOT_ARMS}
    arms["h8_112_bilge"]["labels_sha"] = "c" * 64
    _, errors = d.check_pilot(*_pilot(arms=arms))
    assert errors == ["15 arms: label hashes differ"]
    arms = {a: {"labels_sha": SHA_A, "weights_sha": SHA_B} for a in d.PILOT_ARMS}
    arms["h8_112"]["weights_sha"] = "c" * 64
    _, errors = d.check_pilot(*_pilot(arms=arms))
    assert errors == ["15 arms: weight hashes differ"]
    arms["h8_112"]["weights_sha"] = ""
    _, errors = d.check_pilot(*_pilot(arms=arms))
    assert "15 arm h8_112: weight hash missing or invalid" in errors


def test_pilot_missing_layer_and_159_targets_stop():
    targets = {"2": 160, "3": 160, "4+": 159, "all": 160}
    _, errors = d.check_pilot(*_pilot(targets=targets))
    assert errors == ["15 inner_validation layer 4+: targets 159, expected 160"]
    targets = {"2": 160, "3": 160, "all": 160}
    _, errors = d.check_pilot(*_pilot(targets=targets))
    assert errors == ["15 inner_validation layer 4+: targets None, expected 160"]


def test_failure_publishes_nothing_and_keeps_existing_files(tmp_path):
    existing = tmp_path / "decision.json"
    existing.write_text('{"status_n4_plus": "KOŞUL SAĞLANMADI"}', encoding="utf-8")
    before = existing.read_bytes()
    with pytest.raises(d.VerificationFailed) as e:
        d.publish(tmp_path, {"decision.json": {"x": 1}, "models.json": {"y": 2}}, ["layer 3: target ids missing"])
    assert e.value.code == 2 and e.value.errors == ["layer 3: target ids missing"]
    assert existing.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["decision.json"]
    d.publish(tmp_path, {"models.json": {"y": 2}}, [])
    assert (tmp_path / "models.json").exists()
