# tests/test_gradient_masking.py
import numpy as np
import pytest
from src.model.mlp import MLP
from src.attacks.gradient_masking import GradientMaskingDetector

# --- FIXTURES ---

@pytest.fixture
def simple_mlp_model():
    """
    Small real MLP instance for testing gradient masking detection.
    Uses 2 inputs -> 2 hidden -> 2 output neurons.
    """
    return MLP([2, 2, 2])

@pytest.fixture
def sample_data():
    X_sample = np.array([[0.1, 0.2]])
    y_sample = np.array([0])  # target class
    return X_sample, y_sample

# --- TEST DETECTOR INTERFACE ---

def test_gradient_masking_detector_interface(simple_mlp_model, sample_data):
    X_sample, y_sample = sample_data
    detector = GradientMaskingDetector()
    result = detector.detect(simple_mlp_model, X_sample, y_sample)

    assert isinstance(result, dict)
    assert "masking_detected" in result
    assert isinstance(result["masking_detected"], bool)

# --- TEST DETECTOR RETURNS BOOLEAN ---

def test_gradient_masking_detect_returns_boolean(simple_mlp_model, sample_data):
    X_sample, y_sample = sample_data
    detector = GradientMaskingDetector()
    result = detector.detect(simple_mlp_model, X_sample, y_sample)

    assert result["masking_detected"] in [True, False]

# --- TEST EXPLAIN METHOD ---

def test_gradient_masking_explain_method():
    """
    Ensure explain() returns an educational string about gradient masking.
    """
    detector = GradientMaskingDetector()
    explanation = detector.explain()

    assert isinstance(explanation, str)
    assert "gradient masking" in explanation.lower()
    assert "pseudo-robustness" in explanation.lower()
