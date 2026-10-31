"""Tests for label mappings."""

from src.labels import CLASSES, EN2ZH, ZH2EN, NUM_CLASSES


def test_num_classes():
    assert NUM_CLASSES == len(CLASSES)
    assert NUM_CLASSES >= 20


def test_en2zh_complete():
    for cls in CLASSES:
        assert cls in EN2ZH
        assert isinstance(EN2ZH[cls], str)
        assert len(EN2ZH[cls]) > 0


def test_zh2en_roundtrip():
    for en, zh in EN2ZH.items():
        assert ZH2EN[zh] == en
    assert len(ZH2EN) == NUM_CLASSES


def test_classes_unique():
    assert len(set(CLASSES)) == NUM_CLASSES
