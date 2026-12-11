import numpy as np
import pytest

from BoardDetection import get_score


@pytest.fixture
def board():
    height, width = 24, 32
    regions = [
        ("Single 20", 20, (8, 4)),
        ("Double 20", 40, (8, 2)),
        ("Treble 20", 60, (8, 6)),
        ("No Score", 0, (0, 0)),
        ("Bullseye", 50, (16, 12)),
        ("Outer Bull", 25, (16, 10)),
        ("Single 3", 3, (4, 8)),
        ("Double 3", 6, (4, 6)),
        ("Treble 3", 9, (4, 10)),
    ]

    scoring_areas = []
    for label, score, (x, y) in regions:
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y, x] = 255
        scoring_areas.append({"label": label, "score": score, "mask": mask})

    return {
        "calibrated": True,
        "image": np.zeros((height, width, 3), dtype=np.uint8),
        "scoring_areas": scoring_areas,
    }


def test_single_20(board):
    assert get_score(board, 8, 4) == 20

def test_double_20(board):
    assert get_score(board, 8, 2) == 40

def test_treble_20(board):
    assert get_score(board, 8, 6) == 60 

def test_no_score(board):
    assert get_score(board, 0, 0) == 0

def test_bullseye(board):
    assert get_score(board, 16, 12) == 50

def test_outer_bull(board):
    assert get_score(board, 16, 10) == 25

def test_single_3(board):
    assert get_score(board, 4, 8) == 3

def test_double_3(board):
    assert get_score(board, 4, 6) == 6

def test_treble_3(board):
    assert get_score(board, 4, 10) == 9