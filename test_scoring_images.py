from pathlib import Path

import cv2
import pytest

from BoardDetection import detect_board, get_score
from DartDetection import detect_dart
from Scoring import load_images


IMAGE_DIR = Path(__file__).resolve().parent / "Images" / "DartTests"


THROWS = [
    
    ("Double 20", "Test1EmptyBoard.jpg", "Test1Double20.jpg", 40),
    ("Single 20", "Test1Double20.jpg", "Test1-20.jpg", 20),
    ("Treble 20", "Test1-20.jpg", "Test1Treble20.jpg", 60),

    # Test 2
    ("Double 3", "Test2EmptyBoard.jpg", "Test2Double3.jpg", 6),
    ("Single 3", "Test2Double3.jpg", "Test2-3.jpg", 3),
    ("Treble 3", "Test2-3.jpg", "Test2Treble3.jpg", 9),

    # Test 3
    ("Double 11", "Test3EmptyBoard.jpg", "Test3Double11.jpg", 22),
    ("Single 11", "Test3Double11.jpg", "Test3-11.jpg", 11),
    ("Treble 11", "Test3-11.jpg", "Test3Treble11.jpg", 33),

    # Test 4
    ("Double 6", "Test4EmptyBoard.jpg", "Test4Double6.jpg", 12),
    ("Single 6", "Test4Double6.jpg", "Test4-6.jpg", 6),
    ("Treble 6", "Test4-6.jpg", "Test4Treble6.jpg", 18),

    # Test 5
    ("Double 20", "Test5EmptyBoard.jpg", "Test5Double20.jpg", 40),
    ("Bullseye", "Test5Double20.jpg", "Test5Bull.jpg", 50),
    ("Outer bull", "Test5Bull.jpg", "Test5-25.jpg", 25),
]


@pytest.fixture(scope="module")
def calibrated_board():
    empty_path = str(IMAGE_DIR / "Test1EmptyBoard.jpg")
    empty, _ = load_images(empty_path, empty_path)

    print("Click in the middle of the outer single 20 to calibrate all 15 throws.")
    board = detect_board(empty, show_debug=True, confirm_on_select=True)
    assert board["calibrated"], "Board calibration did not finish."
    return board


@pytest.mark.parametrize(
    ("label", "before_filename", "after_filename", "expected"),
    THROWS,
    ids=[after_filename for _, _, after_filename, _ in THROWS],
)
def test_dart_photo(calibrated_board, label, before_filename, after_filename, expected):
    before, after = load_images(
        str(IMAGE_DIR / before_filename),
        str(IMAGE_DIR / after_filename),
    )
    assert after.shape[:2] == calibrated_board["image"].shape[:2], (
        f"{label}: {after_filename} does not match the calibration image size"
    )
    check_throw(calibrated_board, before, after, label, expected)


def check_throw(board, before, after, label, expected):
    tip = detect_dart(before, after, show_debug=False)
    assert tip is not None, f"{label}: no dart detected"

    score = get_score(board, *tip)
    status = "PASS" if score == expected else "FAIL"
    print(f"[{status}] {label}: expected {expected}, got {score}")

    if score != expected:
        preview = after.copy()

        for area in board["scoring_areas"]:
            if area["label"] == label:
                contours, _ = cv2.findContours(
                    area["mask"],
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(preview, contours, -1, (0, 255, 255), 1)
                break

        cv2.drawMarker(
            preview, tuple(map(int, tip)), (255, 0, 255),
            cv2.MARKER_CROSS, 12, 1,
        )
        window_title = f"{label} - expected {expected}, got {score}"
        print("Press any key in the preview or close it to continue.", flush=True)
        cv2.imshow(window_title, preview)

        while cv2.waitKey(50) == -1:
            try:
                if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

        cv2.destroyAllWindows()

    assert score == expected, f"{label}: expected {expected}, got {score} at {tip}"
