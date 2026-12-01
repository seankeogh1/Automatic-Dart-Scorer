from pathlib import Path

import cv2

from BoardDetection import detect_board, get_score
from DartDetection import detect_dart
from Scoring import load_images


IMAGE_DIR = Path(__file__).resolve().parent / "Images" / "DartTests"



def test_20_images():
    empty, double_20 = load_images(
        str(IMAGE_DIR / "Test1EmptyBoard.jpg"),
        str(IMAGE_DIR / "Test1Double20.jpg"),
    )

    print("Click in the middle of the outer single 20.")
    board = detect_board(empty, show_debug=True, confirm_on_select=True)
    assert board["calibrated"], "Board calibration did not finish."

    before_single, single_20 = load_images(
        str(IMAGE_DIR / "Test1Double20.jpg"),
        str(IMAGE_DIR / "Test1-20.jpg"),
    )
    before_treble, treble_20 = load_images(
        str(IMAGE_DIR / "Test1-20.jpg"),
        str(IMAGE_DIR / "Test1Treble20.jpg"),
    )

    throws = [
        ("Double 20", empty, double_20, 40),
        ("Single 20", before_single, single_20, 20),
        ("Treble 20", before_treble, treble_20, 60),
    ]

    for label, before, after, expected in throws:
        check_throw(board, before, after, label, expected)



def check_throw(board, before, after, label, expected):
    tip = detect_dart(before, after, show_debug=False)
    assert tip is not None, f"{label}: no dart detected"

    score = get_score(board, *tip)
    print(f"{label}: expected {expected}, got {score}")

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
        cv2.imshow(f"{label} - expected {expected}, got {score}", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    assert score == expected, f"{label}: expected {expected}, got {score} at {tip}"