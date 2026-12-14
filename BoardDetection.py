
import cv2
import numpy as np

RING_BOUNDARY_OFFSETS = {
    "outer_double": 2,
    "inner_double": -2,
    "outer_treble": 2,
    "inner_treble": -2,
    "outer_bull": 2,
    "inner_bull": 2,
}

def wedge_dividers(centre_angles, section_edges):

    full_turn = 2 * np.pi
    next_angles = np.r_[centre_angles[1:], centre_angles[0] + full_turn]
    next_left_edges = np.r_[section_edges[1:, 0], section_edges[0, 0]]
    dividers = (
        centre_angles + section_edges[:, 1] + next_angles + next_left_edges
    ) / 2
    valid = (centre_angles < dividers) & (dividers < next_angles)
    return np.where(valid, dividers, (centre_angles + next_angles) / 2)

def detect_board(image, show_debug=False, *, confirm_on_select=True):
    
    if image is None:
        raise ValueError("No board image supplied.")

    img = image.copy()
    clean_image = img.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Detect red and green areas.
    green_mask = cv2.inRange(hsv, (35, 80, 50), (90, 255, 255))

    red_mask1 = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255))
    red_mask2 = cv2.inRange(hsv, (170, 80, 50), (179, 255, 255))

    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
    colour_mask = cv2.bitwise_or(green_mask, red_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    board_mask = cv2.morphologyEx(
        colour_mask, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        board_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )

    sorted_contours = sorted(
        contours, key=cv2.contourArea, reverse=True
    )

    if len(sorted_contours) < 5:
        raise ValueError("Not enough board contours detected.")

    outer_double, inner_double, outer_treble, inner_treble = (
        sorted_contours[:4]
    )


    outer_bull_candidates = []

    for contour in sorted_contours[4:]:
        inside = all(
            cv2.pointPolygonTest(
                inner_treble,
                (float(point[0][0]), float(point[0][1])),
                False
            ) > 0
            for point in contour
        )

        if inside:
            outer_bull_candidates.append(contour)

    if not outer_bull_candidates:
        raise ValueError("Outer bull not found.")

    outer_bull = max(outer_bull_candidates, key=cv2.contourArea)

    red_contours, _ = cv2.findContours(
        red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    bull_candidates = []

    for contour in red_contours:
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)

            if cv2.pointPolygonTest(
                outer_bull, ellipse[0], False
            ) >= 0:
                bull_candidates.append(contour)

    if not bull_candidates:
        raise ValueError("Inner bull not found.")

    inner_bull = max(bull_candidates, key=cv2.contourArea)
    inner_bull_ellipse = cv2.fitEllipse(inner_bull)
    centre_x, centre_y = inner_bull_ellipse[0]

    if show_debug:
        cv2.circle(
            img, (int(centre_x), int(centre_y)),
            1, (255, 255, 255), -1
        )

    def filled_mask(contour):
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        return mask

    def ring_mask(outside_contour, inside_contour):
        mask = filled_mask(outside_contour)
        cv2.drawContours(
            mask, [inside_contour], -1, 0, cv2.FILLED
        )
        return mask

    double_mask = ring_mask(outer_double, inner_double)
    treble_mask = ring_mask(outer_treble, inner_treble)
    outer_single_mask = ring_mask(inner_double, outer_treble)
    inner_single_mask = ring_mask(inner_treble, outer_bull)

    single_mask = cv2.bitwise_or(
        outer_single_mask, inner_single_mask
    )

    section_kernel = np.ones((3, 3), dtype=np.uint8)
    singles_mask = cv2.erode(
        single_mask, section_kernel, iterations=1
    )

    blurred_gray = cv2.GaussianBlur(gray, (7, 7), 0)
    white_mask = cv2.inRange(blurred_gray, 155, 255)
    black_mask = cv2.inRange(blurred_gray, 0, 105)

    white_mask = cv2.bitwise_and(white_mask, singles_mask)
    black_mask = cv2.bitwise_and(black_mask, singles_mask)

    white_mask = cv2.morphologyEx(
        white_mask, cv2.MORPH_OPEN, section_kernel
    )
    black_mask = cv2.morphologyEx(
        black_mask, cv2.MORPH_OPEN, section_kernel
    )

    white_contours, _ = cv2.findContours(
        white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    black_contours, _ = cv2.findContours(
        black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_section_area = cv2.contourArea(outer_double) * 0.001

    white_sections = [
        contour for contour in white_contours
        if cv2.contourArea(contour) > min_section_area
    ]
    black_sections = [
        contour for contour in black_contours
        if cv2.contourArea(contour) > min_section_area
    ]

    if show_debug:
        cv2.drawContours(img, white_sections, -1, (255, 255, 0), 1)
        cv2.drawContours(img, black_sections, -1, (255, 0, 255), 1)

    outer_sections = []

    for section in white_sections + black_sections:
        moments = cv2.moments(section)

        if moments["m00"] == 0:
            continue

        x = moments["m10"] / moments["m00"]
        y = moments["m01"] / moments["m00"]

        if cv2.pointPolygonTest(outer_treble, (x, y), False) < 0:
            outer_sections.append(section)

    def section_angle(section):
        moments = cv2.moments(section)
        x = moments["m10"] / moments["m00"]
        y = moments["m01"] / moments["m00"]
        return np.arctan2(y - centre_y, x - centre_x)

    outer_sections = sorted(outer_sections, key=section_angle)

    ring_contours = {
        "outer_double": outer_double,
        "inner_double": inner_double,
        "outer_treble": outer_treble,
        "inner_treble": inner_treble,
        "outer_bull": outer_bull,
        "inner_bull": inner_bull,
    }

    ring_interiors = {}
    previous_interior = None

    for index, (name, contour) in enumerate(ring_contours.items()):
        interior = filled_mask(contour)
        offset = RING_BOUNDARY_OFFSETS[name]

        if offset:
            diameter = 2 * abs(offset) + 1
            wire_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (diameter, diameter)
            )
            if offset > 0:
                interior = cv2.dilate(interior, wire_kernel)
            else:
                interior = cv2.erode(interior, wire_kernel)

        if previous_interior is not None:
            interior = cv2.bitwise_and(interior, previous_interior)

        ring_interiors[name] = interior
        previous_interior = interior

        boundaries, _ = cv2.findContours(
            interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not boundaries:
            raise ValueError(f"{name} disappeared. Reduce its wire offset.")

        ring_contours[name] = max(boundaries, key=cv2.contourArea)

        if show_debug:
            colour = (255, 0, 0) if index % 2 == 0 else (0, 255, 255)
            cv2.drawContours(img, [ring_contours[name]], -1, colour, 1)

    outer_double = ring_contours["outer_double"]
    inner_double = ring_contours["inner_double"]
    outer_treble = ring_contours["outer_treble"]
    inner_treble = ring_contours["inner_treble"]

    def scoring_ring(outer, inner):
        return cv2.subtract(ring_interiors[outer], ring_interiors[inner])

    double_mask = scoring_ring("outer_double", "inner_double")
    treble_mask = scoring_ring("outer_treble", "inner_treble")
    single_mask = cv2.bitwise_or(
        scoring_ring("inner_double", "outer_treble"),
        scoring_ring("inner_treble", "outer_bull")
    )
    board_limit = scoring_ring("outer_double", "outer_bull")

    if len(outer_sections) == 20:
        centre_angles = np.array([
            section_angle(section) for section in outer_sections
        ])
        section_edges = []

        for section, angle in zip(outer_sections, centre_angles):
            points = section.reshape(-1, 2)
            angles = np.arctan2(points[:, 1] - centre_y, points[:, 0] - centre_x)
            relative_angles = (angles - angle + np.pi) % (2 * np.pi) - np.pi
            section_edges.append((relative_angles.min(), relative_angles.max()))

        dividers = wedge_dividers(centre_angles, np.array(section_edges))
        pixel_y, pixel_x = np.indices(gray.shape)
        pixel_angles = np.arctan2(pixel_y - centre_y, pixel_x - centre_x)
        first_divider = dividers[-1] - 2 * np.pi
        angles_from_first_divider = (pixel_angles - first_divider) % (2 * np.pi)

        wedge_indices = np.searchsorted(
            dividers[:-1] - first_divider,
            angles_from_first_divider,
            side="right"
        )
        section_indices = {
            id(section): index for index, section in enumerate(outer_sections)
        }

    def build_wedge(section):
        return np.where(
            wedge_indices == section_indices[id(section)], board_limit, 0
        ).astype(np.uint8)

    board_numbers = [
        20, 1, 18, 4, 13, 6, 10, 15, 2, 17,
        3, 19, 7, 16, 8, 11, 14, 9, 12, 5
    ]

    selection_background = img.copy()
    scoring_areas = []
    twenty_selected = False
    testing = False
    test_click = None

    def twenty_click(event, x, y, flags, param):
        nonlocal twenty_selected, testing, test_click

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if not (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]):
            return

        on_button = 10 <= x <= 175 and 10 <= y <= 50

        if testing:
            if on_button:
                return

            for area in scoring_areas:
                if area["mask"][y, x] != 0:
                    test_click = area["score"]
                    print(f'{area["label"]}: {test_click}')
                    return

            test_click = 0
            print("Miss or unassigned area: 0")
            return

        if on_button:
            if twenty_selected:
                testing = True
                print("20 confirmed. Click the board to test scores.")
            return

        for section_index, section in enumerate(outer_sections):
            if cv2.pointPolygonTest(section, (x, y), False) < 0:
                continue

            if len(outer_sections) != 20:
                print(
                    f"Detected {len(outer_sections)} outer sections; "
                    "20 are needed for correct numbering."
                )
                return

            twenty_selected = True
            ordered_sections = (
                outer_sections[section_index:] +
                outer_sections[:section_index]
            )

            display = selection_background.copy()
            scoring_areas.clear()

            for number, scoring_section in zip(
                board_numbers, ordered_sections
            ):
                numbered_wedge = build_wedge(scoring_section)

                for region_mask, score, label in [
                    (single_mask, number, f"Single {number}"),
                    (double_mask, number * 2, f"Double {number}"),
                    (treble_mask, number * 3, f"Treble {number}")
                ]:
                    scoring_areas.append({
                        "mask": cv2.bitwise_and(
                            numbered_wedge, region_mask
                        ),
                        "score": score,
                        "label": label
                    })

                label_angle = section_angle(scoring_section)
                boundary_points = outer_double.reshape(-1, 2)

                boundary_angles = np.arctan2(
                    boundary_points[:, 1] - centre_y,
                    boundary_points[:, 0] - centre_x
                )
                angle_difference = np.abs(
                    (boundary_angles - label_angle + np.pi)
                    % (2 * np.pi) - np.pi
                )

                boundary_x, boundary_y = boundary_points[
                    np.argmin(angle_difference)
                ]

                label_x = int(boundary_x + 18 * np.cos(label_angle))
                label_y = int(boundary_y + 18 * np.sin(label_angle))

                cv2.putText(
                    display, str(number), (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1, cv2.LINE_AA
                )

            scoring_areas.extend([
                {
                    "mask": scoring_ring("outer_bull", "inner_bull"),
                    "score": 25,
                    "label": "Outer bull"
                },
                {
                    "mask": ring_interiors["inner_bull"],
                    "score": 50,
                    "label": "Bullseye"
                }
            ])
            if confirm_on_select:
                testing = True
                return
            
            wedge_contours, _ = cv2.findContours(
                build_wedge(section),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(
                display, wedge_contours, -1, (0, 255, 255), 2
            )

            cv2.rectangle(
                display, (10, 10), (175, 50),
                (50, 120, 50), cv2.FILLED
            )
            cv2.putText(
                display, "Start Test", (20, 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA
            )

            print(f"Saved {len(scoring_areas)} scoring areas.")
            cv2.imshow("Board Image", display)
            break

    if show_debug:
        cv2.imshow("Board Image", img)
        cv2.setMouseCallback("Board Image", twenty_click)
        cv2.moveWindow("Board Image", 100, 100)

        if confirm_on_select:
            while not testing:
                if cv2.waitKey(30) == 27:  
                    break
        else:
            cv2.waitKey(0)

        cv2.destroyAllWindows()

    return {
        "image": clean_image,
        "outer_double": outer_double,
        "inner_double": inner_double,
        "outer_treble": outer_treble,
        "inner_treble": inner_treble,
        "bull_centre": (centre_x, centre_y),
        "outer_sections": outer_sections,
        "test_click": test_click,
        "scoring_areas": scoring_areas,
        "calibrated": testing
    }
  
def get_score(board, x, y):
    if not board["calibrated"]:
        raise ValueError("Select 20 and click Start Test first.")

    height, width = board["image"].shape[:2]
    x, y = int(x), int(y)

    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Dart coordinates are outside the image.")

    for area in board["scoring_areas"]:
        if area["mask"][y, x] != 0:
            return area["score"]

    return 0

if __name__ == "__main__":
    image = cv2.imread("Images/EmptyBoardTest.jpg")

    if image is None:
        raise ValueError("Could not load the board image.")

    height, width = image.shape[:2]
    scale = min(800 / width, 700 / height)

    image = cv2.resize(
        image,
        (int(width * scale), int(height * scale))
    )

    board = detect_board(image, show_debug=True)
    print("Returned test click:", board["test_click"])