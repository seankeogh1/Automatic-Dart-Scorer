import cv2
import numpy as np

def detect_dart(before_image, after_image, show_debug=False):
    if before_image is None or after_image is None:
        raise ValueError("Both images are required.")

    if before_image.shape != after_image.shape:
        raise ValueError("Before and after images must have the same shape.")

    best_point = None



    difference = cv2.absdiff(before_image, after_image)
    difference_gray = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)

    _, dart_mask = cv2.threshold(
        difference_gray, 15, 255, cv2.THRESH_BINARY
    )

    
    raw_dart_mask = dart_mask.copy()
    
    kernel = np.ones((3, 3), dtype=np.uint8)
    dart_mask = cv2.morphologyEx(
        dart_mask, cv2.MORPH_CLOSE, kernel
    )


    contours, _ = cv2.findContours(
        dart_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    


    dart_preview = after_image.copy()

    if contours:

        dart_contour = max(contours, key=cv2.contourArea)

       
        component_mask = np.zeros_like(dart_mask)
        cv2.drawContours(
            component_mask, [dart_contour], -1, 255, cv2.FILLED
        )

        thickness = cv2.distanceTransform(
            component_mask, cv2.DIST_L2, 5
        )

        core_y, core_x = np.where(thickness >= 2.0)

        if len(core_x) < 10:
            print("Not enough thick dart pixels to estimate the direction.")

        else:
            core_points = np.column_stack((core_x, core_y))

            lower_limit = np.percentile(core_points[:, 1], 30)
            fit_points = core_points[
                core_points[:, 1] >= lower_limit
            ].astype(np.float32)

            vx, vy, x0, y0 = cv2.fitLine(
                fit_points,
                cv2.DIST_HUBER,
                0,
                0.01,
                0.01
            ).ravel()

            direction = np.array([vx, vy], dtype=np.float32)
            origin = np.array([x0, y0], dtype=np.float32)

            if direction[1] < 0:
                direction = -direction

            perpendicular = np.array(
                [-direction[1], direction[0]],
                dtype=np.float32
            )

            detailed_contours, _ = cv2.findContours(
                component_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_NONE
            )

            points = max(
                detailed_contours, key=cv2.contourArea
            ).reshape(-1, 2)

            offsets = points.astype(np.float32) - origin

            along = offsets @ direction
            sideways = np.abs(offsets @ perpendicular)

            core_along = (fit_points - origin) @ direction
            search_start = np.percentile(core_along, 80)

            candidate_indices = np.flatnonzero(
                (sideways <= 4.0) &
                (along >= search_start)
            )

            before_gray = cv2.cvtColor(
                before_image, cv2.COLOR_BGR2GRAY
            )

            existing_edges = cv2.Canny(before_gray, 50, 150)
            existing_edges = cv2.dilate(
                existing_edges,
                np.ones((3, 3), dtype=np.uint8)
            )

        
            evidence_mask = cv2.bitwise_and(
                raw_dart_mask, component_mask
            )

            def sample_support(point, distances):
                """Fraction of sampled positions containing changed pixels."""
                supported = []

                for distance in distances:
                    centre = point + distance * direction

                    samples = (
                        centre[None, :] +
                        np.arange(-1, 2)[:, None] * perpendicular
                    )

                    coordinates = np.rint(samples).astype(int)
                    xs = coordinates[:, 0]
                    ys = coordinates[:, 1]

                    valid = (
                        (xs >= 0) &
                        (xs < evidence_mask.shape[1]) &
                        (ys >= 0) &
                        (ys < evidence_mask.shape[0])
                    )

                    if not np.any(valid):
                        return None

                    supported.append(
                        np.any(evidence_mask[ys[valid], xs[valid]] > 0)
                    )

                return float(np.mean(supported))

            best_point = None
            best_score = -np.inf

            if len(candidate_indices):
                search_length = max(
                    float(along[candidate_indices].max() - search_start),
                    1.0
                )

                for index in candidate_indices:
                    point = points[index].astype(np.float32)
                    px, py = points[index]

                    if raw_dart_mask[py, px] == 0:
                        continue

                    behind_support = sample_support(
                        point, np.arange(-12, 0)
                    )

                    ahead_support = sample_support(
                        point, np.arange(2, 9)
                    )

                    if behind_support is None or ahead_support is None:
                        continue

                    if behind_support < 0.50:
                        continue

                    alignment = 1.0 - sideways[index] / 4.0
                    extension = (
                        along[index] - search_start
                    ) / search_length

                    existing_edge_penalty = (
                        1.0 if existing_edges[py, px] else 0.0
                    )

                    score = (
                        2.0 * behind_support +
                        1.0 * (1.0 - ahead_support) +
                        0.7 * alignment +
                        0.8 * extension -
                        0.3 * existing_edge_penalty
                    )

                    if score > best_score:
                        best_score = score
                        best_point = (int(px), int(py))

            line_start = origin + core_along.min() * direction
            line_end = origin + along.max() * direction

            cv2.line(
                dart_preview,
                tuple(np.rint(line_start).astype(int)),
                tuple(np.rint(line_end).astype(int)),
                (255, 0, 0),
                1
            )

            for index in candidate_indices:
                px, py = points[index]
                cv2.circle(
                    dart_preview, (int(px), int(py)),
                    1, (0, 255, 255), -1
                )

            if best_point is not None:
                cv2.circle(
                    dart_preview, best_point,
                    4, (0, 0, 255), 1
                )

                print("Candidate tip:", *best_point)

            else:
                print("No tip candidate passed the continuity check.")

            if show_debug:
                cv2.imshow(
                    "Thick Dart Core",
                    (thickness >= 2.0).astype(np.uint8) * 255
                )

    else:
        print("No changed shapes detected.")


    if show_debug:
        cv2.imshow("Dart Mask", raw_dart_mask)
        cv2.imshow("Dart Detection", dart_preview)

    return best_point