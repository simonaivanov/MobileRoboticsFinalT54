from itertools import combinations
from tictactoe import find_best_move
import cv2
import numpy as np
from shapely.geometry import Polygon
from skimage.transform import hough_line, hough_line_peaks


CAMERA_ID = 0 # camera ID
CAMERA_WIDTH = 1920 # desired width in pixels
FPS = 30 # desired frame rate
WARMUP_FRAMES = 30*1  #number of frames skipped at startup (to stabilize capture)
THRESHOLD_GRID = 100  # binary threshold for the normalized gradient (0–255)
GRID_SIDE_MM = 700  # physical side length of the square grid in millimeters
THYMIO_MARKER_ID = 0  # ArUco marker ID used to identify the Thymio
K_OB = 5 # rejection factor for oblique derivative components

# Hough transform parameters
HOUGH_MIN_DISTANCE = 20     # Minimum separation between peaks in distance bins
HOUGH_MIN_ANGLE = 15        # Minimum separation between peaks in angle bins
HOUGH_THRESHOLD = 0.30      # Minimum peak strength relative to the maximum vote count
HOUGH_NUM_PEAKS = 8         # Maximum number of detected lines


# ==========================================================
# CAMERA
# ==========================================================
# Open a camera or video file and skip the initial frames.


def initialize_camera(CAMERA_ID=0, width=1080, FPS=30, WARMUP_FRAMES=30):
    """
    Open, configure, and warm up the camera.

    Inputs:
        CAMERA_ID    : camera ID
        width        : desired width in pixels
        FPS          : desired frame rate
        WARMUP_FRAMES: number of frames skipped at startup

    Output:
        cap : cv2.VideoCapture object ready to use
    """

    cap = cv2.VideoCapture(CAMERA_ID)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    if not cap.isOpened():
        raise RuntimeError("Could not open the camera")

    # Skip the first frames
    for _ in range(WARMUP_FRAMES):
        ret, _ = cap.read()

        if not ret:
            cap.release()
            raise RuntimeError(
                "Error during camera initialization"
            )

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print("Camera initialized")
    print(f"Resolution: {actual_width} x {actual_height}")
    print(f"Configured FPS: {actual_fps}")

    return cap


def initialize_video(video_path, WARMUP_FRAMES=0):
    """
    Open a recorded video.

    Input:
        video_path : path to the video file
        WARMUP_FRAMES : number of frames to skip at the beginning

    Output:
        cap : cv2.VideoCapture object
    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open the video")

    for _ in range(WARMUP_FRAMES):
        ret, _ = cap.read()
        if not ret:
            cap.release()
            raise RuntimeError("Video is too short to skip the initial frames")

    return cap



# ==========================================================
# DISPLAY
# ==========================================================
# Draw the processing previews and provide click-to-zoom in the mosaic.

def global_display(images, *, detection_result=None):
    """Draw the detection result and show the processing steps in a mosaic."""
    if detection_result is not None:
        frame, H, board, obstacles, best_move, goal_mm = detection_result
        grid_size = GRID_SIDE_MM + 1
        result = cv2.warpPerspective(frame, H, (grid_size, grid_size))
        cell_size = GRID_SIDE_MM / 3
        shape_colors = {"square": (0, 210, 255), "cross": (255, 220, 0)}
        occupied_cells = ((row, col, shape) for (row, col), shape in np.ndenumerate(board)
                          if shape is not None)
        for (row, col, shape), obstacle in zip(occupied_cells, obstacles):
            color = shape_colors[shape]
            vertices = np.rint(obstacle.exterior.coords[:-1]).astype(np.int32)
            for x, y in vertices:
                cv2.circle(result, (int(x), int(y)), 5, (0, 0, 255), -1, cv2.LINE_AA)
            label_origin = (round(col * cell_size) + 12, round(row * cell_size) + 32)
            cv2.putText(result, shape.capitalize(), label_origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(result, shape.capitalize(), label_origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, color, 2, cv2.LINE_AA)
        if goal_mm is not None:
            goal_x, goal_y = map(round, goal_mm)
            row, col = best_move
            label_origin = (round(col * cell_size) + 12, round(row * cell_size) + 32)
            goal_color = (0, 200, 0)
            half_size = round(cell_size * 0.21)
            cv2.rectangle(result, (goal_x - half_size, goal_y - half_size),
                          (goal_x + half_size, goal_y + half_size), goal_color, 4, cv2.LINE_AA)
            cv2.drawMarker(result, (goal_x, goal_y), (0, 0, 255),
                           cv2.MARKER_CROSS, 36, 4, cv2.LINE_AA)
            cv2.putText(result, "best moove", label_origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(result, "best moove", label_origin, cv2.FONT_HERSHEY_SIMPLEX,
                        0.85, goal_color, 2, cv2.LINE_AA)
        images = {**images, "Step 6: Detect Shapes and Find Best Move": result}

    if not images:
        return

    tile_width = max(image.shape[1] for image in images.values())
    image_height = max(image.shape[0] for image in images.values())
    title_height = 72
    tiles = []
    for title, image in images.items():
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        height, width = image.shape[:2]
        panel = np.zeros((title_height + image_height, tile_width, 3), dtype=np.uint8)
        y = title_height + (image_height - height) // 2
        x = (tile_width - width) // 2
        panel[y:y + height, x:x + width] = image
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, _), _ = cv2.getTextSize(title, font, 1.8, 3)
        title_scale = 1.8 * min(1.0, max(1, tile_width - 32) / text_width)
        cv2.putText(panel, title, (16, 54), font,
                    title_scale, (255, 255, 255), 3, cv2.LINE_AA)
        tiles.append(panel)

    tile_count = len(tiles)
    if tile_count == 1:
        mosaic = tiles[0]
    else:
        if len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        mosaic = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    window = "Image Processing Steps"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.imshow(window, mosaic)

    zoomed = False

    def on_click(event, x, y, _flags, _data):
        nonlocal zoomed
        if event != cv2.EVENT_LBUTTONDOWN or tile_count == 1:
            return
        if zoomed:
            cv2.imshow(window, mosaic)
            zoomed = False
            return
        if 0 <= x < mosaic.shape[1] and 0 <= y < mosaic.shape[0]:
            index = 2 * (y // tiles[0].shape[0]) + x // tile_width
            if index < tile_count:
                tile = tiles[index]
                height, width = mosaic.shape[:2]
                tile_height, tile_width_px = tile.shape[:2]
                scale = min(width / tile_width_px, height / tile_height)
                enlarged = cv2.resize(
                    tile, (round(tile_width_px * scale), round(tile_height * scale)),
                    interpolation=cv2.INTER_LANCZOS4,
                )
                enlarged_height, enlarged_width = enlarged.shape[:2]
                top = (height - enlarged_height) // 2
                left = (width - enlarged_width) // 2
                centered = np.zeros_like(mosaic)
                centered[top:top + enlarged_height, left:left + enlarged_width] = enlarged
                cv2.imshow(window, centered)
                zoomed = True

    cv2.setMouseCallback(window, on_click)


# ==========================================================
# VISION INITIALIZATION FUNCTIONS
# ==========================================================
# Locate and rectify the grid, then detect the pieces and map the target cell.

class GridNotDetectedError(RuntimeError):
    pass


def detect_grid(frame, *, diagnostics=None):
    """
    Detect lines using Sobel and the Hough transform.

    Input:
        frame : camera image (BGR)

    Output:
        List of the 16 visible intersection points (x, y) in pixels.
    """

    # 1. Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Horizontal and vertical derivatives
    dx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    # Keep only the positive derivatives
    dx_positive = np.maximum(dx, 0)
    dy_positive = np.maximum(dy, 0)

    # 3. Combine the positive derivatives
    magnitude = cv2.magnitude(dx_positive, dy_positive)

    # Reject oblique gradients
    vertical_mask = np.abs(dx) > K_OB * np.abs(dy)
    horizontal_mask = np.abs(dy) > K_OB * np.abs(dx)
    magnitude[~(vertical_mask | horizontal_mask)] = 0

    # 4. Normalize to the range 0–255
    magnitude_display = cv2.normalize(
        magnitude,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX
    ).astype(np.uint8)

    # 5. Apply binary thresholding
    _, binary = cv2.threshold(
        magnitude_display,
        THRESHOLD_GRID,
        255,
        cv2.THRESH_BINARY
    )

    # 6. Compute the Hough transform
    hough_space, angles, distances = hough_line(binary)
    # Detect the main peaks and remove duplicates
    _, peak_angles, peak_distances = hough_line_peaks(
        hough_space,  # vote accumulator for candidate lines
        angles,  # sampled line-normal angles (theta, in radians)
        distances,  # sampled signed distances from the origin (rho, in pixels)
        min_distance = HOUGH_MIN_DISTANCE,  # suppress nearby peaks within 20 distance bins
        min_angle = HOUGH_MIN_ANGLE,  # suppress nearby peaks within 15 angle bins
        threshold = HOUGH_THRESHOLD * hough_space.max(),  # keep peaks above 30% of the maximum vote count
        num_peaks = HOUGH_NUM_PEAKS,  # return at most eight peaks
    )

    
    # Convert the binary image to BGR for color annotations.
    annotated_binary = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    height, width = binary.shape[:2]

    # Draw the lines in red.
    for angle, distance in zip(peak_angles, peak_distances):

        # Compute a point on the line
        x0 = distance * np.cos(angle)
        y0 = distance * np.sin(angle)

        # Compute the direction vector of the line
        dx = -np.sin(angle)
        dy = np.cos(angle)

        # Draw a line long enough to span the image
        length = 2 * np.hypot(width, height)

        pt1 = (
            int(round(x0 + length * dx)),
            int(round(y0 + length * dy))
        )
        pt2 = (
            int(round(x0 - length * dx)),
            int(round(y0 - length * dy))
        )

        cv2.line(annotated_binary, pt1, pt2, (0, 0, 255), 2)

    # Each line satisfies x * cos(theta) + y * sin(theta) = rho.
    grid_points = {}
    polar_lines = list(zip(peak_distances, peak_angles))
    for (rho1, theta1), (rho2, theta2) in combinations(polar_lines, 2):
        cos1, sin1 = np.cos(theta1), np.sin(theta1)
        cos2, sin2 = np.cos(theta2), np.sin(theta2)
        determinant = cos1 * sin2 - sin1 * cos2
        if abs(determinant) < 1e-8:
            continue

        x = (rho1 * sin2 - sin1 * rho2) / determinant
        y = (cos1 * rho2 - rho1 * cos2) / determinant
        pixel_x, pixel_y = round(x), round(y)
        if 0 <= pixel_x < width and 0 <= pixel_y < height:
            grid_points[(pixel_x, pixel_y)] = None

    for point in grid_points:
        cv2.circle(annotated_binary, point, 5, (0, 255, 0), -1)

    # 10. Display the results
    images = {
        "Step 1: Original Image": frame,
        "Step 2: Compute Gradient": magnitude_display,
        "Step 3: Apply Binary Threshold": binary,
        "Step 4: Hough Transform and Grid Detection": annotated_binary,
    }
    if diagnostics is None:
        global_display(images)
    else:
        diagnostics.update(images)

    if len(grid_points) != 16:
        raise GridNotDetectedError(
            f"Grid not detected ({len(grid_points)} out of 16 intersections)"
        )

    return list(grid_points)


def compute_homography(grid_points, frame):
    """
    Map camera pixels to millimeters on the grid.

    Input:
        grid_points : points detected in the image
        frame       : source image (BGR)

    Output:
        H : 3x3 homography matrix
    """
    
    points = np.asarray(grid_points, dtype=np.float32)
    if len(points) < 4 or not np.isfinite(points).all():
        raise GridNotDetectedError("Invalid grid corners")

    hull = cv2.convexHull(points)
    perimeter = cv2.arcLength(hull, True)
    corners = cv2.approxPolyDP(
        hull, 0.02 * perimeter, True
    ).reshape(-1, 2)

    if len(corners) != 4 or not cv2.isContourConvex(corners):
        raise GridNotDetectedError("Grid not detected")

    center = corners.mean(axis=0)
    angles = np.arctan2(
        corners[:, 1] - center[1],
        corners[:, 0] - center[0]
    )
    corners = corners[np.argsort(angles)]

    # Order clockwise from the top-left corner of the image.
    corners = np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)

    # Define a 700 x 700 mm destination square at 1 px/mm
    side = GRID_SIDE_MM
    square = np.array([
        [0, 0],
        [side, 0],
        [side, side],
        [0, side]
    ], dtype=np.float32)

    # Compute the homography
    H = cv2.getPerspectiveTransform(corners, square)
    if not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise GridNotDetectedError("Invalid grid homography")

    # Check that the projection is defined across the entire camera image.
    height, width = frame.shape[:2]
    frame_corners = np.array(
        [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)],
        dtype=np.float64
    )
    denominators = frame_corners @ H[2, :2] + H[2, 2]
    if denominators.min() <= 0 <= denominators.max():
        raise GridNotDetectedError("Grid not detected")

    return H


def detect_shape_in_cell(cell):
    """
    Detect a cross or square in a cell.

    Outputs:
        shape    : "cross", "square", or None
        vertices : Nx2 vertex coordinates within the cell
    """

    # Convert the cell to grayscale
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)

    # Check that the contrast is sufficient
    dark, light = np.percentile(gray, (5, 95))
    if light - dark < 25: 
        return None, None  # the cell is empty (no cross or square)

    # Extract dark shapes from the light background (tresholding)
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    # Detect contours
    contours, _ = cv2.findContours(
        binary,                   # Binary input image
        cv2.RETR_LIST,            # look for all the contours, not just the outer or inner ones
        cv2.CHAIN_APPROX_SIMPLE   # Remove redundant points along straight segments (this keeps only the angles)
    )

    height, width = gray.shape

    # Inspect contours from largest to smallest
    for contour in sorted(
        contours,             # List of detected contours
        key=cv2.contourArea,   # Sort contours by their area
        reverse=True          # Sort in descending order
    ):

        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        # Since contours are sorted by decreasing area, stop if the current contour
        # covers less than 1.5% of the cell area, as smaller contours are likely noise.
        if area < 0.015 * width * height:
            break

        # Skip contours that touch the edges
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue

        # Approximate the contour with a polygon
        perimeter = cv2.arcLength(
            contour,                 
            True                     # Treat the contour as a closed curve
        )
        polygon = cv2.approxPolyDP(
            contour,                 
            0.025 * perimeter,       # Maximum approximation error (2.5% of the perimeter)
            True                     # Ensure that the polygon is closed
        )

        # Check that the shape is not too elongated
        _, (side_a, side_b), _ = cv2.minAreaRect(contour)

        if min(side_a, side_b) < 0.65 * max(side_a, side_b):
            continue

        # Identify a square
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            shape = "square"

        # Identify a cross
        elif (len(polygon) >= 8 and area < 0.85 * cv2.contourArea(cv2.convexHull(contour))):
            shape = "cross"

        # Skip contours that do not match either shape
        else:
            continue

        # Return the vertices of the detected polygon
        vertices = polygon[:, 0].astype(np.float32)

        return shape, vertices

    return None, None


def detect_board(frame, H, *, diagnostics=None):
    """
    Detect shapes in the 700 x 700 mm grid.

    Outputs:
        board    : 3x3 array ("cross", "square", or None)
        obstacles : one polygon per detected shape, in mm

    Fixed coordinate system:
        Origin: top-left corner
        X: rightward
        Y: downward
    """

    margin = 8

    grid_size = GRID_SIDE_MM + 1
    rectified = cv2.warpPerspective(frame, H, (grid_size, grid_size))

    height, width = frame.shape[:2]
    corners = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                       dtype=np.float64)
    projected = np.column_stack((corners, np.ones(4))) @ H.T
    denominators = projected[:, 2]
    rectified_display = rectified

    # A horizon within the image prevents fitting its entire projection.
    if np.all(denominators > 0) or np.all(denominators < 0):
        projected = projected[:, :2] / denominators[:, None]
        lower = projected.min(axis=0)
        span_x, span_y = projected.max(axis=0) - lower
        scale = min(1.0, (width - 1) / span_x, (height - 1) / span_y)
        fit = np.array([
            [scale, 0, -scale * lower[0]],
            [0, scale, -scale * lower[1]],
            [0, 0, 1],
        ])
        display_size = (int(np.ceil(span_x * scale)) + 1, int(np.ceil(span_y * scale)) + 1)
        rectified_display = cv2.warpPerspective(frame, fit @ H, display_size)
    if diagnostics is None:
        global_display({"Step 5: Compute Homography and Rectify Image": rectified_display})
    else:
        diagnostics["Step 5: Compute Homography and Rectify Image"] = rectified_display

    # Initialize the shape array and the obstacle list
    board = np.full((3, 3), None, dtype=object)
    obstacles = []

    # Compute the boundaries of the nine cells
    boundaries = np.rint(np.linspace(0, GRID_SIDE_MM, 4)).astype(int)

    # Iterate over the three rows and columns
    for row in range(3):
        for col in range(3):

            x0 = boundaries[col] + margin
            x1 = boundaries[col + 1] - margin
            y0 = boundaries[row] + margin
            y1 = boundaries[row + 1] - margin

            # Extract the cell without the grid lines
            cell = rectified[y0:y1, x0:x1]

            # Detect the shape and its vertices
            shape, vertices = detect_shape_in_cell(cell)

            board[row, col] = shape

            if vertices is not None:
                vertices_mm = vertices + np.float32([x0, y0])
                obstacles.append(Polygon(vertices_mm))

    return board, obstacles


def get_goal_position(best_move):
    """Return the center of the target cell in millimeters."""
    if best_move is None:
        return None

    row, col = best_move
    cell_size = GRID_SIDE_MM / 3
    return (col + 0.5) * cell_size, (row + 0.5) * cell_size


# ==========================================================
# REAL TIME
# ==========================================================
# Estimate the Thymio pose and project it onto the camera image.


def detect_thymio(frame, H, detector=None):
    """Return (x, y, theta) in mm and radians, or None."""
    if detector is None:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(dictionary)

    corners, ids, _ = detector.detectMarkers(frame)
    points = None
    if ids is not None:
        for marker_corners, marker_id in zip(corners, ids.ravel()):
            if marker_id == THYMIO_MARKER_ID:
                points = marker_corners.reshape(4, 2)
                break
    if points is None:
        return None

    points_mm = cv2.perspectiveTransform(points[None, :, :], H)[0]
    x, y = points_mm.mean(axis=0)
    dx, dy = points_mm[1] - points_mm[0]
    return float(x), float(y), float(np.arctan2(dy, dx))


def project_to_camera(points_mm, to_camera):
    """Project coordinates in mm to integer pixel coordinates."""
    points = np.asarray(points_mm, dtype=np.float32).reshape(1, -1, 2)
    return np.rint(cv2.perspectiveTransform(points, to_camera)[0]).astype(np.int32)


def draw_thymio(frame, thymio_pos, to_camera):
    label = "Thymio not detected"
    if thymio_pos is not None:
        x, y, theta = thymio_pos
        arrow_mm = [(x, y), (x + 50 * np.cos(theta), y + 50 * np.sin(theta))]
        center, end = project_to_camera(arrow_mm, to_camera)
        cv2.circle(frame, tuple(center), 5, (0, 0, 255), -1)
        cv2.arrowedLine(frame, tuple(center), tuple(end), (255, 0, 0), 3)
        label = f"Thymio ({x:.1f}, {y:.1f}) mm | {np.degrees(theta):.1f} deg"

    cv2.putText(frame, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2, cv2.LINE_AA)


# ==========================================================
# FULL VISION INITIALIZATION
# ==========================================================
# Process one frame to obtain the homography, obstacles, and target position.

def initialize_vision(frame):
    """
    Initialize the full vision pipeline from a single image.

    Input:
        frame : camera image

    Output:
        H : homography to the rectified grid
        obstacles : polygons detected in the grid, in mm
        goal_mm : center of the target cell in mm, or None
    """
    diagnostics = {}
    detection_result = None
    try:
        grid_points = detect_grid(frame, diagnostics=diagnostics)
        H = compute_homography(grid_points, frame)
        board, obstacles = detect_board(frame, H, diagnostics=diagnostics)
        best_move = find_best_move(board)
        goal_mm = get_goal_position(best_move)

        detection_result = (frame, H, board, obstacles, best_move, goal_mm)
    finally:
        global_display(diagnostics, detection_result=detection_result)

    return H, obstacles, goal_mm


# ==========================================================
# MAIN
# ==========================================================

def main():

    # --------------------------------------------------
    # CAMERA STARTUP
    # --------------------------------------------------

    cap = initialize_camera(CAMERA_ID, CAMERA_WIDTH, FPS, WARMUP_FRAMES)

    try:
        # --------------------------------------------------
        # ONE-TIME VISION INITIALIZATION
        # --------------------------------------------------

        ret, frame = cap.read()

        if not ret:
            raise RuntimeError("Could not read the image")

        initialize_vision(frame)
        cv2.waitKey(0)

    except GridNotDetectedError as error:
        print(error, flush=True)
        cv2.waitKey(0)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
