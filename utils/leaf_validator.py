import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageStat

# Calibrated from real field, lab, and non-leaf images in static/uploads/
MIN_IMAGE_DIM = 100
BLUR_LAPLACIAN_THRESHOLD = 35.0


def load_rgb_image(image_path):
    """
    Opens an image once, applies EXIF orientation (fixes rotated phone photos),
    and returns a PIL RGB Image. Raises ValueError for invalid/corrupted files.
    """
    try:
        with Image.open(image_path) as pil_img:
            pil_img.load()
            return ImageOps.exif_transpose(pil_img).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def is_flat_or_non_foliage(resized_256):
    """
    Fast pre-check before blur detection: rejects images with no plant foliage
    (sky, indoor pets, faces, documents) or completely flat surfaces (solid green
    walls, neon screens) so they are reported as non-leaf rather than blurry.
    """
    arr = np.asarray(resized_256, dtype=np.float32)
    hsv_arr = np.asarray(resized_256.convert("HSV"), dtype=np.float32)
    h = hsv_arr[:, :, 0] * (360.0 / 255.0)
    s = hsv_arr[:, :, 1] / 255.0
    v = hsv_arr[:, :, 2] / 255.0
    green_foliage_mask = (h >= 35) & (h <= 165) & (s >= 0.08) & (v >= 0.08)
    if float(np.mean(green_foliage_mask)) < 0.035:
        return True, "No crop leaf foliage detected. Please upload a clear photo of a plant leaf."

    gray = resized_256.convert("L")
    edge_mean = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]
    color_std_avg = float((np.std(arr[:, :, 0]) + np.std(arr[:, :, 1]) + np.std(arr[:, :, 2])) / 3.0)
    if color_std_avg < 10.0 and edge_mean < 4.0:
        return True, "Flat or textureless surface detected (e.g. wall, paper, or uniform cloth)."
    if edge_mean < 3.0:
        return True, "Textureless or empty surface detected. Please upload a clear photo of a plant leaf."
    return False, "OK"


def validate_image_quality(pil_img, resized_256=None):
    """
    Validates minimum resolution and sharpness (blur detection via Laplacian variance).
    Returns:
        is_ok (bool)
        issue_type (str): 'OK' | 'too_small' | 'blurry'
        message (str)
        metrics (dict): width, height, laplacian_var, avg_luminance
    """
    w, h = pil_img.size
    if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
        return (
            False,
            "too_small",
            f"Image resolution is too small ({w}×{h}px). Please upload a clearer photo (at least {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM}px).",
            {"width": w, "height": h, "laplacian_var": 0.0, "avg_luminance": 0.0},
        )

    img_256 = resized_256 if resized_256 is not None else pil_img.resize((256, 256))
    arr = np.asarray(img_256, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    avg_lum = float(np.mean(gray))
    metrics = {
        "width": w,
        "height": h,
        "laplacian_var": round(lap_var, 1),
        "avg_luminance": round(avg_lum, 1),
    }

    if lap_var < BLUR_LAPLACIAN_THRESHOLD:
        return (
            False,
            "blurry",
            "The uploaded leaf image is too blurry to analyze reliably. Please hold the camera steady and upload a clearer, well-focused photo.",
            metrics,
        )

    return True, "OK", "OK", metrics


def validate_leaf(image_source, resized_256=None):
    """
    Validates whether an image contains a real agricultural leaf or an
    artificial/non-leaf object (e.g. cat, dog, person, cricket player, flat
    green wall, green cloth, green plastic, neon graphics, document, sky, or
    an animal/person outdoors in front of a blurry grassy/garden background).

    Accepts either a file path (str/os.PathLike) or a pre-decoded PIL RGB Image
    to avoid redundant disk reads during inference.

    Returns:
        is_valid (bool): True if image passes leaf characteristics, False otherwise.
        reason (str): Description if rejected, or 'OK'.
    """
    try:
        if resized_256 is not None:
            img_resized = resized_256
        elif isinstance(image_source, Image.Image):
            img_resized = image_source.convert("RGB").resize((256, 256))
        else:
            img_rgb = load_rgb_image(image_source)
            img_resized = img_rgb.resize((256, 256))

        arr = np.asarray(img_resized, dtype=np.float32)

        # ------------------------------------------------------------------
        # 1. Biological Foliage Green & Plant Hue Ratio Check
        # ------------------------------------------------------------------
        img_hsv = img_resized.convert("HSV")
        hsv_arr = np.asarray(img_hsv, dtype=np.float32)
        h = hsv_arr[:, :, 0] * (360.0 / 255.0)  # 0-360
        s = hsv_arr[:, :, 1] / 255.0           # 0-1
        v = hsv_arr[:, :, 2] / 255.0           # 0-1

        green_foliage_mask = (h >= 35) & (h <= 165) & (s >= 0.08) & (v >= 0.08)
        green_foliage_ratio = float(np.mean(green_foliage_mask))

        if green_foliage_ratio < 0.035:
            return False, "No crop leaf foliage detected. Please upload a clear photo of a plant leaf."

        # ------------------------------------------------------------------
        # 2. Texture & Flat Surface Check
        # ------------------------------------------------------------------
        gray = img_resized.convert("L")
        edges_img = gray.filter(ImageFilter.FIND_EDGES)
        edges_arr = np.asarray(edges_img, dtype=np.float32)
        edge_stat = ImageStat.Stat(edges_img)
        edge_mean = edge_stat.mean[0]
        edge_var = edge_stat.var[0]

        std_r = np.std(arr[:, :, 0])
        std_g = np.std(arr[:, :, 1])
        std_b = np.std(arr[:, :, 2])
        color_std_avg = float((std_r + std_g + std_b) / 3.0)

        if color_std_avg < 10.0 and edge_mean < 4.0:
            return False, "Flat or textureless surface detected (e.g. wall, paper, or uniform cloth)."

        if edge_mean < 3.0:
            return False, "Textureless or empty surface detected. Please upload a clear photo of a plant leaf."

        # ------------------------------------------------------------------
        # 3. Out-of-Focus Green Backdrop Check (e.g. Animal/Person outdoors)
        # ------------------------------------------------------------------
        # Real in-focus crop leaves in our dataset all have green edge mean >= 12.2
        # and center 50% green coverage >= 0.44, whereas outdoor non-leaf photos
        # (cat/dog/person/cricket player in front of grass/crowd) have bokeh green
        # edge mean <= 9.3.
        if np.any(green_foliage_mask):
            green_edges = edges_arr[green_foliage_mask]
            gem = float(np.mean(green_edges)) if len(green_edges) > 0 else 0.0

            non_green_edges = edges_arr[~green_foliage_mask]
            ngem = float(np.mean(non_green_edges)) if len(non_green_edges) > 0 else 0.0

            center_green = float(np.mean(green_foliage_mask[64:192, 64:192]))

            if gem < 10.5 and ngem > 1.5 * gem:
                return False, "Non-leaf subject detected in front of a blurred plant background (e.g. person, animal, or object outdoors)."

            if gem < 10.5 and center_green < 0.40:
                return False, "Non-leaf object detected in the center of the photo. Please focus directly on the crop leaf."

            if center_green < 0.35 and ngem > 15.0:
                return False, "Non-leaf object detected in the center. Please focus directly on the crop leaf."

        # ------------------------------------------------------------------
        # 4. Synthetic / Neon Artificial Green Detection
        # ------------------------------------------------------------------
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]

        green_dominant_mask = (g > 50) & (g > r) & (g > b)
        if np.any(green_dominant_mask):
            g_dom = g[green_dominant_mask]
            r_dom = r[green_dominant_mask]
            b_dom = b[green_dominant_mask]

            neon_ratios = g_dom / (r_dom + b_dom + 1e-4)
            high_neon_fraction = float(np.mean(neon_ratios > 2.8))

            if high_neon_fraction > 0.40:
                return False, "Synthetic or neon green artificial object detected."

        # ------------------------------------------------------------------
        # 5. Smooth Synthetic Object Interior Check
        # ------------------------------------------------------------------
        if np.any(green_dominant_mask):
            green_edges = edges_arr[green_dominant_mask]
            internal_edge_density = float(np.mean(green_edges > 15.0))

            if green_foliage_ratio > 0.40 and internal_edge_density < 0.008 and edge_var < 40.0:
                return False, "Smooth synthetic green object detected (lacks leaf venation texture)."

        return True, "OK"

    except Exception as e:
        return False, f"Image processing error: {str(e)}"
