"""Generate a printable A4 (300 DPI) ChArUco calibration board (PNG + exact-scale PDF)."""
import cv2
import numpy as np
from PIL import Image

from config import (
    ASSETS_DIR,
    CHARUCO_MARKER_LEN_M,
    CHARUCO_SQUARES_X,
    CHARUCO_SQUARES_Y,
    CHARUCO_SQUARE_LEN_M,
    create_charuco_board,
)


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    dpi = 300
    px_per_m = dpi / 0.0254  # 11811.0236 px/m

    # A4 landscape: 297 mm x 210 mm
    page_w = int(round(0.297 * px_per_m))
    page_h = int(round(0.210 * px_per_m))

    board_w_m = CHARUCO_SQUARES_X * CHARUCO_SQUARE_LEN_M  # 210 mm
    board_h_m = CHARUCO_SQUARES_Y * CHARUCO_SQUARE_LEN_M  # 150 mm
    board_w_px = int(round(board_w_m * px_per_m))
    board_h_px = int(round(board_h_m * px_per_m))

    _, board, _ = create_charuco_board()
    board_img = board.generateImage((board_w_px, board_h_px), marginSize=0, borderBits=1)

    page = np.full((page_h, page_w), 255, dtype=np.uint8)
    x0 = (page_w - board_w_px) // 2
    y0 = (page_h - board_h_px) // 2 - 40
    page[y0 : y0 + board_h_px, x0 : x0 + board_w_px] = board_img

    text1 = (
        f"SO-101 ChArUco {CHARUCO_SQUARES_X}x{CHARUCO_SQUARES_Y} | DICT_5X5_100 | "
        f"Square={CHARUCO_SQUARE_LEN_M*1000:.1f}mm | Marker={CHARUCO_MARKER_LEN_M*1000:.1f}mm"
    )
    text2 = (
        "PRINT AT 100% ACTUAL SIZE (NO FIT-TO-PAGE) ON A4 LANDSCAPE. "
        f"RULER CHECK: 5 SQUARES = {5*CHARUCO_SQUARE_LEN_M*1000:.1f}mm, 7 SQUARES = {board_w_m*1000:.1f}mm"
    )
    cv2.putText(page, text1, (x0, y0 + board_h_px + 95), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 0, 3, cv2.LINE_AA)
    cv2.putText(page, text2, (x0, y0 + board_h_px + 160), cv2.FONT_HERSHEY_SIMPLEX, 1.15, 0, 2, cv2.LINE_AA)
    cv2.putText(page, "ORIGIN (corner 0 near top-left)", (x0, y0 - 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2, cv2.LINE_AA)

    out_png = ASSETS_DIR / "charuco_a4_7x5_30mm.png"
    out_pdf = ASSETS_DIR / "charuco_a4_7x5_30mm.pdf"

    pil_img = Image.fromarray(page, mode="L")
    pil_img.save(str(out_png), dpi=(dpi, dpi))
    pil_img.save(str(out_pdf), "PDF", resolution=float(dpi))

    print(f"Saved PNG: {out_png}")
    print(f"Saved PDF (recommended for exact 100% A4 printing): {out_pdf}")
    print(f"Board target size: {board_w_m*1000:.1f} x {board_h_m*1000:.1f} mm")


if __name__ == "__main__":
    main()
