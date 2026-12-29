"""The red-and-white Nordic knit pattern printed in a disc on the inside spread.

Writes tools/build/knit_disc.png: a square RGBA image with the pattern drawn
edge to edge as crisp pixel art (pages.py clips it to a circle). The centre of
the square is the centre of the printed disc, which lies on the fold.

The pattern was read off the photographs, not invented. A cell grid was fitted
to the left page of card1_inside_straight_on.jpg, every cell classified red or
white and printed as text, and the bands below typed in from that printout.
What the printout shows:

* The art is a 30 x 101 cell tile repeated in both directions. The disc is
  141 cells across, so the bottom 40 rows repeat the top 40.
* Every band is mirror-symmetric left-right, but the two kinds of band do
  not share an axis. The zig-zag bands have a valley exactly on the fold; the
  star bands sit one cell to the right of where they would need to be, so the
  star nearest the fold has its centre column one cell right of the centre
  line. The print runs straight through the gutter: both pages show the same
  tile, with the 3 to 4 columns under the gutter missing.
* The white-on-red star band is the red-on-white one with colours swapped,
  plus a small white wedge between neighbouring star points and a red dot at
  the centre of each star.

Rows are written top to bottom, '#' = red, '.' = white.
"""
import numpy as np
from PIL import Image

from lib.paper import KNIT_RED, KNIT_WHITE
from lib.paths import BUILD, ensure_dirs

CELL_PX = 12
DISC_CELLS = 141                  # measured disc diameter: 141.1 cells (0.744 mm per cell at 105 mm)

TILE_W = 30
# Tile cell at the centre of the disc, i.e. on the fold. Column 0 is a star's
# centre column; the fold runs down the column to its left, which is a valley
# column of the zig-zags. Row 53 is the 6th row of the red-on-white star band.
# The two half-discs sit about a cell apart in height on the real card: the
# left one is centred 0.65 cell above the middle of that row, the right one
# 0.5 cell below it.
CENTRE_COL = 29
CENTRE_ROW = 53

# --- star bands ------------------------------------------------------------------
# Top half of the band (14 of its 27 rows, the last being the middle row) and
# left half of the tile: column 0 is the centre of a star, column 15 the centre
# of the dotted diamond between two stars. Both mirror.
STARS_RED_ON_WHITE = [
    "#.....#...#...#.",
    ".#...##....#...#",
    "#...###.....#...",
    "...####......#..",
    "..##.##.......#.",
    ".##..##........#",
    "##...##.........",
    "#....#########..",
    "#....########...",
    "#...#.....##...#",
    "#..#.....##...#.",
    "#.#.....##...#..",
    "##.....##...#...",
    "########...#...#",
]
STARS_WHITE_ON_RED = [
    ".#####.###.###.#",
    "#.###..####.###.",
    ".###...#####.###",
    "###....#.####.##",
    "##..#..#..####.#",
    "#..##..##..####.",
    "..###..#########",
    ".####.........##",
    ".####........###",
    ".###.#####..###.",
    ".##.#####..###.#",
    ".#.#####..###.##",
    "..#####..###.###",
    "#.......###.###.",
]

# --- zig-zag bands ---------------------------------------------------------------
# One 10-cell period. Red peaks on white carrying a dotted white zig-zag; the
# hanging version further up the disc is the same rows with the colours swapped.
ZIGZAG_PEAKS = [
    "....#.....",
    "...###....",
    "..#####...",
    ".##.#.##..",
    "##.###.##.",
    "#.#####.##",
    ".#######.#",
    "#########.",
    ".#######.#",
    "#########.",
]

RED, WHITE = "#", "."
RED_DOTS, WHITE_DOTS = ".#", "#."      # single-row dotted separators, 2-cell period


def _swap(rows: list) -> list:
    return [row.translate(str.maketrans("#.", ".#")) for row in rows]


def _star_band(half_rows: list) -> list:
    """Unfold a quarter of a star band into its 27 full-width rows."""
    rows = [row + row[-2:0:-1] for row in half_rows]      # 16 columns -> 30
    return rows + rows[-2::-1]                            # 14 rows -> 27


def _repeat(period: str) -> str:
    return (period * TILE_W)[:TILE_W]


def tile() -> np.ndarray:
    """The repeating tile as a boolean array (rows, TILE_W): True = red."""
    bands = (
        _star_band(STARS_WHITE_ON_RED)
        + [RED] * 4
        + [WHITE, RED_DOTS, WHITE]
        + [RED]
        + _swap(ZIGZAG_PEAKS)
        + [WHITE] * 3
        + _star_band(STARS_RED_ON_WHITE)
        + [WHITE] * 4
        + [RED] * 5
        + [WHITE_DOTS, RED]
        + [WHITE]
        + ZIGZAG_PEAKS
        + [RED] * 4
    )
    return np.array([[ch == "#" for ch in _repeat(row)] for row in bands])


def pattern(cells: int = DISC_CELLS) -> np.ndarray:
    """The cells x cells block of the pattern centred on the disc centre. True = red."""
    t = tile()
    offsets = np.arange(cells) - cells // 2
    rows = (CENTRE_ROW + offsets) % t.shape[0]
    cols = (CENTRE_COL + offsets) % t.shape[1]
    return t[np.ix_(rows, cols)]


def render(cells: int = DISC_CELLS, cell_px: int = CELL_PX) -> np.ndarray:
    """Pixel art, RGBA uint8: every cell a flat square of cell_px pixels."""
    red = np.kron(pattern(cells), np.ones((cell_px, cell_px), bool))
    rgb = np.where(red[..., None], np.array(KNIT_RED, np.uint8), np.array(KNIT_WHITE, np.uint8))
    alpha = np.full(red.shape + (1,), 255, np.uint8)
    return np.concatenate([rgb, alpha], axis=-1)


def main() -> None:
    ensure_dirs()
    rgba = render()
    Image.fromarray(rgba, mode="RGBA").save(BUILD / "knit_disc.png", optimize=True)
    t = tile()
    print(f"  knit_disc.png {rgba.shape[1]} x {rgba.shape[0]} px: {DISC_CELLS} cells of {CELL_PX} px, "
          f"tile {t.shape[1]} x {t.shape[0]} cells")


if __name__ == "__main__":
    main()
