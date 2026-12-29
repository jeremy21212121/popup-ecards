# Pop-up e-cards

Two virtual 3D pop-up Christmas cards, recreated from photos of the paper originals.
Each card starts closed, opens when clicked, and its paper sculpture unfolds the way a
real sliceform pop-up does. You can orbit, zoom, scrub the fold, and read the message.

| Folder | Card |
|---|---|
| `card1/` | Square green card: tree, present, yellow fence, cardinal |
| `card2/` | Portrait white card: snowy tree, picket fence, Santa, reindeer, penguin, gingerbread man |

## Viewing

Each card folder is a self-contained static site with no build step. It has to be served
over HTTP; opening `index.html` straight from disk shows a notice instead.

```sh
npm run serve    # card 1 at http://localhost:8080
npm run serve2   # card 2 at http://localhost:8081
```

To host a card, upload its folder as-is to any static host and link to it with a
trailing slash. The pages make no external requests.

A computer, or a phone in landscape, gives the best view. If WebGL is unavailable the
page falls back to a still image and the typed message.

## How it works

- **Rendering:** [three.js](https://threejs.org/) r188, vendored in each card's
  `vendor/three/`, loaded as ES modules through an import map.
- **Engine:** `js/engine/` is the same in both cards. One number, the angle between the
  pages, drives the whole sculpture (`kinematics.js`).
- **Card data:** `js/cards/cardN.json` holds the page size and the list of slices;
  `js/cards/cardN.js` holds views, colours and the message text.
- **Art:** `assets/` holds the page and cover images and one image per pop-up slice.
  Slices are alpha-tested quads, so cut-outs cast real shadows.

### Editing the geometry

The page reads `cardN.json` on every load, so most edits only need a refresh.

- `slices[].offset` is the slice's distance in mm from the centre of the pop-up,
  measured across the slice. Family `A` and `B` are the two sets of parallel planes,
  each at 45° to the fold.
- `flipS` mirrors a slice's art left-to-right.
- `textures` only sets drawing-canvas sizes for the art build; changing it needs
  `npm run assets`.

Run `npm run check` afterwards to confirm the card still folds shut without the slices
passing through the pages or sticking out.

## Tools

`tools/` is not part of the deployed sites. It needs Node, Python 3 with Pillow, NumPy,
SciPy, pycairo and librsvg (via PyGObject), and Google Chrome for the screenshot scripts.

```sh
npm install
```

| Command | Card 2 | What it does |
|---|---|---|
| `npm run assets` | `assets2` | Rebuilds the images in `assets/` |
| `npm run check` | `check2` | Checks the fold geometry from closed to open |
| `npm run shots` | `shots2` | Renders a set of views in headless Chrome |
| `npm run poster` | `poster2` | Regenerates the fallback and link-preview images |

The source photos of the physical cards are not in this repository. The page and cover
art builds read them from the repository root, so `assets` cannot be re-run from a fresh
clone; the built images in `assets/` are committed.
