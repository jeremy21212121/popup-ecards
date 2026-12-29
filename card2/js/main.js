// Boot. Only the card's settings and the fallback are imported up front; the
// 3D engine is loaded on demand. If any part of it fails to arrive or to run
// (an old browser, a dropped connection, no WebGL), the page can then still
// show a picture of the card and the message as text instead of waiting for
// ever. Opened from file://, the page shows its own notice (see index.html)
// and the card stays off: its files cannot be fetched from there.
import { card } from './cards/card2.js';
import { showFallback } from './engine/fallback.js';

async function boot() {
  try {
    const [{ start }, { webglAvailable }] = await Promise.all([
      import('./engine/app.js'),
      import('./engine/scene.js'),
    ]);
    if (!webglAvailable()) {
      showFallback(card);
      return;
    }
    await start(card, document.getElementById('stage'));
  } catch (error) {
    console.error(error);
    showFallback(card);
  }
}

if (window.location.protocol !== 'file:') boot();
