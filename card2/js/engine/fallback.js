// What people see when the 3D card cannot be drawn: a still picture of it,
// if one has been made, and the message as text.
import { renderMessage } from './ui.js';

export function showFallback(card) {
  const section = document.querySelector('.fallback');
  section.querySelector('.message-heading').textContent = card.message.heading;
  renderMessage(section.querySelector('.notes'), card.message, 2);

  // Only add the picture once it has loaded, so a missing poster leaves no gap.
  const poster = new Image();
  poster.alt = card.posterAlt;
  poster.className = 'poster';
  poster.addEventListener('load', () => section.prepend(poster));
  poster.src = new URL(card.posterFile, card.assetsUrl).href;

  section.hidden = false;
  document.body.dataset.phase = 'fallback';
  // The panel scrolls; give it the focus so the keyboard can scroll it at once.
  section.tabIndex = 0;
  section.focus({ preventScroll: true });
}
