// The DOM overlay: open prompt, open-state controls, message panel and hints.
// It keeps no card state of its own. Intents go out through `actions`; the
// app tells it which phase, view and fold position to show.

const IDLE_AFTER_MS = 4000;
const INTERACTIVE = 'button, input, a, select, textarea, dialog';

/**
 * Fills `container` with the typed message as headings and paragraphs.
 * message: { heading, notes: [{ label, lines }] }; an empty line starts a
 * new paragraph.
 */
export function renderMessage(container, message, headingLevel = 3) {
  for (const note of message.notes) {
    const section = document.createElement('section');
    section.className = 'note';
    const label = document.createElement(`h${headingLevel}`);
    label.textContent = note.label;
    section.append(label);
    let paragraph = null;
    for (const line of note.lines) {
      if (line === '') {
        paragraph = null;
        continue;
      }
      if (paragraph) {
        paragraph.append(document.createElement('br'));
      } else {
        paragraph = document.createElement('p');
        section.append(paragraph);
      }
      paragraph.append(line);
    }
    container.append(section);
  }
}

/**
 * actions: { open(), close(), view(name), fold(fraction), layoutChanged() }
 * are called as the viewer asks for things; layoutChanged() means the strips
 * the overlay covers have changed. Returns the handle the app drives the
 * overlay with.
 */
export function createUi({ canvas, message, actions }) {
  const { body } = document;
  const overlay = document.querySelector('.overlay');
  const controls = overlay.querySelector('.controls');
  const openButton = overlay.querySelector('[data-action="open"]');
  const messageButton = controls.querySelector('[data-action="message"]');
  const viewButtons = [...controls.querySelectorAll('[data-view]')];
  const slider = controls.querySelector('input[type="range"]');
  const turnHint = overlay.querySelector('.turn-hint');
  const dialog = document.querySelector('dialog.message');
  const announcer = overlay.querySelector('[data-announce]');

  dialog.querySelector('.message-heading').textContent = message.heading;
  renderMessage(dialog.querySelector('.notes'), message);

  // --- intents ---------------------------------------------------------
  document.addEventListener('click', (event) => {
    const button = event.target.closest('[data-action]');
    if (!button) return;
    const action = button.dataset.action;
    if (action === 'open') actions.open();
    else if (action === 'close') actions.close();
    else if (action.startsWith('view-')) actions.view(button.dataset.view);
    else if (action === 'message') dialog.showModal();
    else if (action === 'message-close') dialog.close();
    else if (action === 'dismiss-hint') {
      turnHint.hidden = true;
      actions.layoutChanged();
    }
  });

  canvas.addEventListener('click', () => actions.open());

  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    // A focused control handles its own keys; this is for the bare page.
    if (event.target.closest(INTERACTIVE)) return;
    event.preventDefault();
    actions.open();
  });

  slider.addEventListener('input', () => actions.fold(Number(slider.value) / Number(slider.max)));
  // Letting go with the card folded shut closes it properly, so the cover and
  // its "open" prompt come back rather than a shut card that ignores clicks.
  slider.addEventListener('change', () => {
    if (Number(slider.value) === 0) actions.close();
  });

  // --- message panel ---------------------------------------------------
  // A press and release that both land on the dialog element but outside its
  // box are a click on the backdrop. Targeting the dialog is not enough by
  // itself: the second half of a double click on the button that opened it,
  // or a text selection that ends outside the sheet, does that too.
  const onBackdrop = (event) => {
    const box = dialog.getBoundingClientRect();
    return event.target === dialog && (event.clientX < box.left || event.clientX > box.right
      || event.clientY < box.top || event.clientY > box.bottom);
  };
  let pressedOnBackdrop = false;
  dialog.addEventListener('pointerdown', (event) => { pressedOnBackdrop = onBackdrop(event); });
  dialog.addEventListener('click', (event) => {
    if (pressedOnBackdrop && onBackdrop(event) && event.detail <= 1) dialog.close();
  });
  dialog.addEventListener('close', () => messageButton.focus());

  // If the page itself has been pinch-zoomed (the message panel allows it),
  // let a pinch on the card zoom the page back out before the card takes
  // gestures for itself again.
  if (window.visualViewport) {
    window.visualViewport.addEventListener('resize', () => {
      canvas.style.touchAction = window.visualViewport.scale > 1.01 ? 'auto' : '';
    });
  }

  // --- fading the controls when nobody is using them ------------------
  let idleTimer = 0;
  function wake() {
    delete body.dataset.idle;
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => { body.dataset.idle = ''; }, IDLE_AFTER_MS);
  }
  for (const type of ['pointermove', 'pointerdown', 'wheel', 'keydown', 'focusin']) {
    document.addEventListener(type, wake, { passive: true });
  }
  wake();

  // Focus follows the controls as they swap, for anyone driving by keyboard.
  let carryFocus = false;
  // What a screen reader is told when the card has finished changing state.
  const ANNOUNCEMENTS = { open: 'The card is open.', closed: 'The card is closed.' };
  let hasOpened = false;

  return {
    setPhase(phase) {
      if (phase === 'opening' || phase === 'closing') carryFocus = overlay.contains(document.activeElement);
      body.dataset.phase = phase;
      if (carryFocus && phase === 'open') viewButtons[0].focus();
      if (carryFocus && phase === 'closed') openButton.focus();
      if (phase === 'open') hasOpened = true;
      // Nothing to say about the first "closed": that is just the card arriving.
      if (ANNOUNCEMENTS[phase] && hasOpened) announcer.textContent = ANNOUNCEMENTS[phase];
      wake();
    },

    /** Mark which view button is current; null when the viewer has looked away. */
    setView(name) {
      for (const button of viewButtons) button.setAttribute('aria-pressed', String(button.dataset.view === name));
    },

    /** Show how far open the card is, 0 (closed) to 1 (flat). */
    setFold(fraction) {
      const percent = Math.round(fraction * 100);
      slider.value = String(fraction * Number(slider.max));
      slider.setAttribute('aria-valuetext', percent === 0 ? 'Closed' : percent === 100 ? 'Fully open' : `${percent}% open`);
    },

    /** The strips of the window, in CSS pixels, that the overlay may cover. */
    insets() {
      const hint = turnHint.getBoundingClientRect();
      return {
        top: Math.max(0, hint.bottom),
        right: 0,
        bottom: Math.max(0, window.innerHeight - controls.getBoundingClientRect().top),
        left: 0,
      };
    },

    /** Resolves once the stage has faded in from the loading screen. */
    revealed() {
      const seconds = Number.parseFloat(getComputedStyle(canvas).transitionDuration) || 0;
      return new Promise((resolve) => { setTimeout(resolve, seconds * 1000); });
    },

    /** Reduced motion: dip the stage to black, make the change, bring it back. */
    async fadeThrough(seconds, change) {
      const wait = () => new Promise((resolve) => { setTimeout(resolve, seconds * 1000); });
      canvas.style.transition = `opacity ${seconds}s linear`;
      canvas.style.opacity = '0';
      await wait();
      change();
      canvas.style.opacity = '';
      await wait();
      canvas.style.transition = '';
    },

    /** Debug stills: freeze every transition and optionally hide the overlay. */
    setStill(showOverlay) {
      body.dataset.still = '';
      body.dataset.overlay = showOverlay ? 'on' : 'off';
      wake();
    },
  };
}
