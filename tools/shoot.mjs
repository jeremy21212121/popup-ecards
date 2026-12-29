// Deterministic screenshots of the card in headless Chrome.
//
//   node tools/shoot.mjs [--card card2] [--out DIR] [--only name,name] [--size 1440x900]
//                        [--chrome /path/to/chrome] [--profile DIR] [--flow]
//
// Serves the card's folder (default card1/) on a random local port, opens it with ?debug=1, and for each
// shot calls window.__card.setState(...) which renders a settled frame.
// --flow additionally clicks through the real UI (landing → open → close).
// Exits non-zero on any console error, page error, failed request, or any
// request that leaves the local origin.
import http from 'node:http';
import os from 'node:os';
import { createReadStream, existsSync, mkdirSync, mkdtempSync, rmSync, statSync } from 'node:fs';
import { dirname, extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] && !args[i + 1].startsWith('--') ? args[i + 1] : fallback;
};
const flag = (name) => args.includes(`--${name}`);

const cardName = opt('card', process.env.CARD || 'card1');
const siteRoot = resolve(here, '..', cardName);
const outDir = resolve(opt('out', cardName === 'card1' ? join(here, 'build', 'shots') : join(here, 'build', cardName, 'shots')));
const only = opt('only', '').split(',').filter(Boolean);
const [defW, defH] = opt('size', '1440x900').split('x').map(Number);
const chromePath = opt('chrome', process.env.CHROME_PATH || '/usr/bin/google-chrome');

const desktop = { width: defW, height: defH, deviceScaleFactor: 1 };
const phonePortrait = { width: 390, height: 844, deviceScaleFactor: 2, isMobile: true, hasTouch: true };
const phoneLandscape = { width: 844, height: 390, deviceScaleFactor: 2, isMobile: true, hasTouch: true };

// ui: false hides the DOM overlay so only the 3D scene is captured.
const SHOTS = [
  { name: 'cover', state: { thetaDeg: 3, view: 'cover', ui: false } },
  { name: 'fold-045', state: { thetaDeg: 45, view: 'open', ui: false } },
  { name: 'fold-090', state: { thetaDeg: 90, view: 'open', ui: false } },
  { name: 'fold-135', state: { thetaDeg: 135, view: 'open', ui: false } },
  { name: 'open', state: { thetaDeg: 180, view: 'open', ui: false } },
  { name: 'top', state: { thetaDeg: 180, view: 'top', ui: false } },
  { name: 'closeup', state: { thetaDeg: 180, view: 'closeup', ui: false } },
  { name: 'half', state: { thetaDeg: 100, view: 'half', ui: false } },
  { name: 'left-note', state: { thetaDeg: 180, view: 'left', ui: false } },
  { name: 'right-note', state: { thetaDeg: 180, view: 'right', ui: false } },
  { name: 'phone-portrait', viewport: phonePortrait, state: { thetaDeg: 180, view: 'open', ui: true } },
  { name: 'phone-landscape', viewport: phoneLandscape, state: { thetaDeg: 180, view: 'open', ui: true } },
];

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8', '.webp': 'image/webp', '.png': 'image/png',
  '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.ico': 'image/x-icon', '.woff2': 'font/woff2',
};

function serve() {
  const server = http.createServer((req, res) => {
    const urlPath = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    let file = normalize(join(siteRoot, urlPath));
    if (file !== siteRoot && !file.startsWith(siteRoot + sep)) { res.writeHead(403).end(); return; }
    if (existsSync(file) && statSync(file).isDirectory()) file = join(file, 'index.html');
    if (!existsSync(file)) { res.writeHead(404).end('not found'); return; }
    res.writeHead(200, { 'Content-Type': MIME[extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    createReadStream(file).pipe(res);
  });
  return new Promise((ok) => server.listen(0, '127.0.0.1', () => ok(server)));
}

const problems = [];
const note = (msg) => { problems.push(msg); console.error('PROBLEM  ' + msg); };

const server = await serve();
const origin = `http://127.0.0.1:${server.address().port}`;
// A throwaway browser profile, never the user's real one. Chrome keeps a
// socket under TMPDIR whose path must stay short, so leave TMPDIR alone and
// use --profile to choose where the profile itself lives.
const givenProfile = opt('profile', '');
const profile = givenProfile ? resolve(givenProfile) : mkdtempSync(join(os.tmpdir(), 'ecard-chrome-'));
mkdirSync(profile, { recursive: true });
mkdirSync(outDir, { recursive: true });

const browser = await puppeteer.launch({
  executablePath: chromePath,
  headless: true,
  userDataDir: profile,
  args: [
    '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist',
    '--hide-scrollbars', '--force-color-profile=srgb', '--no-first-run', '--no-default-browser-check',
    '--disable-extensions', '--disable-background-networking', '--disable-component-update',
  ],
});

async function openPage(viewport, query = '?debug=1') {
  const page = await browser.newPage();
  await page.setViewport(viewport);
  page.on('console', (msg) => {
    if (msg.type() === 'error' || msg.type() === 'warn') note(`console.${msg.type()}: ${msg.text()}`);
  });
  page.on('pageerror', (err) => note(`page error: ${err.message}`));
  page.on('requestfailed', (req) => note(`request failed: ${req.url()} (${req.failure()?.errorText})`));
  page.on('request', (req) => {
    const url = req.url();
    if (!url.startsWith(origin) && !url.startsWith('data:') && !url.startsWith('blob:')) note(`external request: ${url}`);
  });
  page.on('response', (res) => {
    if (res.status() >= 400 && !res.url().endsWith('/favicon.ico')) note(`HTTP ${res.status()}: ${res.url()}`);
  });
  await page.goto(`${origin}/${query}`, { waitUntil: 'load' });
  await page.waitForFunction('window.__card && window.__card.ready === true', { timeout: 60000 });
  return page;
}

try {
  const wanted = SHOTS.filter((s) => !only.length || only.includes(s.name));
  let page = null;
  let current = null;
  for (const shot of wanted) {
    const viewport = shot.viewport ?? desktop;
    if (!page || current !== viewport) {
      if (page) await page.close();
      page = await openPage(viewport);
      current = viewport;
      if (shot === wanted[0]) console.log('info', JSON.stringify(await page.evaluate(() => window.__card.info())));
    }
    await page.evaluate((state) => window.__card.setState(state), shot.state);
    const file = join(outDir, `${shot.name}.png`);
    await page.screenshot({ path: file });
    console.log('shot ', file);
  }
  if (page) await page.close();

  if (flag('flow')) {
    // Real interaction path, no forced state: landing → click → open → close → reopen.
    const p = await openPage(desktop);
    const phase = () => p.evaluate(() => window.__card.info().phase);
    const waitPhase = (name) => p.waitForFunction((n) => window.__card.info().phase === n, { timeout: 30000 }, name);
    await p.screenshot({ path: join(outDir, 'flow-1-landing.png') });
    if ((await phase()) !== 'closed') note(`flow: expected phase "closed" on load, got "${await phase()}"`);
    await p.mouse.click(desktop.width / 2, desktop.height / 2);
    await waitPhase('open');
    await p.screenshot({ path: join(outDir, 'flow-2-open.png') });
    await p.click('[data-action="close"]');
    await waitPhase('closed');
    await p.screenshot({ path: join(outDir, 'flow-3-closed-again.png') });
    await p.keyboard.press('Enter');
    await waitPhase('open');
    await p.click('[data-action="message"]');
    await new Promise((r) => setTimeout(r, 600));
    await p.screenshot({ path: join(outDir, 'flow-4-message.png') });
    console.log('flow  ok');
    await p.close();
  }
} catch (err) {
  note(`driver: ${err.stack || err}`);
} finally {
  await browser.close();
  server.close();
  if (!givenProfile) rmSync(profile, { recursive: true, force: true });
}

console.log(problems.length ? `\n${problems.length} problem(s)` : '\nno problems');
process.exit(problems.length ? 1 : 0);
