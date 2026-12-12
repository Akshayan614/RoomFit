// End-to-end check of Add piece on the hallway: node add_flow.mjs <port> <rawMesh.glb>
import puppeteer from 'puppeteer-core';
const [port, rawMesh] = process.argv.slice(2);
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--enable-webgl', '--ignore-gpu-blocklist', '--use-angle=metal', '--window-size=1500,900'], defaultViewport: { width: 1500, height: 900, deviceScaleFactor: 1 } });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const problems = [];
const open = async (query) => {
  const page = await browser.newPage();
  page.on('console', (m) => { if (['error', 'warning'].includes(m.type()) && !m.text().includes('404')) problems.push(`${m.type()}: ${m.text()}`); });
  page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
  await page.goto(`http://127.0.0.1:${port}/?scene=hallway${query}`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.roomfit && window.roomfit.ready, { timeout: 120000 });
  await wait(1200);
  return page;
};
const check = (name, ok, detail = '') => console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`);
const added = (page) => page.evaluate(() => window.roomfit.snapshot().filter((e) => e.from && !e.deleted));

let page = await open('&original');
// 1. A piece from another room, through the panel and the mouse.
await page.keyboard.press('a');
await page.waitForSelector('#add-panel:not([hidden])');
await page.select('#add-source', 'pennovation_floor');
await page.type('#add-search', 'sofa 10');
await wait(300);
const source = await page.evaluate(async () => (await window.roomfit.getCatalog()).scenes.find((s) => s.name === 'pennovation_floor').pieces.find((p) => p.name === 'sofa_010'));
await page.click('#add-list .row');
await page.waitForFunction(() => window.roomfit.placing, { timeout: 20000 });
const box = await (await page.$('#viewport')).boundingBox();
await page.mouse.move(box.x + box.width * 0.45, box.y + box.height * 0.62);
await page.mouse.move(box.x + box.width * 0.47, box.y + box.height * 0.64);
await page.keyboard.press('q');
const turned = await page.evaluate(() => window.roomfit.placing.piece.group.rotation.y);
check('Q turns the piece while it is being placed', Math.abs(turned - Math.PI / 12) < 1e-6);
check('nothing is recorded until it is put down', (await added(page)).length === 0);
await page.mouse.down(); await page.mouse.up();
await wait(500);
let state = await page.evaluate(() => { const p = window.roomfit.selected; return { size: [p.size.w, p.size.h, p.size.d], y: p.group.position.y, placing: !!window.roomfit.placing, label: p.label }; });
check('piece from another room keeps its size', state.size.every((v, i) => Math.abs(v - source.size[i]) < 1e-6), `${state.label} ${state.size.map((v) => v.toFixed(3)).join(' x ')} m`);
check('it stands on the floor', Math.abs(state.y) < 1e-6 && !state.placing);

// 2. A mesh file with one real dimension, through the form.
await page.keyboard.press('a');
await page.waitForSelector('#add-panel:not([hidden])');
await (await page.$('#add-file')).uploadFile(rawMesh);
await page.evaluate(() => { document.getElementById('add-label').value = ''; });
await page.type('#add-label', 'Flow test chair');
await page.type('#add-kind', 'chair');
await page.select('#add-unit', 'in');
await page.type('#add-value', '36');
const t0 = Date.now();
await page.click('#add-import');
await page.waitForFunction(() => window.roomfit.placing, { timeout: 120000 });
const importSeconds = (Date.now() - t0) / 1000;
await page.mouse.move(box.x + box.width * 0.60, box.y + box.height * 0.50);
await page.mouse.move(box.x + box.width * 0.62, box.y + box.height * 0.52);
await page.mouse.down(); await page.mouse.up();
await wait(500);
state = await page.evaluate(() => { const p = window.roomfit.selected; const b = p.record.geometry.boundingBox; return { size: [p.size.w, p.size.h, p.size.d], y: p.group.position.y, low: b.min.y, centre: [(b.min.x + b.max.x) / 2, (b.min.z + b.max.z) / 2], id: p.id }; });
check('imported file is scaled to the typed height (36 in = 0.9144 m)', Math.abs(state.size[1] - 0.9144) < 5e-4, `${state.size.map((v) => v.toFixed(3)).join(' x ')} m, import took ${importSeconds.toFixed(1)} s`);
check('its base is at height 0 and its pivot under its centre', Math.abs(state.low) < 1e-4 && Math.hypot(...state.centre) < 1e-4 && Math.abs(state.y) < 1e-6);
const libraryId = state.id.split('/')[1].split('__')[0];

// 3. Undo, redo.
const before = await added(page);
await page.evaluate(() => { window.roomfit.undo(); window.roomfit.undo(); });
await wait(600);
check('undo twice removes both', (await added(page)).length === 0, `${before.length} before`);
await page.evaluate(() => { window.roomfit.redo(); window.roomfit.redo(); });
await wait(600);
const after = await added(page);
check('redo twice brings both back where they were', JSON.stringify(after) === JSON.stringify(before));

// 4. Save, reload.
await page.evaluate(() => window.roomfit.saveLayout());
await wait(800);
await page.close();
page = await open('');
const reloaded = await added(page);
check('saved layout reloads with both added pieces', JSON.stringify(reloaded) === JSON.stringify(before), `${reloaded.length} added pieces`);
const meshes = await page.evaluate(() => [...window.roomfit.objects.values()].filter((p) => p.added).map((p) => ({ visible: p.group.visible, triangles: p.record.geometry.index.count / 3 })));
check('their meshes are loaded and shown', meshes.length === 2 && meshes.every((m) => m.visible && m.triangles > 100), JSON.stringify(meshes));
await (await page.$('#viewport')).screenshot({ path: 'add/flow_reloaded.png' });

// Leave the scene as it was.
await page.evaluate(() => fetch('api/layout?scene=hallway', { method: 'DELETE' }));
console.log('library id to remove:', libraryId);
console.log(problems.length ? 'PROBLEMS:\n' + problems.join('\n') : 'no console errors');
await browser.close();
