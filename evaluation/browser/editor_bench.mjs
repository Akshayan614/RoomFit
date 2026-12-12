// Editor measurements and behaviour checks: node editor_bench.mjs <port> <outJson> <scene...>
import puppeteer from 'puppeteer-core';
import fs from 'fs';
const [port, outJson, ...scenes] = process.argv.slice(2);
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--enable-webgl', '--ignore-gpu-blocklist', '--use-angle=metal', '--window-size=1500,900'], defaultViewport: { width: 1500, height: 900, deviceScaleFactor: 1 } });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const results = {};
for (const sceneName of scenes) {
  const page = await browser.newPage();
  const t0 = Date.now();
  await page.goto(`http://127.0.0.1:${port}/?scene=${sceneName}&original`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.roomfit && window.roomfit.ready, { timeout: 180000 });
  const loadSeconds = (Date.now() - t0) / 1000;
  await wait(1500);
  const out = await page.evaluate(async (sceneName) => {
    const rf = window.roomfit;
    const bundle = await (await fetch(`scenes/${sceneName}/scene.json`)).json();
    const fps = async (background) => {
      rf.setBackground(background); rf.setView('3d', false);
      await new Promise((r) => setTimeout(r, 800));
      const start = performance.now(); let frames = 0;
      while (performance.now() - start < 3000) { { const t = rf.controls.target, dx = rf.camera.position.x - t.x, dz = rf.camera.position.z - t.z, c = Math.cos(0.01), s = Math.sin(0.01); rf.camera.position.x = t.x + c * dx - s * dz; rf.camera.position.z = t.z + s * dx + c * dz; } rf.controls.update(); rf.invalidate(); await new Promise((r) => requestAnimationFrame(r)); frames++; }
      return Math.round(frames / 3);
    };
    const stats = { pieces: bundle.objects.length, points: bundle.points.count, splats: bundle.splat ? bundle.splat.count : 0, photos: bundle.photo_count,
      sourceTriangles: bundle.objects.reduce((a, o) => a + (o.source_triangles || 0), 0), triangles: bundle.objects.reduce((a, o) => a + o.triangles, 0) };
    stats.fpsPoints = await fps('points');
    stats.fpsSplat = bundle.splat ? await fps('splat') : null;

    // Behaviour checks, through the same functions the mouse and keys call.
    const checks = [];
    const check = (name, ok, detail = '') => checks.push({ name, ok: !!ok, detail });
    const pieces = [...rf.objects.values()];
    const floorPiece = pieces.find((p) => p.group.position.y < 0.15 && !pieces.some((q) => q.support === p));
    // tape
    const taped = pieces.filter((p) => p.record.tape && p.record.tape.height_m);
    if (taped.length) check('heights shown against tape', true, taped.map((p) => `${p.id} ${(100 * (p.size.h - p.record.tape.height_m) / p.record.tape.height_m).toFixed(1)}%`).join(', '));
    // move, undo, redo
    rf.select(floorPiece.id);
    const before = floorPiece.group.position.clone();
    document.getElementById('i-x').value = (before.x + 0.4).toFixed(2); document.getElementById('i-x').dispatchEvent(new Event('change'));
    check('typing X moves the piece and changes nothing else', Math.abs(floorPiece.group.position.x - (before.x + 0.4)) < 0.006 && Math.abs(floorPiece.group.position.y - before.y) < 1e-9 && Math.abs(floorPiece.group.position.z - before.z) < 1e-9);
    rf.undo(); await new Promise((r) => setTimeout(r, 600));
    check('undo puts it back', floorPiece.group.position.distanceTo(before) < 1e-3);
    rf.redo(); await new Promise((r) => setTimeout(r, 600));
    check('redo moves it again', Math.abs(floorPiece.group.position.x - (before.x + 0.4)) < 0.006);
    rf.undo(); await new Promise((r) => setTimeout(r, 600));
    // things on a table move with the table
    const carrier = pieces.find((p) => pieces.some((q) => q.support === p));
    if (carrier) {
      const riders = pieces.filter((q) => q.support === carrier);
      const offsets = riders.map((q) => q.group.position.clone().sub(carrier.group.position));
      rf.select(carrier.id);
      const x0 = carrier.group.position.x;
      document.getElementById('i-x').value = (x0 + 0.5).toFixed(2); document.getElementById('i-x').dispatchEvent(new Event('change'));
      const kept = riders.every((q, i) => q.group.position.clone().sub(carrier.group.position).distanceTo(offsets[i]) < 1e-3);
      check('pieces on a table move with the table', kept, `${carrier.id} carries ${riders.map((q) => q.id).join(', ')}`);
      document.getElementById('i-yaw').value = String(Math.round((carrier.group.rotation.y * 180) / Math.PI) + 90); document.getElementById('i-yaw').dispatchEvent(new Event('change'));
      const turned = riders.every((q, i) => Math.abs(q.group.position.clone().sub(carrier.group.position).length() - offsets[i].length()) < 2e-3 && Math.abs(q.group.position.y - (carrier.group.position.y + offsets[i].y)) < 1e-3);
      check('and turn with it', turned);
      rf.undo(); rf.undo(); await new Promise((r) => setTimeout(r, 600));
    }
    // duplicate and remove, by key
    rf.select(floorPiece.id);
    const count0 = rf.snapshot().filter((e) => !e.deleted).length;
    document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'd', bubbles: true }));
    check('D duplicates the selected piece', rf.snapshot().filter((e) => !e.deleted).length === count0 + 1 && rf.selected && rf.selected.copy && rf.selected.size.h === floorPiece.size.h);
    document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Delete', bubbles: true }));
    check('Del removes it', rf.snapshot().filter((e) => !e.deleted).length === count0);
    // layout round trip in memory
    const snap = JSON.stringify(rf.snapshot());
    check('layout snapshot is stable', snap === JSON.stringify(rf.snapshot()));
    return { stats, checks };
  }, sceneName);
  out.stats.loadSeconds = +loadSeconds.toFixed(1);
  const dir = `../../scenes/${sceneName}`;
  out.stats.megabytes = Object.fromEntries(['points.bin', 'meshes.bin', 'splat.bin'].filter((f) => fs.existsSync(`${dir}/${f}`)).map((f) => [f, +(fs.statSync(`${dir}/${f}`).size / 1e6).toFixed(1)]));
  results[sceneName] = out;
  console.log(sceneName, JSON.stringify(out.stats));
  for (const c of out.checks) console.log(`  ${c.ok ? 'PASS' : 'FAIL'}  ${c.name}${c.detail ? '  ' + c.detail : ''}`);
  await page.close();
}
fs.writeFileSync(outJson, JSON.stringify(results, null, 1));
await browser.close();
