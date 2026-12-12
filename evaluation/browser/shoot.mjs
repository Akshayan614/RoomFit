// Usage: node shoot.mjs <port> <scene> <outPrefix> [photoViewIndex ...]
import puppeteer from 'puppeteer-core';
const [port, sceneName, prefix, ...photoViews] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new',
  args: ['--enable-webgl', '--ignore-gpu-blocklist', '--use-angle=metal', '--window-size=1500,900'],
  defaultViewport: { width: 1500, height: 900, deviceScaleFactor: 1 },
});
const page = await browser.newPage();
const problems = [];
page.on('console', (m) => { if (['error', 'warning'].includes(m.type())) problems.push(`${m.type()}: ${m.text()}`); });
page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
await page.goto(`http://127.0.0.1:${port}/?scene=${sceneName}&original`, { waitUntil: 'load' });
await page.waitForFunction(() => window.roomfit && window.roomfit.ready, { timeout: 120000 });
const settle = async () => {
  // Let the camera tween finish, then wait until the splat order matches the view and a frame was drawn.
  await new Promise((r) => setTimeout(r, 1200));
  await page.evaluate(async () => {
    const rf = window.roomfit;
    for (let i = 0; i < 60; i++) {
      rf.invalidate();
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      if (!rf.splat || (!rf.splat.busy && rf.splat.sorts > 0 && rf.splat.wantedRow.distanceToSquared(rf.splat.sortedRow) < 1e-6)) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    rf.invalidate();
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  });
};
const shot = async (name) => { await settle(); const el = await page.$('#viewport'); await el.screenshot({ path: `${prefix}_${name}.png` }); };
const info = await page.evaluate(() => ({ splat: window.roomfit.splat ? window.roomfit.splat.count : 0, pieces: window.roomfit.objects.size, gl: (() => { const c = document.createElement('canvas').getContext('webgl2'); const e = c && c.getExtension('WEBGL_debug_renderer_info'); return c ? (e ? c.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'webgl2') : 'no webgl2'; })() }));
console.log(JSON.stringify(info));
for (const background of info.splat ? ['splat', 'points'] : ['points']) {
  await page.evaluate((b) => window.roomfit.setBackground(b), background);
  await page.evaluate(() => window.roomfit.setView('3d', false));
  await shot(`3d_${background}`);
  await page.evaluate(() => window.roomfit.setView('top', false));
  await shot(`top_${background}`);
  for (const view of photoViews) {
    await page.evaluate(async (v) => {
      const rf = window.roomfit;
      const bundle = await (await fetch(`scenes/${new URLSearchParams(location.search).get('scene')}/scene.json`)).json();
      const cam = bundle.cameras[v];
      rf.camera.position.set(...cam.position);
      rf.controls.target.set(cam.position[0] + cam.forward[0] * 1.5, cam.position[1] + cam.forward[1] * 1.5, cam.position[2] + cam.forward[2] * 1.5);
      rf.camera.fov = Math.min(cam.fov_y || 60, 75); rf.camera.updateProjectionMatrix(); rf.controls.update();
    }, Number(view));
    await shot(`photo${view}_${background}`);
  }
}
const timing = await page.evaluate(async () => {
  const rf = window.roomfit; if (!rf.splat) return null;
  rf.setBackground('splat'); rf.setView('3d', false);
  const t0 = performance.now(); let frames = 0;
  while (performance.now() - t0 < 2000) { rf.controls.rotateLeft ? 0 : 0; rf.camera.position.x += 0.002; rf.controls.update(); rf.invalidate(); await new Promise((r) => requestAnimationFrame(r)); frames++; }
  return { fps: Math.round(frames / 2), sorts: rf.splat.sorts };
});
console.log('timing', JSON.stringify(timing));
console.log(problems.length ? 'PROBLEMS:\n' + problems.slice(0, 12).join('\n') : 'no console errors');
await browser.close();
