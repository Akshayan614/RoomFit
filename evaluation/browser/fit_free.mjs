// Under each photo position the floor is free (someone stood there holding the phone). How often does the room grid say otherwise?
import puppeteer from 'puppeteer-core';
const [port, ...scenes] = process.argv.slice(2);
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--enable-webgl', '--ignore-gpu-blocklist', '--use-angle=metal', '--window-size=1500,900'], defaultViewport: { width: 1500, height: 900, deviceScaleFactor: 1 } });
for (const sceneName of scenes) {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${port}/?scene=${sceneName}`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.roomfit && window.roomfit.ready, { timeout: 180000 });
  const out = await page.evaluate(async (sceneName) => {
    const rf = window.roomfit, occ = rf.occupancy, CELL = 0.05, BANDS = 8, SOLID = 3;
    const bundle = await (await fetch(`scenes/${sceneName}/scene.json`)).json();
    const nearest = (grid, x, z, topBand) => {
      let best = Infinity; const R = 12;
      const cx = Math.floor((x - occ.x0) / CELL), cz = Math.floor((z - occ.z0) / CELL);
      for (let dz = -R; dz <= R; dz++) for (let dx = -R; dx <= R; dx++) {
        const ix = cx + dx, iz = cz + dz; if (ix < 0 || iz < 0 || ix >= occ.nx || iz >= occ.nz) continue;
        const at = (iz * occ.nx + ix) * BANDS; let solid = false;
        for (let b = 0; b <= topBand; b++) if (grid[at + b] >= SOLID) { solid = true; break; }
        if (solid) best = Math.min(best, Math.hypot(occ.x0 + (ix + 0.5) * CELL - x, occ.z0 + (iz + 0.5) * CELL - z));
      }
      return best;
    };
    const rows = bundle.cameras.map((cam) => { const top = Math.min(BANDS - 1, Math.floor((cam.position[1] - 0.25 - 0.15) / 0.25)); return { h: cam.position[1], raw: nearest(occ.raw, cam.position[0], cam.position[2], top), cleared: nearest(occ.counts, cam.position[0], cam.position[2], top) }; });
    const share = (key, r) => rows.filter((row) => row[key] < r).length;
    return { n: rows.length, camHeight: [Math.min(...rows.map((r) => r.h)), Math.max(...rows.map((r) => r.h))], raw: { '0.10': share('raw', 0.10), '0.15': share('raw', 0.15), '0.25': share('raw', 0.25) }, cleared: { '0.10': share('cleared', 0.10), '0.15': share('cleared', 0.15), '0.25': share('cleared', 0.25) } };
  }, sceneName);
  console.log(sceneName, JSON.stringify(out));
  await page.close();
}
await browser.close();
