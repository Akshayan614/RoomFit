// Fit-check evaluation: node fit_eval.mjs <port> <outJson> <scene...>
//   T3 originals: every piece where it was captured must fit.
//   T1 free floor: a chair-sized piece under each photo position (someone stood there) must fit.
//   T2 walls: the same piece centred on wall-like room cells far from any piece must not fit.
import puppeteer from 'puppeteer-core';
import fs from 'fs';
const [port, outJson, ...scenes] = process.argv.slice(2);
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--enable-webgl', '--ignore-gpu-blocklist', '--use-angle=metal', '--window-size=1500,900'], defaultViewport: { width: 1500, height: 900, deviceScaleFactor: 1 } });
const results = {};
for (const sceneName of scenes) {
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${port}/?scene=${sceneName}`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.roomfit && window.roomfit.ready, { timeout: 180000 });
  results[sceneName] = await page.evaluate(async (sceneName) => {
    const rf = window.roomfit;
    const bundle = await (await fetch(`scenes/${sceneName}/scene.json`)).json();
    const occ = rf.occupancy, CELL = 0.05, BANDS = 8, SOLID = 3;
    const originals = [...rf.objects.values()].filter((p) => !p.copy);
    const fake = (record, x, y, z, yaw) => ({ record, size: { w: record.size[0], h: record.size[1], d: record.size[2] }, group: { position: { x, y, z }, rotation: { y: yaw } } });
    const limits = [1, 3, 6, 10, 15, 25];
    const rate = (hits) => Object.fromEntries(limits.map((l) => [l, hits.filter((h) => h >= l).length]));
    // T3
    const t3 = { box: [], surface: [] };
    for (const p of originals) { const f = fake(p.record, ...p.record.position, p.record.yaw); t3.box.push(rf.roomCheck(f, 'box').hits); t3.surface.push(rf.roomCheck(f, 'surface').hits); }
    // the test piece: the scene's chair nearest the median chair size (or the median piece)
    const chairs = originals.filter((p) => /chair|stool/.test(p.kind) && p.record.position[1] < 0.15);
    const pool = chairs.length ? chairs : originals;
    const sorted = pool.slice().sort((a, b) => a.size.w * a.size.d - b.size.w * b.size.d);
    const probe = sorted[Math.floor(sorted.length / 2)].record;
    const yaws = [0, Math.PI / 4, Math.PI / 2, (3 * Math.PI) / 4];
    // T1
    const t1 = { box: [], surface: [], n: 0 };
    for (const cam of bundle.cameras) for (const yaw of yaws) { const f = fake(probe, cam.position[0], 0, cam.position[2], yaw); t1.box.push(rf.roomCheck(f, 'box').hits); t1.surface.push(rf.roomCheck(f, 'surface').hits); }
    // T2: wall-like columns (at least 4 of the 6 bands between 0.4 and 1.9 m solid in the raw grid), over 0.75 m from every piece
    const walls = [];
    let seed = 12345; const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
    for (let tries = 0; tries < 400000 && walls.length < 300; tries++) {
      const ix = Math.floor(rand() * occ.nx), iz = Math.floor(rand() * occ.nz), at = (iz * occ.nx + ix) * BANDS;
      let solid = 0; for (let band = 1; band <= 6; band++) if (occ.raw[at + band] >= SOLID) solid++;
      if (solid < 4) continue;
      const x = occ.x0 + (ix + 0.5) * CELL, z = occ.z0 + (iz + 0.5) * CELL;
      if (originals.some((p) => Math.hypot(p.record.position[0] - x, p.record.position[2] - z) < 0.75 + Math.hypot(p.size.w, p.size.d) / 2)) continue;
      walls.push([x, z]);
    }
    const t2 = { box: [], surface: [] };
    for (const [x, z] of walls) for (const yaw of yaws) { const f = fake(probe, x, 0, z, yaw); t2.box.push(rf.roomCheck(f, 'box').hits); t2.surface.push(rf.roomCheck(f, 'surface').hits); }
    const cleared = (() => { let a = 0, b = 0; for (let i = 0; i < occ.raw.length; i++) { if (occ.raw[i] >= SOLID) { a++; if (occ.counts[i] < SOLID) b++; } } return { solid: a, cleared: b }; })();
    const offFloor = originals.filter((p) => p.record.position[1] < 0.15 && rf.floorShare(fake(p.record, ...p.record.position, p.record.yaw)) < 0.6).map((p) => p.id);
    return {
      offFloor, pieces: originals.length, cameras: bundle.cameras.length, probe: { name: probe.name, size: probe.size, voxels: rf.pieceVoxels(probe).length / 3 }, wallSamples: walls.length, cleared,
      originals: { n: t3.box.length, box: rate(t3.box), surface: rate(t3.surface) },
      freeFloor: { n: t1.box.length, box: rate(t1.box), surface: rate(t1.surface) },
      walls: { n: t2.box.length, box: rate(t2.box), surface: rate(t2.surface) },
    };
  }, sceneName);
  console.log(sceneName, JSON.stringify(results[sceneName]));
  await page.close();
}
fs.writeFileSync(outJson, JSON.stringify(results, null, 1));
await browser.close();
