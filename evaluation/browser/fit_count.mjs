import puppeteer from 'puppeteer-core';
const browser = await puppeteer.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: 'new', args: ['--enable-webgl', '--ignore-gpu-blocklist', '--use-angle=metal'], defaultViewport: { width: 1180, height: 740 } });
const page = await browser.newPage();
await page.goto('http://127.0.0.1:8791/?scene=meeting_room&original', { waitUntil: 'load' });
await page.waitForFunction(() => window.roomfit && window.roomfit.ready, { timeout: 180000 });
for (const step of [0.05, 0.1]) {
const out = await page.evaluate(async (step) => {
  const rf = window.roomfit;
  const record = await rf.loadAddedRecord({ scene: 'pennovation_floor', name: 'sofa_010' });
  rf.startPlacing(record);
  const piece = rf.placing.piece, occ = rf.occupancy;
  let tested = 0, onFloor = 0, roomOk = 0, fits = 0;
  for (let x = occ.x0; x < occ.x0 + occ.nx * 0.05; x += step) for (let z = occ.z0; z < occ.z0 + occ.nz * 0.05; z += step) for (const yaw of [0, Math.PI / 2]) {
    piece.group.position.set(x, 0, z); piece.group.rotation.y = yaw; tested++;
    if (rf.floorShare(piece) < 0.6) continue; onFloor++;
    if (rf.roomCheck(piece).hits >= rf.ROOM_HITS) continue; roomOk++;
    if (rf.overlapsOf(piece).length) continue; fits++;
  }
  rf.cancelPlacing();
  return { step, tested, onFloor, roomOk, fits };
}, step);
console.log(JSON.stringify(out));
}
await browser.close();
