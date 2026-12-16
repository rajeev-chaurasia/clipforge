// Captures the README screenshots from the console running on localhost.
//   CLIPFORGE_RUN=var/run-full uv run uvicorn clipforge.api:app --port 8000, npm run dev, then:
//   node screenshots.mjs
import { chromium } from "playwright";

const BASE = process.env.BASE ?? "http://localhost:5173";
const OUT = "../docs/screenshots";
const browser = await chromium.launch();
const page = await (
  await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 })
).newPage();

async function shot(name) {
  await page.waitForLoadState("networkidle");
  await page.waitForTimeout(800);
  await page.screenshot({ path: `${OUT}/${name}.png` });
  console.log(`${name}.png`);
}

await page.goto(`${BASE}/?view=overview`);
await page.getByText("Candidate clips", { exact: true }).waitFor();
await shot("dataset");

await page.goto(`${BASE}/?view=clips`);
await page.getByRole("button", { name: "Kept", exact: true }).click();
await page.getByText("Show more").waitFor();
await page.waitForTimeout(1200);
await shot("clips");

// A kept clip whose duplicate group has several members, opened in the drawer.
const dup = await (await fetch(`${BASE}/api/clips?decision=duplicate&limit=200`)).json();
const counts = {};
for (const c of dup.clips) counts[c.duplicate_of] = (counts[c.duplicate_of] ?? 0) + 1;
const target = Object.entries(counts).sort((a, b) => b[1] - a[1]).find(([, n]) => n >= 2 && n <= 5)[0];
await page.goto(`${BASE}/?view=clips&clip=${target}`);
await page.getByText("Same footage").waitFor();
await page.locator("video").first().evaluate((v) => { v.pause(); v.currentTime = 1; });
await shot("duplicates");

await page.goto(`${BASE}/?view=clips`);
await page.getByRole("button", { name: "Low information", exact: true }).click();
await page.waitForTimeout(1200);
await shot("low-information");

await page.goto(`${BASE}/?view=review`);
await page.getByText("Which of these show the same footage?").waitFor();
await page.locator("video").first().evaluate((v) => { v.pause(); v.currentTime = 1; });
await shot("review");

await browser.close();
