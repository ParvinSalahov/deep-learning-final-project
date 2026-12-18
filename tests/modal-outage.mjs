// Point local Wrangler's MODAL_URL at http://127.0.0.1:8146 before running.
import { chromium } from "playwright-core";
import { createServer } from "node:http";
import assert from "node:assert/strict";
import { once } from "node:events";

const origin = process.argv[2] || "http://127.0.0.1:8794";
assert.equal(new URL(origin).hostname, "127.0.0.1");
const calls = new Set();
const unavailable = createServer((req, res) => {
  calls.add(req.url.split("?")[0]);
  req.resume();
  res.writeHead(503).end("Offline");
});
unavailable.listen(8146, "127.0.0.1");
await once(unavailable, "listening");
let browser;
try {
  browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || "msedge",
  });
  const page = await browser.newPage({ baseURL: origin });
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const catalog = await (await page.request.get("/api/catalog")).json();
  const popular = catalog
    .sort((a, b) => a.trending_rank - b.trending_rank)
    .slice(0, 12)
    .map((p) => "/products?id=" + p.id);

  await page.goto("/");
  await page.locator(".card a").first().click();
  await page.getByText("Recommendation service unavailable").waitFor();
  const detail = new URL(page.url()).searchParams.get("id");
  await page.locator(".detail .save").click();
  await page.locator(".detail .save[aria-pressed=true]").waitFor();
  await page.goto("/for-you");
  await page
    .getByText("Personalization unavailable. Showing popular pieces.")
    .waitFor();
  assert.deepEqual(
    await page
      .locator(".card a")
      .evaluateAll((links) => links.map((link) => link.getAttribute("href"))),
    popular,
  );
  await page.goto("/for-you?tab=favorites");
  await page.locator(".card a").first().waitFor();
  assert.equal(
    await page.locator(".card a").first().getAttribute("href"),
    "/products?id=" + detail,
  );
  await page.goto("/lab");
  await page.getByText("Recommendation service unavailable").waitFor();
  assert.equal(await page.locator(".compare li").count(), 0);
  assert.ok(
    await page.getByRole("button", { name: "View stats" }).isDisabled(),
  );
  assert.deepEqual(
    calls,
    new Set(["/similar/" + detail, "/recommend", "/compare"]),
  );
  assert.deepEqual(errors, []);
  console.log(
    "Verified catalog, details, persisted favorites, trending fallback and Lab during HTTP 503.",
  );
} finally {
  await browser?.close();
  unavailable.close();
}
