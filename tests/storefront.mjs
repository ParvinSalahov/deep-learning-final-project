// Run with node tests/storefront.mjs [origin]. Uses an isolated visitor session.
import assert from "node:assert/strict";
import { chromium } from "playwright-core";

const origin = process.argv[2] || "http://127.0.0.1:8790";
const browser = await chromium.launch({
  channel: process.env.BROWSER_CHANNEL || "msedge",
});
try {
  const page = await browser.newPage({ baseURL: origin });
  const failures = [];
  page.on("pageerror", (error) => failures.push(error.message));
  page.on("response", (r) => {
    if (r.status() >= 400) failures.push(r.status() + " " + r.url());
  });
  page.setDefaultTimeout(90000);
  await page.goto("/");
  await page.locator(".card a").first().click();
  await page.locator(".detail").waitFor();
  await page.locator(".card").first().waitFor();
  assert.equal(await page.locator(".card").count(), 4);
  await page.locator(".detail .save").click();
  await page.locator(".detail .save[aria-pressed=true]").waitFor();
  await page.goto("/for-you?tab=favorites");
  await page.locator(".card").first().waitFor();
  await page.getByText("Edit preferences").click();
  await page.getByRole("button", { name: "Minimal", exact: true }).click();
  await page.getByText("Save preferences").click();
  await page.locator(".profile p").filter({ hasText: "Minimal" }).waitFor();
  await page.goto("/for-you");
  await page.getByText("Based on your favorites").waitFor();
  assert.equal(await page.locator(".card").count(), 12);
  async function checkStats(title, model, purchases, favorites) {
    await page.getByRole("button", { name: "View stats" }).click();
    const dialog = page.getByRole("dialog", { name: title });
    await dialog.getByText(model, { exact: true }).waitFor();
    for (const [name, count] of [
      ["Recent purchases", purchases],
      ["Recent favorites", favorites],
    ]) {
      const group = dialog.locator("details").filter({ hasText: name });
      await group.getByText(name + " (" + count + ")").click();
      assert.equal(await group.locator("a").count(), count);
    }
    assert.ok(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth));
    await page.keyboard.press("Escape");
  }
  await page.goto("/lab");
  await page.getByText(/Preferences and favorites/).waitFor();
  await checkStats("My profile", "Preference encoder", 0, 1);
  await page
    .getByLabel("Shopper profile")
    .selectOption({ label: "Classic neutrals" });
  await page.getByText(/Purchase history/).waitFor();
  assert.equal(await page.locator(".compare li").count(), 36);
  await checkStats("Classic neutrals", "Shopper tower", 14, 4);
  await page.setViewportSize({ width: 390, height: 844 });
  await page
    .getByLabel("Shopper profile")
    .selectOption({ label: "Just browsing" });
  await checkStats("Just browsing", "Preference encoder", 0, 3);
  await page.getByLabel("Shopper profile").selectOption({ label: "Guest" });
  await page.getByText(/No shopper signals/).waitFor();
  await checkStats("Guest", "Trending products", 0, 0);
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await page.goto("/products/1001001");
  await page.locator(".detail").waitFor();
  assert.equal(
    await page.locator(".detail h1").innerText(),
    "Fitted Wool Blazer",
  );
  assert.deepEqual(failures, []);
  console.log(
    "Passed shop, details, similar, favorites, preferences and three Lab routes.",
  );
} finally {
  await browser.close();
}
