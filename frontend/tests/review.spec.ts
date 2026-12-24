import { test, expect, type Page } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  let signed = false;
  await page.route("**/api/session", (route) => {
    if (route.request().method() === "POST") signed = true;
    return route.fulfill({ json: { signed } });
  });
});
async function signIn(page: Page) {
  await page.getByRole("button", { name: "Log in" }).click();
  await page.getByLabel("Username").fill("tester");
  await page.getByLabel("Password").fill("test password");
  await page.getByRole("button", { name: "Sign in" }).click();
}

// Two seconds of silence, so tests need no audio file.
function silence() {
  const audio = Buffer.alloc(44 + 480000);
  audio.write("RIFF");
  audio.writeUInt32LE(audio.length - 8, 4);
  audio.write("WAVEfmt ", 8);
  audio.writeUInt32LE(16, 16);
  audio.writeUInt16LE(1, 20);
  audio.writeUInt16LE(1, 22);
  audio.writeUInt32LE(8000, 24);
  audio.writeUInt32LE(16000, 28);
  audio.writeUInt16LE(2, 32);
  audio.writeUInt16LE(16, 34);
  audio.write("data", 36);
  audio.writeUInt32LE(480000, 40);
  return audio;
}
const upload = () => ({ name: "example.wav", mimeType: "audio/wav", buffer: silence() });

test("review, save and export a speaker turn", async ({ page }) => {
  const job = {
    id: "sample",
    name: "demo.wav",
    language: "am",
    status: "Ready",
    version: 0,
    turns: [{ start: 0, speaker: "Speaker 1", html: "<p>Hello</p>" }],
  };
  await page.route("**/jobs", (route) => route.fulfill({ json: [job] }));
  await page.route("**/jobs/sample", (route) => {
    if (route.request().method() === "PUT") {
      job.turns = route.request().postDataJSON().turns;
      job.version++;
    }
    return route.fulfill({ json: job });
  });
  const audio = silence();
  await page.route("**/jobs/sample/audio", (route) =>
    route.fulfill({
      contentType: "audio/wav",
      body: audio,
      headers: { "Access-Control-Allow-Origin": "*" },
    }),
  );
  await page.goto("/");
  await signIn(page);
  await page.getByText("demo.wav").click();
  await expect(page).toHaveURL(/\/t\/sample$/);
  await page.reload();
  await expect(page.getByRole("toolbar")).toBeVisible();
  await page.goBack();
  await expect(page.getByText(/Drop a recording/)).toBeVisible();
  await page.goForward();
  await expect(page.getByRole("toolbar")).toBeVisible();
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await page.getByText("Speaker 1").click();
  const field = page.getByLabel("Speaker name");
  await expect(field).toHaveValue("Speaker 1");
  await field.fill("  ");
  await expect(page.getByRole("button", { name: "Rename", exact: true })).toBeDisabled();
  await field.fill("Agent");
  await field.press("Enter");
  await expect(page.getByRole("dialog")).toBeHidden();
  const editor = page.locator(".tiptap");
  await expect(page.locator("details")).toHaveCount(0);
  await editor.fill("Reviewed");
  await expect.poll(() => job.turns[0]?.html).toContain("Reviewed");
  expect(job.turns[0]?.speaker).toBe("Agent");
  expect(job.turns[0]?.html).toContain("Reviewed");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Word" }).click();
  expect((await download).suggestedFilename()).toBe("demo.wav.docx");
  await expect(page.getByRole("toolbar").getByLabel("Bold")).toBeVisible();
  await expect(page.getByText("Saved", { exact: true })).toHaveCount(0);
  await page.getByLabel("Collapse sidebar").click();
  await expect(page.getByRole("toolbar")).toBeVisible();
  await expect(page.locator("nav")).toBeHidden();
  await page.getByRole("button", { name: "New transcription" }).click();
  await expect(page.getByText(/Drop a recording/)).toBeVisible();
  await page.reload();
  await page.getByLabel("Expand sidebar").click();
  await expect(page.locator("nav")).toBeVisible();
  await page.setViewportSize({ width: 375, height: 800 });
  await page.getByLabel("Open sidebar").click();
  await page.locator("aside").getByRole("button", { name: "demo.wav", exact: true }).click();
  await expect(page).toHaveURL(/\/t\/sample$/);
  await expect(page.getByRole("toolbar")).toBeVisible();
  await expect(page.locator("aside")).toBeHidden();
  expect(
    await page.evaluate(() => document.body.scrollWidth),
  ).toBeLessThanOrEqual(375);
});

test("direct links survive login", async ({ page }) => {
  await page.route("**/jobs", (route) => route.fulfill({ json: [] }));
  await page.route("**/jobs/linked", (route) =>
    route.fulfill({
      json: { id: "linked", name: "linked.wav", language: "am", status: "Ready", version: 0, turns: [{ speaker: "A", start: 0, html: "<p>Hi</p>" }] },
    }),
  );
  await page.goto("/t/linked");
  await signIn(page);
  await expect(page.getByRole("toolbar")).toBeVisible();
  await page.getByRole("button", { name: "New transcription" }).click();
  await expect(page).toHaveURL(/\/$/);
});
test("preview, submit and keep the player while the document loads", async ({
  page,
}) => {
  const job = {
    id: "fresh",
    name: "example.wav",
    language: "ar",
    status: "Queued",
    version: 0,
    cleaned: true,
  };
  await page.route("**/jobs", (route) =>
    route.fulfill({ json: route.request().method() === "POST" ? job : [] }),
  );
  let ready = false;
  await page.route("**/jobs/fresh", (route) =>
    route.fulfill({
      json: ready
        ? {
            ...job,
            status: "Ready",
            turns: [{ speaker: "Agent", start: 0, html: "<p>Done</p>" }],
          }
        : { ...job, status: "Transcribing" },
    }),
  );
  await page.goto("/");
  await signIn(page);
  await page.locator("input[type=file]").setInputFiles(upload());
  const preview = page.getByLabel("Preview recording");
  await preview.evaluate((a: HTMLAudioElement) => a.play());
  await page.getByLabel("Spoken language").selectOption("ar");
  await page.getByRole("button", { name: "Transcribe", exact: true }).click();
  await expect(page).toHaveURL(/t\/fresh$/);
  await expect(page.getByLabel("Pause", { exact: true })).toBeVisible();
  await expect(page.locator(".processing")).toContainText("Transcribing");
  await page.getByLabel("Pause", { exact: true }).click();
  await page.getByLabel("Speed").selectOption("1.5");
  ready = true;
  await expect(page.locator(".tiptap")).toHaveText("Done");
  await expect(page.getByLabel("Speed")).toHaveValue("1.5");
  await expect(page.locator(".processing")).toHaveCount(0);
});

test("language is optional and an uncertain call asks for it", async ({ page }) => {
  let job = {
    id: "auto", name: "example.wav", language: "auto", status: "Queued",
    version: 0, detected: false, turns: [] as object[],
  };
  let sent = "";
  await page.route("**/jobs", (route) => {
    if (route.request().method() !== "POST") return route.fulfill({ json: [] });
    sent = route.request().postDataBuffer()!.toString("latin1");
    return route.fulfill({ json: job });
  });
  await page.route("**/jobs/auto", (route) => route.fulfill({ json: job }));
  await page.route("**/jobs/auto/language", (route) => {
    job = { ...job, language: route.request().postDataJSON().language, status: "Queued" };
    return route.fulfill({ json: job });
  });
  await page.goto("/");
  await signIn(page);
  const button = page.getByRole("button", { name: "Transcribe", exact: true });
  await expect(button).toBeDisabled();
  await page.locator("input[type=file]").setInputFiles(upload());
  await expect(page.getByLabel("Spoken language")).toHaveValue("auto");
  job = { ...job, status: "Needs language" };
  await button.click();
  await page.getByLabel(/could not identify/).selectOption("om");
  expect(sent).toMatch(/name="language"\r\n\r\nauto\r\n/);
  await expect(page.locator(".processing")).toContainText("Queued");
  job = { ...job, status: "Ready", detected: true, turns: [{ speaker: "A", start: 0, html: "<p>Done</p>" }] };
  await expect(page.getByText("Detected language: Afaan Oromo")).toBeVisible();
});

test("rename and delete a recording", async ({ page }) => {
  let jobs = [{ id: "one", name: "first.wav" }].map((j) => ({ ...j, language: "am", status: "Ready", version: 0 }));
  await page.route("**/jobs", (route) => route.fulfill({ json: jobs }));
  await page.route("**/jobs/one", (route) => {
    if (route.request().method() === "DELETE") {
      jobs = [];
      return route.fulfill({ status: 204 });
    }
    jobs = jobs.map((j) => ({ ...j, name: route.request().postDataJSON().name as string }));
    return route.fulfill({ json: {} });
  });
  await page.goto("/");
  await signIn(page);
  await page.getByRole("button", { name: "first.wav", exact: true }).hover();
  await page.getByRole("button", { name: "Rename first.wav" }).click();
  await page.getByLabel("Title").fill("second.wav");
  await page.getByRole("button", { name: "Save" }).click();
  await page.getByRole("button", { name: "second.wav", exact: true }).hover();
  await page.getByRole("button", { name: "Delete second.wav" }).click();
  await page.getByRole("button", { name: "Delete", exact: true }).click();
  await expect(page.locator("nav")).not.toContainText("second.wav");
});
