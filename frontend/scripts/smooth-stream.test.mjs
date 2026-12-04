import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const source = await readFile(new URL("../src/lib/smoothStream.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const { createSmoothTextStreamer } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`);

function installAnimationFrames() {
  let nextId = 0;
  const callbacks = new Map();
  globalThis.requestAnimationFrame = (callback) => {
    const id = ++nextId;
    callbacks.set(id, callback);
    return id;
  };
  globalThis.cancelAnimationFrame = (id) => callbacks.delete(id);

  return {
    frame(now) {
      const pending = [...callbacks.values()];
      callbacks.clear();
      for (const callback of pending) callback(now);
    },
    restore() {
      delete globalThis.requestAnimationFrame;
      delete globalThis.cancelAnimationFrame;
    },
  };
}

test("renders short, naturally arriving text on the next animation frame", () => {
  const frames = installAnimationFrames();
  try {
    const updates = [];
    const streamer = createSmoothTextStreamer({ onUpdate: (text) => updates.push(text) });
    streamer.push("Hi there!");
    assert.equal(streamer.getVisibleText(), "");
    frames.frame(16);
    assert.equal(streamer.getVisibleText(), "Hi there!");
    assert.equal(updates.length, 1);
  } finally {
    frames.restore();
  }
});

test("keeps up with slow provider chunks without adding a per-token timer", () => {
  const frames = installAnimationFrames();
  try {
    const streamer = createSmoothTextStreamer({ onUpdate: () => {} });
    streamer.push("A slow ");
    frames.frame(16);
    assert.equal(streamer.getVisibleText(), "A slow ");
    streamer.push("provider stream.");
    frames.frame(48);
    assert.equal(streamer.getVisibleText(), "A slow provider stream.");
  } finally {
    frames.restore();
  }
});

test("smooths a fast Markdown/code/table/citation burst without losing or duplicating text", async () => {
  const frames = installAnimationFrames();
  try {
    const updates = [];
    const sourceText = `# Result\n\nA cited claim [1].\n\n| A | B |\n| - | - |\n| 1 | 2 |\n\n\`\`\`ts\nconst answer = 42;\n\`\`\``;
    const longText = `${sourceText}\n\n${"A complete sentence with useful detail. ".repeat(90)}`;
    const streamer = createSmoothTextStreamer({ onUpdate: (text) => updates.push(text) });
    streamer.push(longText);

    frames.frame(16);
    assert.ok(streamer.getVisibleText().length > 0);
    assert.ok(streamer.getVisibleText().length < longText.length);
    for (let now = 48; now < 20_000 && streamer.getVisibleText() !== longText; now += 32) {
      frames.frame(now);
    }
    streamer.markStreamEnded();
    assert.equal(await streamer.waitUntilDrained(), longText);
    assert.equal(updates.at(-1), longText);
    assert.ok(updates.length > 5);
    assert.ok(updates.every((text, index) => index === 0 || text.startsWith(updates[index - 1])));
  } finally {
    frames.restore();
  }
});

test("flushes received partial text when stopped and resolves drain waiters", async () => {
  const frames = installAnimationFrames();
  try {
    const updates = [];
    const streamer = createSmoothTextStreamer({ onUpdate: (text) => updates.push(text) });
    streamer.push("Partial answer with a code fragment: `const x = 1;");
    const drained = streamer.waitUntilDrained();
    streamer.abort();
    const partial = "Partial answer with a code fragment: `const x = 1;";
    assert.equal(await drained, partial);
    assert.equal(streamer.getVisibleText(), partial);
    assert.equal(updates.at(-1), partial);
  } finally {
    frames.restore();
  }
});
