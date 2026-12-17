import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const src = await readFile(new URL("../src/lib/markdownResponse.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(src, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const mod = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`);

const { normalizeRenderedContent, stabilizeStreamingMarkdown } = mod;

test("normal Markdown passes through untouched once complete", () => {
  const md = "### Pydantic Overview\n\nUse `model_dump()`.\n\n```python\nfrom pydantic import BaseModel\n```";
  const out = normalizeRenderedContent(md, "markdown", false);
  assert.equal(out.format, "markdown");
  assert.equal(out.content, md);
});

test("explicit JSON does NOT parse incomplete JSON mid-stream and pretty-prints once complete", () => {
  const partial = '{"name": "Ragvion", "items": [';
  const streamingOut = normalizeRenderedContent(partial, "json", true);
  assert.equal(streamingOut.format, "json");
  assert.match(streamingOut.content, /^```json\n/);

  const complete = '{"name":"Ragvion","v":2}';
  const completedOut = normalizeRenderedContent(complete, "json", false);
  assert.equal(completedOut.format, "json");
  assert.match(completedOut.content, /```json\n\{\n\s+"name": "Ragvion"/);
});

test("unexpected internal JSON envelope or topic-keyed dict unwraps safely into Markdown when complete", () => {
  const envelope = JSON.stringify({
    content: "### Dependency Injection\n\nFastAPI uses `Depends()`.",
    format: "markdown",
    intent: "explanation",
  });
  const unwrapped = normalizeRenderedContent(envelope, "markdown", false);
  assert.equal(unwrapped.format, "markdown");
  assert.equal(unwrapped.content, "### Dependency Injection\n\nFastAPI uses `Depends()`.");

  const topicDict = JSON.stringify({
    pydantic_overview: "Validates inputs with Python type hints.",
    basic_example: "from pydantic import BaseModel\nclass User(BaseModel):\n    name: str\nprint(User(name='Ada').model_dump())",
  });
  const mdTopics = normalizeRenderedContent(topicDict, null, false);
  assert.equal(mdTopics.format, "markdown");
  assert.match(mdTopics.content, /### Pydantic Overview/);
  assert.match(mdTopics.content, /```python/);
});

test("malformed JSON does not crash renderer and streaming stabilizer closes unclosed fences cleanly", () => {
  const malformed = '{"broken": [1, 2';
  const badJson = normalizeRenderedContent(malformed, "json", false);
  assert.match(badJson.content, /broken/);

  const unclosedFence = "Here is an example:\n```python\nprint('hello')";
  const stabilized = stabilizeStreamingMarkdown(unclosedFence, true, "markdown");
  assert.match(stabilized, /\n```$/);
});
