import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

const src = await readFile(new URL("../src/lib/markdownResponse.ts", import.meta.url), "utf8");
const compiled = ts.transpileModule(src, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText;
const mod = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString("base64")}`);

const {
  classifyResponseContent,
  deriveEditorTitle,
  extractEmailDraft,
  isEditorEligible,
  looksLikeEmailOrLetter,
  normalizeRenderedContent,
  sanitizeInternalStatusTokens,
  stabilizeStreamingMarkdown,
  unwrapAccidentalProseCodeFences,
} = mod;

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

test("email drafts unwrap out of accidental code fences and separate intro/subject/body/outro", () => {
  const fenced = [
    "Here is a draft email:",
    "",
    "```text",
    "Subject: Application for Entry-Level AI Engineer Position",
    "",
    "Dear Hiring Manager,",
    "",
    "I hope you are doing well. I recently graduated with a B.Tech in Computer Science.",
    "",
    "Warm regards,",
    "Kaushal Kumar",
    "```",
    "",
    "---",
    "Let me know if you want to adjust the tone.",
  ].join("\n");

  const unwrapped = unwrapAccidentalProseCodeFences(fenced);
  assert.ok(!unwrapped.includes("```"), "Email code fence should be unwrapped");

  const draft = extractEmailDraft(fenced);
  assert.ok(draft !== null);
  assert.equal(draft.subject, "Application for Entry-Level AI Engineer Position");
  assert.equal(draft.intro, "Here is a draft email:");
  assert.match(draft.body, /Dear Hiring Manager,/);
  assert.match(draft.body, /Warm regards,\nKaushal Kumar/);
  assert.match(draft.outro, /adjust the tone/);
  assert.equal(classifyResponseContent(fenced, "markdown"), "email_draft");
  assert.equal(isEditorEligible(fenced, "email_draft"), true);
  assert.equal(deriveEditorTitle(fenced, "email_draft"), "Application for Entry-Level AI Engineer Position");
});

test("normal text with email addresses and actual Python code are classified accurately", () => {
  const lookup = "I found the IBM HR email: swati.sharma11@ibm.com (Page 1, Row 3). Visit https://ibm.com/careers.";
  assert.equal(looksLikeEmailOrLetter(lookup), false);
  assert.equal(classifyResponseContent(lookup, "markdown"), "conversational");
  assert.equal(isEditorEligible(lookup, "conversational"), false);

  const code = "```python\ndef check_email(addr: str) -> bool:\n    return '@' in addr\n```";
  assert.equal(looksLikeEmailOrLetter(code), false);
  assert.equal(unwrapAccidentalProseCodeFences(code), code);
  assert.equal(classifyResponseContent(code, "markdown"), "code");
  assert.equal(isEditorEligible(code, "code"), false);

  const indentedEmail = [
    "    Subject: Hello IBM Recruiting",
    "    ",
    "    Dear Hiring Team,",
    "    ",
    "    I am excited to apply for AI Engineer roles.",
    "    ",
    "    Best regards,",
    "    Kaushal",
  ].join("\n");
  assert.ok(!unwrapAccidentalProseCodeFences(indentedEmail).startsWith("    Subject:"));
});

test("ragvion-prose CSS enforces safe text wrapping without breaking code blocks", async () => {
  const css = await readFile(new URL("../src/app/globals.css", import.meta.url), "utf8");
  assert.match(css, /\.ragvion-prose\s*\{[^}]*overflow-wrap:\s*anywhere/s);
  assert.match(css, /\.ragvion-prose\s*\{[^}]*min-width:\s*0/s);
  assert.match(css, /\.ragvion-prose\s+pre\s+code\s*\{/);
});

test("sanitizeInternalStatusTokens hides raw INSUFFICIENT_EVIDENCE from user prose while preserving code blocks", () => {
  const raw = "INSUFFICIENT_EVIDENCE: The checked documents did not cover this topic.";
  assert.equal(
    sanitizeInternalStatusTokens(raw),
    "The checked documents did not cover this topic."
  );
  const norm = normalizeRenderedContent("INSUFFICIENT_EVIDENCE", "markdown", false);
  assert.ok(!norm.content.includes("INSUFFICIENT_EVIDENCE"));
  assert.match(norm.content, /couldn't retrieve all the requested entries/i);

  const codeBlock = "```python\nstatus = 'INSUFFICIENT_EVIDENCE'\n```";
  assert.equal(sanitizeInternalStatusTokens(codeBlock), codeBlock);
});

test("email draft extraction preserves To, Subject, spaced paragraphs, and multi-line signature", () => {
  const email = [
    "To: swati.sharma11@ibm.com",
    "Subject: Application for Entry-Level AI Engineer Position",
    "",
    "Dear Hiring Team,",
    "",
    "I am applying for the AI Engineer role at IBM. I built Ragvion and Nexarion.",
    "",
    "Best regards,",
    "Kaushal Kumar",
    "Ranchi, Jharkhand",
    "Phone: +91-6203077667",
    "Email: kaushalkr.585@gmail.com",
  ].join("\n");

  const parsed = extractEmailDraft(email);
  assert.ok(parsed !== null);
  assert.equal(parsed.to, "swati.sharma11@ibm.com");
  assert.equal(parsed.subject, "Application for Entry-Level AI Engineer Position");
  assert.match(parsed.body, /Best regards,\nKaushal Kumar\nRanchi, Jharkhand\nPhone: \+91-6203077667\nEmail: kaushalkr\.585@gmail\.com/);
  assert.match(parsed.fullEmailText, /^To: swati\.sharma11@ibm\.com\nSubject: Application for Entry-Level AI Engineer Position\n\n/);
});
