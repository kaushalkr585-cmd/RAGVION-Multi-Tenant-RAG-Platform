import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "..");

test("PromptCapsule replaces separate import buttons with unified Plus attachment menu", () => {
  const src = fs.readFileSync(path.join(root, "src/components/PromptCapsule.tsx"), "utf8");
  const askSrc = fs.readFileSync(path.join(root, "src/components/UnifiedAskView.tsx"), "utf8");
  const homeSrc = fs.readFileSync(path.join(root, "src/app/RagvionHomeClient.tsx"), "utf8");
  const vaultSrc = fs.readFileSync(path.join(root, "src/components/VaultView.tsx"), "utf8");

  // Single circular Plus trigger with ARIA menu attributes and keyboard support
  assert.match(src, /aria-haspopup="menu"/);
  assert.match(src, /role="menu"/);
  assert.match(src, /role="menuitem"/);
  assert.match(src, /e\.key === "Escape"/);
  assert.match(src, /e\.key === "ArrowDown"/);
  assert.match(src, /e\.key === "ArrowUp"/);

  // All 4 options present with exact labels and existing workflow handlers
  assert.match(src, /label:\s*"Attach files"/);
  assert.match(src, /label:\s*"Google Drive"/);
  assert.match(src, /label:\s*"GitHub"/);
  assert.match(src, /label:\s*"Web crawler"/);
  assert.match(src, /fileInputRef\.current\?\.click\(\)/);
  assert.match(src, /onOpenGoogleDrive\(\)/);
  assert.match(src, /onOpenGitHub/);
  assert.match(src, /onOpenWebCrawler/);

  // Smart viewport placement & mobile safe width
  assert.match(src, /getBoundingClientRect\(\)/);
  assert.match(src, /max-w-\[calc\(100vw-2rem\)\]/);
  assert.match(src, /z-50/);

  // Handlers wired cleanly through UnifiedAskView -> RagvionHomeClient -> VaultView anchors
  assert.match(askSrc, /onOpenWebCrawler/);
  assert.match(homeSrc, /handleOpenGoogleDriveTab/);
  assert.match(homeSrc, /handleOpenWebCrawlerTab/);
  assert.equal((vaultSrc.match(/id="google-drive-connector"/g) || []).length, 1);
  assert.equal((vaultSrc.match(/id="github-connector"/g) || []).length, 1);

  // Tune panel closes on outside click/touch and Escape while keeping triggers & panel interactive
  assert.match(src, /tunePanelRef\.current\?\.contains\(target\)/);
  assert.match(src, /tuneTriggerRef\.current\?\.contains\(target\)/);
  assert.match(src, /tuneSummaryTriggerRef\.current\?\.contains\(target\)/);
  assert.match(src, /setShowTune\(false\)/);
});
