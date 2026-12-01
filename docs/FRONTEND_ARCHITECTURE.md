# Ragvion Frontend Architecture (Next.js 14 App Router — Milestone 9)

## Overview
Milestone 9 delivers the responsive **Next.js 14 App Router** web application for **Ragvion**, crafted in a **Sunlit Editorial Minimalism** design language across both Computer (`>= 1024px`) and Mobile (`< 640px`) viewports.

---

## Visual Aesthetic & Dynamic File Stack

1. **Typography Pairing (`next/font/google`)**:
   - **Display Serif**: `Newsreader` (regular, medium, italic) for architectural technical-editorial headlines (*"Complexity turned into Simplicity"*).
   - **UI & Reading Sans**: `Inter` (400–700) for crisp navigation, prompt placeholder, workspace threads, and settings controls.
   - **Technical Monospace**: `JetBrains Mono` for trace IDs, latency metrics, scores, and USD cost telemetry.
2. **Sunlit Alabaster Canvas**:
   - Warm alabaster paper background (`#F4F4F2`) layered with organic sunlit window/foliage shadow gradients and tactile floating paper cards (`#FCFCFB`).
3. **Dynamic Fanned Document Stack** ([FannedDocumentCards.tsx](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/frontend/src/components/FannedDocumentCards.tsx)):
   - Renders up to 3 tilted miniature paper sheets peeking behind the top-left of the floating prompt capsule.
   - **Real-time Dynamic Filenames**: Automatically reflects whichever files are currently selected, uploaded locally, or imported from Google Drive (never hardcoded to a static image).

---

## Screens & Responsive Behavior

| View | Computer (`>= 1024px`) | Mobile (`< 640px`) | Component |
| :--- | :--- | :--- | :--- |
| **Ask Hero** | Centered 64px serif headline + floating prompt capsule + starter chips | Full-width prompt dock with 44x44px touch targets + hamburger drawer | [page.tsx](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/frontend/src/app/page.tsx), [PromptCapsule.tsx](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/frontend/src/components/PromptCapsule.tsx) |
| **Workspace** | 3-column grid: `Sessions & Context \| Chat Thread \| Source Inspector & LangGraph DAG` | Single-column thread + slide-up Citation Bottom Sheet | [WorkspaceView.tsx](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/frontend/src/components/WorkspaceView.tsx) |
| **Knowledge Vault** | Toggleable context cards + Local Chunker Uploader + Google Drive Manual Import | Single-column vertical stack with strategy pills | [VaultView.tsx](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/frontend/src/components/VaultView.tsx) |
| **Eval & Traces** | 4 KPI cards + Langfuse Waterfall + A/B Experiment Matrix + RAGAS Benchmark table | 2x2 KPI grid + stacked analytics cards + horizontal-scroll table | [TelemetryView.tsx](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/frontend/src/components/TelemetryView.tsx) |

---

## Verification
- TypeScript validation (`tsc --noEmit`): **0 errors**.
- Production build (`next build`): **Compiled & statically optimized cleanly (`First Load JS: 103 kB`)**.
