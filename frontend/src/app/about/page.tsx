import type { Metadata } from "next";
import Link from "next/link";
import { RagvionLogo } from "@/components/shared/RagvionLogo";

export const metadata: Metadata = {
  title: "About Ragvion | AI answers grounded in your documents",
  description:
    "Ragvion is an AI assistant for asking questions across your documents, with source references and Google Drive import.",
};

export default function AboutPage() {
  return (
    <main className="min-h-[100dvh] bg-alabaster text-ink px-5 py-8 sm:px-8 sm:py-12">
      <div className="mx-auto w-full max-w-5xl">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--border-subtle)] pb-5">
          <Link href="/" aria-label="Open Ragvion" className="inline-flex items-center hover:opacity-80 transition-opacity">
            <RagvionLogo showWordmark />
          </Link>
          <nav aria-label="About Ragvion" className="flex flex-wrap items-center gap-5 text-sm text-secondary">
            <Link href="/privacy" className="hover:text-ink underline underline-offset-4">Privacy Policy</Link>
            <Link href="/terms" className="hover:text-ink underline underline-offset-4">Terms of Service</Link>
            <a href="mailto:kaushalkr.585@gmail.com" className="hover:text-ink underline underline-offset-4">Contact</a>
          </nav>
        </header>

        <section className="grid gap-10 py-16 sm:py-24 md:grid-cols-[1.15fr_0.85fr] md:items-end">
          <div>
            <p className="mb-4 text-xs font-medium uppercase tracking-[0.18em] text-muted">Your AI document workspace</p>
            <h1 className="max-w-2xl font-serif text-5xl leading-[1.04] tracking-tight text-ink sm:text-7xl">
              Ragvion
              <span className="mt-2 block text-secondary">Answers connected to your sources.</span>
            </h1>
            <p className="mt-6 max-w-xl text-base leading-7 text-secondary sm:text-lg">
              Ragvion helps you ask questions about documents, find supporting passages, and follow the evidence with source references and retrieval traces. You can also use it for general AI chat when a question does not depend on your files.
            </p>
            <Link
              href="/"
              className="mt-8 inline-flex min-h-11 items-center justify-center rounded-xl bg-obsidian px-5 text-sm font-medium text-alabaster transition hover:opacity-85"
            >
              Open Ragvion
            </Link>
          </div>

          <aside className="rounded-2xl border border-[var(--border-subtle)] bg-paper p-6 sm:p-7">
            <h2 className="font-serif text-2xl text-ink">What you can do</h2>
            <ul className="mt-5 space-y-3 text-sm leading-6 text-secondary">
              <li>Ask questions across uploaded PDFs, Word documents, spreadsheets, CSV, text, and Markdown files.</li>
              <li>Connect Google Drive, browse your files, and import documents you choose.</li>
              <li>Review document sources and retrieval details alongside answers.</li>
              <li>Use general AI chat for questions that do not need document context.</li>
            </ul>
          </aside>
        </section>

        <section className="grid gap-5 border-t border-[var(--border-subtle)] py-9 sm:grid-cols-2">
          <div>
            <h2 className="font-serif text-xl text-ink">Google Drive access</h2>
            <p className="mt-2 text-sm leading-6 text-secondary">
              Connecting Drive allows Ragvion to browse and read files to support document selection and synchronization. You choose which documents to import. Ragvion does not edit or delete files in Drive. Imported copies are stored in your Ragvion workspace; see the <Link href="/privacy" className="text-ink underline underline-offset-4">Privacy Policy</Link> for details.
            </p>
          </div>
          <div>
            <h2 className="font-serif text-xl text-ink">Get started</h2>
            <p className="mt-2 text-sm leading-6 text-secondary">
              Open Ragvion to start a chat, upload a document, or connect Google Drive. You can explore the public app interface before signing in; an account is needed for persistent workspaces and Drive synchronization.
            </p>
          </div>
        </section>

        <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-subtle)] py-5 text-sm text-secondary">
          <span>Ragvion · AI chat and document search</span>
          <div className="flex gap-5">
            <Link href="/privacy" className="hover:text-ink underline underline-offset-4">Privacy</Link>
            <Link href="/terms" className="hover:text-ink underline underline-offset-4">Terms</Link>
          </div>
        </footer>
      </div>
    </main>
  );
}
